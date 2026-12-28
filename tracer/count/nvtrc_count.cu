// The independent count, plan-t-tracer AC-1.
//
// AC-1 asks for the container's dynamic warp-level instruction count and its
// warp count to agree with a count taken outside the encoder. A counter the
// encoder increments would establish nothing: it would be the same traversal of
// the same spool reported twice. So this is a second NVBit tool, in its own
// shared object, and it shares no source file, no header and no build target
// with the tracer. It does not open the spool, does not know the container
// format and does not know what a basic block is; it adds one per instruction
// per warp and one per warp.
//
// What makes the two comparable is stated rather than assumed. The tracer emits
// one dynamic instruction record for every instruction of every basic block a
// warp enters, in every function it instrumented, whatever the predicate; this
// tool instruments the same function set -- the launched kernel and the
// functions it can call -- and counts every instruction of it, whatever the
// predicate. The two numbers are therefore counts of the same set, arrived at
// by different means: one from a partition of the module and a stream of block
// entries, the other from an atomic per instruction.
//
//   NVTRC_COUNT_OUT   where the two numbers are written; default is stdout only

#include <pthread.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <unordered_map>
#include <unordered_set>

#include "nvbit_tool.h"

#include "nvbit.h"
#include "utils/utils.h"

namespace {

// Managed so that the host reads them after a synchronize without a copy.
struct Counters {
  unsigned long long instructions;
  unsigned long long warps;
};

pthread_mutex_t g_mutex;
Counters* g_counters = nullptr;
std::unordered_set<CUfunction> g_instrumented;
bool g_reentry = false;
std::string g_out_path;

void instrument(CUcontext ctx, CUfunction kernel) {
  std::vector<CUfunction> related = nvbit_get_related_functions(ctx, kernel);
  related.push_back(kernel);

  for (std::size_t i = 0; i < related.size(); ++i) {
    CUfunction func = related[i];
    if (!g_instrumented.insert(func).second) {
      continue;
    }
    const std::vector<Instr*>& instrs = nvbit_get_instrs(ctx, func);

    // The entry instruction, found by program counter rather than by position,
    // because the warp count depends on it being the one every warp reaches
    // first and not on the order NVBit happens to return.
    Instr* entry = nullptr;
    for (std::size_t n = 0; n < instrs.size(); ++n) {
      if (entry == nullptr || instrs[n]->getOffset() < entry->getOffset()) {
        entry = instrs[n];
      }
    }

    for (std::size_t n = 0; n < instrs.size(); ++n) {
      Instr* instr = instrs[n];
      nvbit_insert_call(instr, "nvtrc_count_instruction", IPOINT_BEFORE);
      nvbit_add_call_arg_guard_pred_val(instr);
      nvbit_add_call_arg_const_val64(
          instr, reinterpret_cast<std::uint64_t>(&g_counters->instructions));

      // Only the launched kernel's entry counts a warp. A device function's
      // first instruction runs once per call, which is not once per warp.
      if (instr == entry && func == kernel) {
        nvbit_insert_call(instr, "nvtrc_count_warp", IPOINT_BEFORE);
        nvbit_add_call_arg_guard_pred_val(instr);
        nvbit_add_call_arg_const_val64(instr,
                                       reinterpret_cast<std::uint64_t>(&g_counters->warps));
      }
    }
  }
}

}  // namespace

void nvbit_at_init() {
  setenv("CUDA_MANAGED_FORCE_DEVICE_ALLOC", "1", 1);
  pthread_mutexattr_t attributes;
  pthread_mutexattr_init(&attributes);
  pthread_mutexattr_settype(&attributes, PTHREAD_MUTEX_RECURSIVE);
  pthread_mutex_init(&g_mutex, &attributes);

  const char* out = std::getenv("NVTRC_COUNT_OUT");
  g_out_path = out == nullptr ? std::string() : std::string(out);
}

void nvbit_tool_init(CUcontext ctx) {
  (void)ctx;
  pthread_mutex_lock(&g_mutex);
  if (g_counters == nullptr) {
    CUDA_SAFECALL(cudaMallocManaged(&g_counters, sizeof(Counters)));
    g_counters->instructions = 0;
    g_counters->warps = 0;
  }
  pthread_mutex_unlock(&g_mutex);
}

void nvbit_at_ctx_init(CUcontext ctx) { (void)ctx; }

void nvbit_at_ctx_term(CUcontext ctx) {
  (void)ctx;
  // The counters are read after the device is idle, because an atomic issued by
  // a kernel that has not finished is not in them yet.
  cudaDeviceSynchronize();
}

void nvbit_at_graph_node_launch(CUcontext ctx, CUfunction func, CUstream stream,
                                uint64_t launch_handle) {
  (void)ctx;
  (void)func;
  (void)stream;
  (void)launch_handle;
}

void nvbit_at_cuda_event(CUcontext ctx, int is_exit, nvbit_api_cuda_t cbid, const char* name,
                         void* params, CUresult* status) {
  (void)name;
  (void)status;
  pthread_mutex_lock(&g_mutex);
  if (g_reentry) {
    pthread_mutex_unlock(&g_mutex);
    return;
  }
  g_reentry = true;

  switch (cbid) {
    case API_CUDA_cuLaunchKernel_ptsz:
    case API_CUDA_cuLaunchKernel:
    case API_CUDA_cuLaunchCooperativeKernel:
    case API_CUDA_cuLaunchCooperativeKernel_ptsz: {
      if (!is_exit) {
        cuLaunchKernel_params* p = static_cast<cuLaunchKernel_params*>(params);
        instrument(ctx, p->f);
        nvbit_enable_instrumented(ctx, p->f, true);
      }
    } break;
    case API_CUDA_cuLaunchKernelEx:
    case API_CUDA_cuLaunchKernelEx_ptsz: {
      if (!is_exit) {
        cuLaunchKernelEx_params* p = static_cast<cuLaunchKernelEx_params*>(params);
        instrument(ctx, p->f);
        nvbit_enable_instrumented(ctx, p->f, true);
      }
    } break;
    default:
      break;
  }

  g_reentry = false;
  pthread_mutex_unlock(&g_mutex);
}

void nvbit_at_term() {
  if (g_counters == nullptr) {
    return;
  }
  cudaDeviceSynchronize();
  std::printf("nvtrc-count: %llu dynamic warp-level instruction executions over %llu warps\n",
              g_counters->instructions, g_counters->warps);
  if (!g_out_path.empty()) {
    std::FILE* file = std::fopen(g_out_path.c_str(), "w");
    if (file != nullptr) {
      std::fprintf(file, "instructions %llu\nwarps %llu\n", g_counters->instructions,
                   g_counters->warps);
      std::fclose(file);
    }
  }
}
