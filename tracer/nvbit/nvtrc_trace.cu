// The NVBit tool, spec-02 sections 3 and 5 to 9.
//
// This file is the part of the tracer that has to run inside the traced
// process. It owns four things and nothing else: the channel and the thread
// that drains it into the spool, the CUDA events that say what the program did
// outside its kernels, the launch bookkeeping that gives every kernel launch
// its sequence number, and the flush that turns the spool into a container.
// Every decision about what a container says is in the static pass or in the
// encode stage, both of which are compiled without CUDA.
//
// How it is loaded. NVBit offers LD_PRELOAD and CUDA_INJECTION64_PATH; on the
// RTX 4090 D host this stage was measured on (driver 570.211.01, CUDA 12.8,
// NVBit 1.8) LD_PRELOAD loads the tool but the driver never delivers a single
// callback to it, and NVBit's own instr_count is equally silent under it, so
// the failure is in the load path and not in any tool. Under
// CUDA_INJECTION64_PATH both tools receive their callbacks. Use
//
//   CUDA_INJECTION64_PATH=<path>/nvtrc_trace.so <program>
//
// and note that nvdisasm must be on PATH, which on that host means exporting
// /usr/local/cuda-12.8/bin.
//
// Configuration. spec-02 states no command line and no environment variables,
// and a tool that is loaded into a process it does not start has no command
// line of its own, so the variables below are this tool's and are documented
// here rather than inferred from the code:
//
//   NVTRC_OUT           where the container is written; default nvtrc-out.nvtrc
//   NVTRC_SPOOL         where the spool is written; default $NVTRC_OUT.spool
//   NVTRC_MODE          container (default) or block-check, spec-02 s.5
//   NVTRC_BLOCK_PARTITION  cfg (default) or instruction
//   NVTRC_CHANNEL_KIB   channel bytes, in KiB; default 1024
//   NVTRC_KEEP_SPOOL    1 to leave the spool behind; default 0
//   NVTRC_SKIP_LAUNCHES skip the first N kernel launches; default 0
//   NVTRC_MAX_LAUNCHES  record only the first N kernel launches; default 0
//                       records every launch after NVTRC_SKIP_LAUNCHES
//   NVTRC_V2_CONFIG     a configuration file stating the five trace.v2. keys;
//                       unset writes v1
//   NVTRC_OUT_<n>       an additional container, for n from 2 upwards
//   NVTRC_V2_CONFIG_<n> its encoding, read exactly as the pair above
//
// The one variable that is a path to a file rather than a value is
// NVTRC_V2_CONFIG, and the split is deliberate. What a run writes -- v1 or v2 --
// is a property of the run and belongs beside the output path; which of spec-01
// section 7's stages that v2 selects is a set of five values every other v2
// writer in this project reads from config/ through load_v2_write_options, and a
// second spelling of them in environment variables would be a second place a
// selection could be stated and disagree. config/trace_v2_writer.txt is the
// Stage 4 selection and config/trace_v2_stage5.txt is all of them; either is a
// value for this variable and so is a file a run writes itself.
//
// One run can write more than one container, and the numbered variables are how
// it is asked to. The event stream exists once in this process; the encodings
// are produced from it at flush time, and nothing about the conformance
// procedure of spec-01 s.7.5 requires the two sides of a pair to come from two
// traced runs. Where they did, a program whose instruction stream is a property
// of the run -- a warp waiting on a release store -- produced two traces rather
// than two encodings of one, and its pair decided nothing.
//
// The numbering rather than a list in one variable, and rather than a list in
// the writer configuration:
//
//   An output is a path and an encoding. NVTRC_OUT and NVTRC_V2_CONFIG already
//   say exactly that for one output, so numbering them says it for the second
//   with no new grammar: no separator to choose, no path that cannot contain
//   it, and "unset means v1" carries over verbatim instead of being respelt as
//   an empty field. The unsuffixed pair is output 1, so a run that wants one
//   container states what it always stated.
//
//   The writer configuration is the wrong place for the second one. Those files
//   are read by every v2 writer in this project through load_v2_write_options,
//   so a list of selections in config/trace_v2_stage5.txt would be read by
//   writers that produce one container and mean nothing to them. A selection
//   file states one selection; which selections a run writes is the run's.
//
// The scan stops at the first NVTRC_OUT_<n> that is not set, so outputs are
// numbered without gaps. Two outputs may not name one path: the second write
// would leave one file where the caller expected two, and a conformance
// procedure handed that file twice would compare it against itself and conform.
//
// The file is read and validated in nvbit_at_init, before a kernel has run. A
// selection this build does not implement then costs nothing, where the same
// refusal at flush time would arrive after a trace that took 36 times the
// program's own run to produce and would have nothing to write it into.
//
// The default channel size is Accel-Sim's 1 MiB. It is a starting point taken
// from another project's tool and is not derived from anything measured here;
// what this tool measured it against is in the report that accompanies the
// stage, not in a comment.
//
// One CUDA context. A second context in the same process is refused by name
// rather than traced, because the container's static tables, its allocation
// table and its launch sequence are one program's, and two contexts have two
// channels and two module sets. Nothing in spec-01 or spec-02 describes a
// container holding two contexts, so producing one would be inventing a
// meaning for it.
//
// Every refusal ends the process. spec-02 sections 4 and 10 require the
// producer to stop at the point the fault is detected -- an unmapped opcode, a
// control word that does not round trip, a module whose target has no decoder
// table -- and the traced program has no way to receive a status from a tool
// loaded underneath it. Continuing would produce a container that is missing
// exactly the part the fault touched, which is the failure mode the named
// diagnostics exist to prevent.

#include <pthread.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

/* Every NVBit tool includes this once. */
#include "nvbit_tool.h"

#include "nvbit.h"
#include "utils/channel.hpp"

#include "support/config_tree.h"
#include "support/diagnostic.h"
#include "support/status.h"
#include "trace/v1_layout.h"
#include "trace/v2_writer.h"
#include "tracer/host/block_check.h"
#include "tracer/host/encoder.h"
#include "tracer/host/producer_identity.h"
#include "tracer/host/spool_file.h"
#include "tracer/host/spool_record.h"
#include "tracer/host/vmm_capture.h"
#include "tracer/nvbit/static_pass.h"

using nvarchsim::support::Status;
using nvarchsim::tracer::BlockCheckReport;
using nvarchsim::tracer::BlockPartition;
using nvarchsim::tracer::CaptureAllocation;
using nvarchsim::tracer::CaptureLaunch;
using nvarchsim::tracer::CaptureMemcpy;
using nvarchsim::tracer::EncodeOptions;
using nvarchsim::tracer::EncodeReport;
using nvarchsim::tracer::kAlwaysLive;
using nvarchsim::tracer::kLanesPerWarp;
using nvarchsim::tracer::SpoolWriter;
using nvarchsim::tracer::StaticPass;
using nvarchsim::tracer::StaticPassOptions;
using nvarchsim::tracer::VmmAllocationProperties;
using nvarchsim::tracer::VmmCapture;

namespace {

enum class ReceiverState { kInit, kWorking, kStop, kFinished };

struct ContextState {
  ChannelDev* channel_dev = nullptr;
  ChannelHost channel_host;
  CUmodule tool_module = nullptr;
  CUfunction flush_channel_func = nullptr;
  volatile ReceiverState receiver = ReceiverState::kInit;
  bool launched = false;
};

}  // namespace

// The flush kernel as a fatbin, generated from tracer/nvbit/tool_func by bin2c
// and compiled into this object. It is loaded into the traced program's context
// with nvbit_load_tool_module, because the tool cannot launch a kernel of its
// own that the traced program's module set does not contain.
#include "tool_func/flush_channel.c"

namespace {

// One container this run writes: where it goes, and the encoding it is written
// in. spec-01 section 7: container_version is 1 until the output's
// NVTRC_V2_CONFIG names a file, and the three below are that file's.
struct OutputConfiguration {
  std::string path;
  std::string v2_config_path;
  std::uint32_t container_version = 1;
  nvarchsim::trace::V2StageSelection stages = {0, 0, 0, 0};
  std::uint32_t warps_per_block = 0;
};

struct Configuration {
  std::vector<OutputConfiguration> outputs;
  std::string spool_path;
  std::string cubin_scratch_path;
  bool block_check_mode = false;
  BlockPartition partition = BlockPartition::ControlFlowGraph;
  std::uint32_t channel_bytes = 0;
  bool keep_spool = false;
  std::uint64_t skip_launches = 0;
  std::uint64_t max_launches = 0;
};

struct VmmRangeState {
  std::uint64_t base;
  std::uint64_t length;
  std::uint64_t handle;
};

pthread_mutex_t g_mutex;
pthread_mutex_t g_event_mutex;
pthread_mutex_t g_spool_mutex;

Configuration g_config;
std::unordered_map<CUcontext, ContextState*> g_contexts;
CUcontext g_traced_context = nullptr;
StaticPass* g_pass = nullptr;
SpoolWriter g_spool;
bool g_spool_open = false;
bool g_reentry = false;

// Set by fail_fast and read by nvbit_at_term. std::exit runs the atexit
// handler NVBit registers, so without this a refusal is followed by an attempt
// to encode whatever was captured before it, which fails again further down and
// prints a second diagnostic naming a consequence rather than the cause.
bool g_failed = false;
std::uint64_t g_launch_count = 0;
VmmCapture g_vmm_capture;
std::vector<VmmRangeState> g_vmm_ranges;

void fail_fast(const Status& status) {
  g_failed = true;
  std::fprintf(stderr, "nvtrc: %s: %s\n", status.identifier(), status.detail().c_str());
  std::fflush(stderr);
  std::exit(1);
}

void require(const Status& status) {
  if (!status.is_ok()) {
    fail_fast(status);
  }
}

std::string env_or(const char* name, const std::string& fallback) {
  const char* value = std::getenv(name);
  return value == nullptr || value[0] == '\0' ? fallback : std::string(value);
}

// The containers this run writes, read from NVTRC_OUT and NVTRC_V2_CONFIG and
// then from the same pair suffixed _2, _3 and so on until one of them is not
// set. Output 1 always exists, because a run with no container is a run whose
// spool is deleted at the end and whose work is gone.
void read_outputs() {
  for (unsigned n = 1;; ++n) {
    const std::string suffix = n == 1 ? std::string() : "_" + std::to_string(n);
    const std::string fallback = n == 1 ? std::string("nvtrc-out.nvtrc") : std::string();
    OutputConfiguration output;
    output.path = env_or(("NVTRC_OUT" + suffix).c_str(), fallback);
    if (output.path.empty()) {
      return;
    }
    for (std::size_t before = 0; before < g_config.outputs.size(); ++before) {
      if (g_config.outputs[before].path == output.path) {
        fail_fast(Status::error(nvarchsim::support::diagnostic_id::kConfigTypeMismatch,
                                "NVTRC_OUT" + suffix + " names " + output.path +
                                    ", which output " + std::to_string(before + 1) +
                                    " is already written to; two containers of one run written "
                                    "to one path leave one file"));
      }
    }
    output.v2_config_path = env_or(("NVTRC_V2_CONFIG" + suffix).c_str(), std::string());
    if (!output.v2_config_path.empty()) {
      nvarchsim::support::ConfigTree tree;
      std::vector<std::string> paths;
      paths.push_back(output.v2_config_path);
      require(nvarchsim::support::load_config(paths, &tree));
      require(nvarchsim::trace::load_v2_write_options(tree, &output.stages,
                                                      &output.warps_per_block));
      output.container_version = 2;
    }
    g_config.outputs.push_back(output);
  }
}

void read_configuration() {
  read_outputs();
  // The spool belongs to the run and not to any one container, so it is named
  // after the first output and written once however many containers follow.
  g_config.spool_path = env_or("NVTRC_SPOOL", g_config.outputs[0].path + ".spool");
  g_config.cubin_scratch_path = g_config.spool_path + ".cubin";
  g_config.keep_spool = env_or("NVTRC_KEEP_SPOOL", "0") != "0";

  const std::string mode = env_or("NVTRC_MODE", "container");
  if (mode == "block-check") {
    g_config.block_check_mode = true;
  } else if (mode != "container") {
    fail_fast(Status::error(nvarchsim::support::diagnostic_id::kConfigTypeMismatch,
                            "NVTRC_MODE is \"" + mode +
                                "\" and the two modes are \"container\" and \"block-check\""));
  }

  const std::string partition = env_or("NVTRC_BLOCK_PARTITION", "cfg");
  if (partition == "instruction") {
    g_config.partition = BlockPartition::PerInstruction;
  } else if (partition != "cfg") {
    fail_fast(Status::error(nvarchsim::support::diagnostic_id::kConfigTypeMismatch,
                            "NVTRC_BLOCK_PARTITION is \"" + partition +
                                "\" and the two partitions are \"cfg\" and \"instruction\""));
  }

  const long kib = std::atol(env_or("NVTRC_CHANNEL_KIB", "1024").c_str());
  if (kib < 64 || kib > 1024L * 1024L) {
    fail_fast(Status::error(nvarchsim::support::diagnostic_id::kConfigTypeMismatch,
                            "NVTRC_CHANNEL_KIB is " + std::to_string(kib) +
                                " and the channel has to hold whole records between drains, so "
                                "the range is 64 to 1048576"));
  }
  g_config.channel_bytes = static_cast<std::uint32_t>(kib * 1024);

  const long skip_launches = std::atol(env_or("NVTRC_SKIP_LAUNCHES", "0").c_str());
  const long max_launches = std::atol(env_or("NVTRC_MAX_LAUNCHES", "0").c_str());
  if (skip_launches < 0 || max_launches < 0) {
    fail_fast(Status::error(nvarchsim::support::diagnostic_id::kConfigTypeMismatch,
                            "NVTRC_SKIP_LAUNCHES and NVTRC_MAX_LAUNCHES must be zero or "
                            "positive launch counts"));
  }
  g_config.skip_launches = static_cast<std::uint64_t>(skip_launches);
  g_config.max_launches = static_cast<std::uint64_t>(max_launches);
}

// The captured program. One per process, because a container describes one.
nvarchsim::tracer::CaptureProgram& program() { return g_pass->program(); }

void* receiver_thread(void* argument);

void open_spool_once() {
  if (g_spool_open) {
    return;
  }
  require(g_spool.open(g_config.spool_path));
  g_spool_open = true;
}

// The launch's warp count per cooperative thread array, which is the divisor
// the device's warp slot is composed with and the encode stage inverts.
std::uint32_t warps_per_cta(std::uint32_t x, std::uint32_t y, std::uint32_t z) {
  const std::uint64_t threads = static_cast<std::uint64_t>(x) * y * z;
  return static_cast<std::uint32_t>((threads + kLanesPerWarp - 1) / kLanesPerWarp);
}

void record_launch(CUcontext ctx, CUfunction func, CUstream stream, std::uint32_t grid_x,
                   std::uint32_t grid_y, std::uint32_t grid_z, std::uint32_t block_x,
                   std::uint32_t block_y, std::uint32_t block_z, std::uint32_t dynamic_shared) {
  const std::uint64_t launch_ordinal = g_launch_count++;
  const bool before_window = launch_ordinal < g_config.skip_launches;
  const bool after_window =
      g_config.max_launches != 0 &&
      launch_ordinal >= g_config.skip_launches + g_config.max_launches;
  if (before_window || after_window) {
    nvbit_enable_instrumented(ctx, func, false);
    return;
  }

  require(g_pass->observe(ctx, func));

  std::uint32_t function_index = 0;
  if (!g_pass->function_index(func, &function_index)) {
    fail_fast(Status::error(nvarchsim::support::diagnostic_id::kIntegrity,
                            "a launch names a function the static pass did not observe"));
  }

  CaptureLaunch launch;
  launch.function = function_index;
  launch.grid[0] = grid_x;
  launch.grid[1] = grid_y;
  launch.grid[2] = grid_z;
  launch.block[0] = block_x;
  launch.block[1] = block_y;
  launch.block[2] = block_z;
  // Static shared memory is already in CaptureFunction. The launch record owns
  // only the dynamic argument so replay can add the two exactly once.
  launch.shared_bytes = dynamic_shared;
  launch.stream = reinterpret_cast<std::uint64_t>(stream);
  launch.warps_per_cta = warps_per_cta(block_x, block_y, block_z);

  const std::uint32_t launch_seq = static_cast<std::uint32_t>(program().launches.size());
  program().launches.push_back(launch);

  // The sequence number the injected calls read with
  // nvbit_add_call_arg_launch_val32(instr, 0). It is the low half of the
  // 64-bit launch value, and it is set before the launch rather than carried
  // as an instrumentation constant because one instrumented function is
  // launched many times.
  nvbit_set_at_launch(ctx, func, static_cast<std::uint64_t>(launch_seq));
  nvbit_enable_instrumented(ctx, func, true);
}

void record_allocation(std::uint64_t base, std::uint64_t length,
                       nvarchsim::trace::AllocationMappingKind mapping_kind,
                       std::uint64_t module_token = 0) {
  CaptureAllocation allocation;
  allocation.space = nvarchsim::trace::MemorySpace::Global;
  allocation.device_base = base;
  allocation.length = length;
  allocation.live_from = static_cast<std::uint32_t>(program().launches.size());
  allocation.live_to = kAlwaysLive;
  allocation.mapping_kind = mapping_kind;
  // cuMemAlloc, cuMemAllocManaged and cuModuleGetGlobal expose an address and a
  // range, not the GPU PTE size selected for that range.
  allocation.page_class = nvarchsim::trace::AllocationPageClass::Unknown;
  allocation.module_token = module_token;
  program().allocations.push_back(allocation);
}

VmmAllocationProperties vmm_properties(const CUmemAllocationProp& properties) {
  VmmAllocationProperties result;
  result.type = static_cast<std::uint32_t>(properties.type);
  result.requested_handle_types =
      static_cast<std::uint32_t>(properties.requestedHandleTypes);
  result.location_type = static_cast<std::uint32_t>(properties.location.type);
  result.location_id = properties.location.id;
  result.compression_type = properties.allocFlags.compressionType;
  result.gpu_direct_rdma_capable = properties.allocFlags.gpuDirectRDMACapable;
  result.usage = properties.allocFlags.usage;
  return result;
}

void record_vmm_map(std::uint64_t base, std::uint64_t length,
                    std::uint64_t handle, std::uint64_t handle_offset) {
  CaptureAllocation allocation;
  allocation.space = nvarchsim::trace::MemorySpace::Global;
  allocation.device_base = base;
  allocation.length = length;
  allocation.live_from = static_cast<std::uint32_t>(program().launches.size());
  allocation.live_to = kAlwaysLive;
  allocation.mapping_kind = nvarchsim::trace::AllocationMappingKind::Device;
  allocation.page_class =
      g_vmm_capture.page_class_for_map(handle, handle_offset, length);
  program().allocations.push_back(allocation);
  g_vmm_ranges.push_back(VmmRangeState{base, length, handle});
}

void record_vmm_unmap(std::uint64_t base, std::uint64_t length) {
  for (std::size_t i = g_vmm_ranges.size(); i > 0; --i) {
    VmmRangeState& range = g_vmm_ranges[i - 1];
    if (range.base != base || range.length != length) {
      continue;
    }
    for (std::size_t allocation = program().allocations.size(); allocation > 0;
         --allocation) {
      CaptureAllocation& row = program().allocations[allocation - 1];
      if (row.device_base == range.base && row.length == range.length &&
          row.live_to == kAlwaysLive) {
        row.live_to = static_cast<std::uint32_t>(program().launches.size());
        break;
      }
    }
    g_vmm_ranges.erase(g_vmm_ranges.begin() + static_cast<std::ptrdiff_t>(i - 1));
    return;
  }
}

void record_vmm_address_free(std::uint64_t base, std::uint64_t length) {
  const std::uint64_t end = base + length;
  for (std::size_t i = g_vmm_ranges.size(); i > 0; --i) {
    const VmmRangeState& range = g_vmm_ranges[i - 1];
    if (range.base < base || range.base + range.length > end) {
      continue;
    }
    record_vmm_unmap(range.base, range.length);
  }
}

void record_module_global(std::uint64_t base, std::uint64_t length,
                          std::uint64_t module_token) {
  const std::vector<CaptureAllocation>& rows = program().allocations;
  for (std::size_t i = rows.size(); i > 0; --i) {
    const CaptureAllocation& row = rows[i - 1];
    if (row.device_base == base && row.length == length &&
        row.module_token == module_token && row.live_to == kAlwaysLive) {
      return;
    }
  }
  record_allocation(base, length, nvarchsim::trace::AllocationMappingKind::ModuleGlobal,
                    module_token);
}

void record_module_unload(std::uint64_t module_token) {
  std::vector<CaptureAllocation>& rows = program().allocations;
  for (std::size_t i = 0; i < rows.size(); ++i) {
    if (rows[i].module_token == module_token && rows[i].live_to == kAlwaysLive) {
      rows[i].live_to = static_cast<std::uint32_t>(program().launches.size());
    }
  }
}

void record_free(std::uint64_t base) {
  // The newest still-live row with this base. A driver hands the same virtual
  // address back after a free often enough that it is the normal case, so the
  // search is newest first and stops at the first live match.
  std::vector<CaptureAllocation>& rows = program().allocations;
  for (std::size_t i = rows.size(); i > 0; --i) {
    CaptureAllocation& row = rows[i - 1];
    if (row.device_base == base && row.live_to == kAlwaysLive) {
      row.live_to = static_cast<std::uint32_t>(program().launches.size());
      return;
    }
  }
}

void record_memcpy(bool to_device, std::uint64_t address, std::uint64_t length) {
  CaptureMemcpy copy;
  copy.to_device = to_device;
  copy.device_address = address;
  copy.length = length;
  copy.before_launch = static_cast<std::uint32_t>(program().launches.size());
  program().memcpys.push_back(copy);
}

void write_container(const std::string& path, const std::vector<std::uint8_t>& bytes) {
  std::FILE* file = std::fopen(path.c_str(), "wb");
  if (file == nullptr) {
    fail_fast(Status::error(nvarchsim::support::diagnostic_id::kFileUnwritable,
                            "cannot open " + path + " for writing"));
  }
  const std::size_t written = std::fwrite(bytes.data(), 1, bytes.size(), file);
  const bool closed = std::fclose(file) == 0;
  if (written != bytes.size() || !closed) {
    fail_fast(Status::error(nvarchsim::support::diagnostic_id::kFileUnwritable,
                            "wrote " + std::to_string(written) + " of " +
                                std::to_string(bytes.size()) + " bytes to " + path));
  }
}

// spec-00 section 10: a stored-byte figure is reported with its denominator.
// The denominator is the number of dynamic warp-level instruction records in
// the container, which is what the independent count is compared against. It is
// the run's and is the same for every container the run wrote, so it is stated
// with each of their lengths rather than once beside the first.
void report_container(const EncodeReport& report,
                      const std::vector<std::vector<std::uint8_t> >& containers) {
  for (std::size_t o = 0; o < containers.size(); ++o) {
    const OutputConfiguration& output = g_config.outputs[o];
    std::printf("nvtrc: container %s\n", output.path.c_str());
    // The encoding and, for v2, the four selections that produced these bytes.
    // A byte count is a claim about a selection, so the two are printed together
    // rather than left to be joined by whoever kept the command line.
    if (output.container_version == 2) {
      const std::uint32_t schema_version = nvarchsim::trace::v1::load_u32(
          containers[o].data() + nvarchsim::trace::v1::kHeaderSchemaVersion);
      std::printf("nvtrc: schema version %u, stages %u/%u/%u/%u from %s, %u warps per block\n",
                  static_cast<unsigned>(schema_version),
                  static_cast<unsigned>(output.stages.substream_decomposition),
                  static_cast<unsigned>(output.stages.substream_transformation),
                  static_cast<unsigned>(output.stages.generic_compressor),
                  static_cast<unsigned>(output.stages.block_index),
                  output.v2_config_path.c_str(),
                  static_cast<unsigned>(output.warps_per_block));
    } else {
      std::printf("nvtrc: schema version 1\n");
    }
    std::printf("nvtrc: %llu container bytes over %llu dynamic warp-level instruction records\n",
                static_cast<unsigned long long>(containers[o].size()),
                static_cast<unsigned long long>(report.instruction_events));
  }
  std::printf("nvtrc: %llu spool bytes over the same %llu records\n",
              static_cast<unsigned long long>(report.spool_bytes),
              static_cast<unsigned long long>(report.instruction_events));
  std::printf("nvtrc: warps %llu, block entries %llu, memory records %llu, predicate records %llu\n",
              static_cast<unsigned long long>(report.warp_count),
              static_cast<unsigned long long>(report.block_entry_records),
              static_cast<unsigned long long>(report.memory_records),
              static_cast<unsigned long long>(report.predicate_records));
  // Each dropped count against the denominator it was dropped from, spec-00
  // s.10. One line reporting the sum of the two named lane addresses as its
  // denominator and carried the memcpys inside it, so a memcpy this tool failed
  // to place looked like one lane in twenty thousand rather than like one copy
  // in three.
  std::printf("nvtrc: lane addresses %llu, of which %llu fell in no observed allocation\n",
              static_cast<unsigned long long>(report.lane_addresses +
                                              report.unmapped_lane_addresses),
              static_cast<unsigned long long>(report.unmapped_lane_addresses));
  if (report.has_first_unmapped_lane_address) {
    const nvarchsim::tracer::CaptureInstruction& instruction =
        program().instructions[report.first_unmapped_capture_instruction];
    const nvarchsim::tracer::CaptureFunction& function =
        program().functions[instruction.function];
    std::printf(
        "nvtrc: unmapped zero addresses %llu; first address 0x%llx at launch %u static row %u "
        "function %s pc 0x%x opcode %u space %u predicate %u uniform %u address base file %u\n",
        static_cast<unsigned long long>(report.zero_unmapped_lane_addresses),
        static_cast<unsigned long long>(report.first_unmapped_lane_address),
        static_cast<unsigned>(report.first_unmapped_launch),
        static_cast<unsigned>(report.first_unmapped_static_id),
        function.name.c_str(), static_cast<unsigned>(instruction.row.pc_offset),
        static_cast<unsigned>(instruction.row.base_opcode),
        static_cast<unsigned>(report.first_unmapped_space),
        static_cast<unsigned>(instruction.row.predicate_register),
        static_cast<unsigned>(instruction.row.predicate_uniform),
        static_cast<unsigned>(instruction.address_base_file));
    CUdeviceptr mapped_base = 0;
    size_t mapped_length = 0;
    const CUresult mapped = cuMemGetAddressRange_v2(
        &mapped_base, &mapped_length,
        static_cast<CUdeviceptr>(report.first_unmapped_lane_address));
    std::printf("nvtrc: address-range query result %u base 0x%llx length %llu\n",
                static_cast<unsigned>(mapped),
                static_cast<unsigned long long>(mapped_base),
                static_cast<unsigned long long>(mapped_length));
    for (std::size_t i = 0; i < program().allocations.size(); ++i) {
      const CaptureAllocation& allocation = program().allocations[i];
      std::printf(
          "nvtrc: observed allocation %llu base 0x%llx length %llu live [%u,%u) mapping %u\n",
          static_cast<unsigned long long>(i),
          static_cast<unsigned long long>(allocation.device_base),
          static_cast<unsigned long long>(allocation.length),
          static_cast<unsigned>(allocation.live_from),
          static_cast<unsigned>(allocation.live_to),
          static_cast<unsigned>(allocation.mapping_kind));
    }
  }
  std::printf("nvtrc: memcpys %llu, of which %llu fell in no observed allocation\n",
              static_cast<unsigned long long>(report.memcpy_events),
              static_cast<unsigned long long>(report.unmapped_memcpys));
  // A mechanism that declines invisibly cannot be told from one that ran, so
  // the operand forms this project's schema has no kind for are counted and
  // reported even when the count is zero.
  std::printf("nvtrc: declined operands %llu on %llu static instructions\n",
              static_cast<unsigned long long>(g_pass->declined_operands()),
              static_cast<unsigned long long>(g_pass->declined_instructions()));
  // Instructions no basic block reaches, for the same reason: they are in the
  // static tables, they are never instrumented, and if any of them did execute
  // the container would report fewer records than the independent count.
  std::printf("nvtrc: unreachable static instructions %llu\n",
              static_cast<unsigned long long>(g_pass->unreachable_instructions()));

  // spec-02 section 7's three decline causes, each under its own name and none
  // added to another. They fail the same rule in different places -- the shape
  // of the loop, the addresses the run wrote, the size of the poll set -- and a
  // sum would say only that something declined.
  std::printf("nvtrc: spinloop regions declared %llu; declined: %llu unmatched, %llu with an "
              "empty release set, %llu over the polled-address bound\n",
              static_cast<unsigned long long>(report.declared_regions),
              static_cast<unsigned long long>(g_pass->unmatched_loops()),
              static_cast<unsigned long long>(report.declined_empty_release_set),
              static_cast<unsigned long long>(report.declined_address_overflow));
  // Every operand record is pushed before anything has been narrowed, so the
  // first figure is what the run captured and the second is what the narrowing
  // then dropped. Both of its causes land here and neither is separable after
  // the fact: a row of a candidate that declined, and a release site no
  // observation put on a polled address.
  std::printf("nvtrc: spinloop operand records %llu, of which %llu were dropped by the "
              "narrowing\n",
              static_cast<unsigned long long>(report.operand_records),
              static_cast<unsigned long long>(report.discarded_operand_records));

  // The declared spinloop fraction, plan-t-tracer AC-5. It is reported on every
  // run and never gates one: a program that really does spend its time waiting
  // has a large fraction and a correct trace of it, and a tool that refused
  // would be refusing the measurement rather than making it.
  const double fraction =
      report.instruction_events == 0
          ? 0.0
          : static_cast<double>(report.region_events) /
                static_cast<double>(report.instruction_events);
  std::printf("nvtrc: %llu of %llu dynamic instructions are inside a declared spinloop region "
              "(%.4f%%)\n",
              static_cast<unsigned long long>(report.region_events),
              static_cast<unsigned long long>(report.instruction_events), fraction * 100.0);
  if (fraction > 0.01) {
    std::printf("nvtrc: the declared regions cover more than one percent of dynamic instructions; "
                "the trace is written and the figure is stated rather than acted on\n");
  }
}

void flush_and_encode() {
  if (!g_spool_open) {
    std::printf("nvtrc: no kernel was launched, so no container was written\n");
    return;
  }
  require(g_spool.close());
  g_spool_open = false;

  if (g_config.block_check_mode) {
    BlockCheckReport report;
    require(nvarchsim::tracer::check_block_invariant(program(), g_config.spool_path, &report));
    std::printf(
        "nvtrc: the basic-block active-mask invariant holds over %llu warps, %llu block entries "
        "and %llu instruction executions\n",
        static_cast<unsigned long long>(report.warps),
        static_cast<unsigned long long>(report.blocks_entered),
        static_cast<unsigned long long>(report.instructions_checked));
  } else {
    EncodeOptions options;
    options.spool_path = g_config.spool_path;
    options.sm_version = g_pass->sm_version();
    options.producer_id = nvarchsim::tracer::kProducerNvbitTool;
    options.producer_version = nvarchsim::tracer::kProducerVersion;
    for (std::size_t o = 0; o < g_config.outputs.size(); ++o) {
      nvarchsim::tracer::EncodeOutput output;
      output.container_version = g_config.outputs[o].container_version;
      output.stages = g_config.outputs[o].stages;
      output.warps_per_block = g_config.outputs[o].warps_per_block;
      options.outputs.push_back(output);
    }

    // Every container is encoded before any is written. The alternative is to
    // write each one as it is produced, which would leave a complete first file
    // beside a missing second one where the second encoding refused; a run that
    // wrote nothing is the honest report of an encode that did not finish.
    std::vector<std::vector<std::uint8_t> > containers;
    EncodeReport report;
    require(nvarchsim::tracer::encode_containers(program(), options, &containers, &report));
    for (std::size_t o = 0; o < containers.size(); ++o) {
      write_container(g_config.outputs[o].path, containers[o]);
    }
    report_container(report, containers);
  }

  if (!g_config.keep_spool) {
    std::remove(g_config.spool_path.c_str());
  }
  std::remove(g_config.cubin_scratch_path.c_str());
}

}  // namespace

void nvbit_at_init() {
  // Managed allocations are forced onto the device so that the channel's own
  // memory is not migrated while a kernel is pushing into it.
  setenv("CUDA_MANAGED_FORCE_DEVICE_ALLOC", "1", 1);

  pthread_mutexattr_t attributes;
  pthread_mutexattr_init(&attributes);
  pthread_mutexattr_settype(&attributes, PTHREAD_MUTEX_RECURSIVE);
  pthread_mutex_init(&g_mutex, &attributes);
  pthread_mutex_init(&g_event_mutex, &attributes);
  pthread_mutex_init(&g_spool_mutex, &attributes);

  read_configuration();
}

void nvbit_at_ctx_init(CUcontext ctx) {
  pthread_mutex_lock(&g_mutex);
  if (g_traced_context != nullptr && g_traced_context != ctx) {
    fail_fast(Status::error(
        nvarchsim::support::diagnostic_id::kIntegrity,
        "this process created a second CUDA context and a v1 container describes one program's "
        "modules, allocations and launches; trace the contexts in separate runs"));
  }
  g_traced_context = ctx;
  g_vmm_capture.clear();
  g_vmm_ranges.clear();

  ContextState* state = new ContextState;
  g_contexts[ctx] = state;
  nvbit_load_tool_module(ctx, reinterpret_cast<const void*>(flush_channel_bin),
                         &state->tool_module);
  nvbit_find_function_by_name(ctx, state->tool_module, "flush_channel",
                              &state->flush_channel_func);

  // The capture program has to exist from here rather than from
  // nvbit_tool_init: nvbit.h states that nvbit_tool_init runs before the first
  // kernel launch, and a program allocates and fills its buffers before it
  // launches anything, so the allocation and transfer records of spec-02
  // section 7 all arrive in between. Constructing it here costs nothing,
  // because the constructor is host state only and the channel address it
  // still lacks is not read until the first launch instruments something.
  StaticPassOptions options;
  options.partition = g_config.partition;
  options.every_instruction = g_config.block_check_mode;
  options.cubin_scratch_path = g_config.cubin_scratch_path;
  g_pass = new StaticPass(options);
  open_spool_once();
  pthread_mutex_unlock(&g_mutex);
}

// NVBit calls this after the context is usable. Allocating the channel here
// rather than in nvbit_at_ctx_init is required: a CUDA allocation inside
// nvbit_at_ctx_init deadlocks against the driver's own context lock.
void nvbit_tool_init(CUcontext ctx) {
  pthread_mutex_lock(&g_mutex);
  ContextState* state = g_contexts[ctx];
  state->receiver = ReceiverState::kWorking;
  CUDA_SAFECALL(cudaMallocManaged(&state->channel_dev, sizeof(ChannelDev)));
  state->channel_host.init(0, static_cast<int>(g_config.channel_bytes), state->channel_dev,
                           receiver_thread, ctx);
  nvbit_set_tool_pthread(state->channel_host.get_thread());
  g_pass->set_channel_dev(reinterpret_cast<std::uint64_t>(state->channel_dev));
  pthread_mutex_unlock(&g_mutex);
}

void nvbit_at_ctx_term(CUcontext ctx) {
  pthread_mutex_lock(&g_mutex);
  g_reentry = true;
  ContextState* state = g_contexts[ctx];

  // The channel holds whatever the last kernel pushed after the last drain.
  // The flush kernel is what empties it, and it has to run before the receiver
  // thread is told to stop.
  if (state->launched) {
    void* args[] = {&state->channel_dev};
    nvbit_launch_kernel(ctx, state->flush_channel_func, 1, 1, 1, 1, 1, 1, 0, nullptr, args,
                        nullptr);
    CUDA_SAFECALL(cudaDeviceSynchronize());
  }
  if (state->receiver != ReceiverState::kInit) {
    state->receiver = ReceiverState::kStop;
    while (state->receiver != ReceiverState::kFinished) {
    }
  }
  state->channel_host.destroy(false);
  cudaFree(state->channel_dev);
  delete state;
  g_contexts.erase(ctx);
  g_reentry = false;
  pthread_mutex_unlock(&g_mutex);
}

void nvbit_at_term() {
  pthread_mutex_lock(&g_mutex);
  if (g_pass != nullptr && !g_failed) {
    flush_and_encode();
  }
  pthread_mutex_unlock(&g_mutex);
}

// CUDA graphs launch their nodes outside the events below, so the launch would
// be traced with no launch record and its sequence number would name another
// launch's geometry. That is a container that is wrong rather than short, so
// it is refused.
void nvbit_at_graph_node_launch(CUcontext ctx, CUfunction func, CUstream stream,
                                uint64_t launch_handle) {
  (void)ctx;
  (void)stream;
  (void)launch_handle;
  fail_fast(Status::error(nvarchsim::support::diagnostic_id::kIntegrity,
                          std::string("this process launched ") + nvbit_get_func_name(ctx, func) +
                              " through a CUDA graph, and this tool records a launch's geometry "
                              "at the launch API call; run the program without graph capture"));
}

void nvbit_at_cuda_event(CUcontext ctx, int is_exit, nvbit_api_cuda_t cbid, const char* name,
                         void* params, CUresult* status) {
  (void)name;
  pthread_mutex_lock(&g_event_mutex);
  if (g_reentry || g_contexts.find(ctx) == g_contexts.end()) {
    pthread_mutex_unlock(&g_event_mutex);
    return;
  }
  g_reentry = true;
  ContextState* state = g_contexts[ctx];

  switch (cbid) {
    case API_CUDA_cuLaunchKernel_ptsz:
    case API_CUDA_cuLaunchKernel:
    case API_CUDA_cuLaunchCooperativeKernel:
    case API_CUDA_cuLaunchCooperativeKernel_ptsz: {
      if (!is_exit) {
        cuLaunchKernel_params* p = static_cast<cuLaunchKernel_params*>(params);
        state->launched = true;
        record_launch(ctx, p->f, p->hStream, p->gridDimX, p->gridDimY, p->gridDimZ, p->blockDimX,
                      p->blockDimY, p->blockDimZ, p->sharedMemBytes);
      }
    } break;
    case API_CUDA_cuLaunchKernelEx:
    case API_CUDA_cuLaunchKernelEx_ptsz: {
      if (!is_exit) {
        cuLaunchKernelEx_params* p = static_cast<cuLaunchKernelEx_params*>(params);
        state->launched = true;
        record_launch(ctx, p->f, p->config->hStream, p->config->gridDimX, p->config->gridDimY,
                      p->config->gridDimZ, p->config->blockDimX, p->config->blockDimY,
                      p->config->blockDimZ, p->config->sharedMemBytes);
      }
    } break;

    // The allocation's address exists only on the way out.
    case API_CUDA_cuMemAlloc_v2: {
      if (is_exit && status != nullptr && *status == CUDA_SUCCESS) {
        cuMemAlloc_v2_params* p = static_cast<cuMemAlloc_v2_params*>(params);
        record_allocation(static_cast<std::uint64_t>(*p->dptr),
                          static_cast<std::uint64_t>(p->bytesize),
                          nvarchsim::trace::AllocationMappingKind::Device);
      }
    } break;
    case API_CUDA_cuMemAllocManaged: {
      if (is_exit && status != nullptr && *status == CUDA_SUCCESS) {
        cuMemAllocManaged_params* p = static_cast<cuMemAllocManaged_params*>(params);
        record_allocation(static_cast<std::uint64_t>(*p->dptr),
                          static_cast<std::uint64_t>(p->bytesize),
                          nvarchsim::trace::AllocationMappingKind::Managed);
      }
    } break;
    case API_CUDA_cuMemGetAllocationGranularity: {
      if (is_exit && status != nullptr && *status == CUDA_SUCCESS) {
        cuMemGetAllocationGranularity_params* p =
            static_cast<cuMemGetAllocationGranularity_params*>(params);
        if (p->prop != nullptr && p->granularity != nullptr &&
            p->option == CU_MEM_ALLOC_GRANULARITY_MINIMUM) {
          g_vmm_capture.observe_minimum_granularity(
              vmm_properties(*p->prop), *p->granularity);
        }
      }
    } break;
    case API_CUDA_cuMemCreate: {
      if (is_exit && status != nullptr && *status == CUDA_SUCCESS &&
          static_cast<cuMemCreate_params*>(params)->handle != nullptr &&
          static_cast<cuMemCreate_params*>(params)->prop != nullptr) {
        cuMemCreate_params* p = static_cast<cuMemCreate_params*>(params);
        g_vmm_capture.observe_create(
            static_cast<std::uint64_t>(*p->handle), p->size,
            vmm_properties(*p->prop));
      }
    } break;
    case API_CUDA_cuMemMap: {
      if (is_exit && status != nullptr && *status == CUDA_SUCCESS) {
        cuMemMap_params* p = static_cast<cuMemMap_params*>(params);
        record_vmm_map(static_cast<std::uint64_t>(p->ptr),
                       static_cast<std::uint64_t>(p->size),
                       static_cast<std::uint64_t>(p->handle),
                       static_cast<std::uint64_t>(p->offset));
      }
    } break;
    case API_CUDA_cuMemUnmap: {
      if (is_exit && status != nullptr && *status == CUDA_SUCCESS) {
        cuMemUnmap_params* p = static_cast<cuMemUnmap_params*>(params);
        record_vmm_unmap(static_cast<std::uint64_t>(p->ptr),
                         static_cast<std::uint64_t>(p->size));
      }
    } break;
    case API_CUDA_cuMemAddressFree: {
      if (is_exit && status != nullptr && *status == CUDA_SUCCESS) {
        cuMemAddressFree_params* p = static_cast<cuMemAddressFree_params*>(params);
        record_vmm_address_free(static_cast<std::uint64_t>(p->ptr),
                                static_cast<std::uint64_t>(p->size));
      }
    } break;
    case API_CUDA_cuMemRelease: {
      if (is_exit && status != nullptr && *status == CUDA_SUCCESS) {
        cuMemRelease_params* p = static_cast<cuMemRelease_params*>(params);
        g_vmm_capture.observe_release(static_cast<std::uint64_t>(p->handle));
      }
    } break;
    case API_CUDA_cuMemFree_v2: {
      if (!is_exit) {
        cuMemFree_v2_params* p = static_cast<cuMemFree_v2_params*>(params);
        record_free(static_cast<std::uint64_t>(p->dptr));
      }
    } break;
    case API_CUDA_cuModuleGetGlobal_v2: {
      if (is_exit && status != nullptr && *status == CUDA_SUCCESS) {
        cuModuleGetGlobal_v2_params* p = static_cast<cuModuleGetGlobal_v2_params*>(params);
        if (p->dptr != nullptr && p->bytes != nullptr) {
          record_module_global(static_cast<std::uint64_t>(*p->dptr),
                               static_cast<std::uint64_t>(*p->bytes),
                               reinterpret_cast<std::uint64_t>(p->hmod));
        }
      }
    } break;
    case API_CUDA_cuModuleUnload: {
      if (is_exit && status != nullptr && *status == CUDA_SUCCESS) {
        cuModuleUnload_params* p = static_cast<cuModuleUnload_params*>(params);
        record_module_unload(reinterpret_cast<std::uint64_t>(p->hmod));
      }
    } break;

    case API_CUDA_cuMemcpyHtoD_v2:
    case API_CUDA_cuMemcpyHtoD_v2_ptds: {
      if (!is_exit) {
        cuMemcpyHtoD_v2_params* p = static_cast<cuMemcpyHtoD_v2_params*>(params);
        record_memcpy(true, static_cast<std::uint64_t>(p->dstDevice),
                      static_cast<std::uint64_t>(p->ByteCount));
      }
    } break;
    case API_CUDA_cuMemcpyHtoDAsync_v2:
    case API_CUDA_cuMemcpyHtoDAsync_v2_ptsz: {
      if (!is_exit) {
        cuMemcpyHtoDAsync_v2_params* p = static_cast<cuMemcpyHtoDAsync_v2_params*>(params);
        record_memcpy(true, static_cast<std::uint64_t>(p->dstDevice),
                      static_cast<std::uint64_t>(p->ByteCount));
      }
    } break;
    case API_CUDA_cuMemcpyDtoH_v2:
    case API_CUDA_cuMemcpyDtoH_v2_ptds: {
      if (!is_exit) {
        cuMemcpyDtoH_v2_params* p = static_cast<cuMemcpyDtoH_v2_params*>(params);
        record_memcpy(false, static_cast<std::uint64_t>(p->srcDevice),
                      static_cast<std::uint64_t>(p->ByteCount));
      }
    } break;
    case API_CUDA_cuMemcpyDtoHAsync_v2:
    case API_CUDA_cuMemcpyDtoHAsync_v2_ptsz: {
      if (!is_exit) {
        cuMemcpyDtoHAsync_v2_params* p = static_cast<cuMemcpyDtoHAsync_v2_params*>(params);
        record_memcpy(false, static_cast<std::uint64_t>(p->srcDevice),
                      static_cast<std::uint64_t>(p->ByteCount));
      }
    } break;
    default:
      break;
  }

  g_reentry = false;
  pthread_mutex_unlock(&g_event_mutex);
}

namespace {

// The one part of this tool that runs while the GPU does. It parses nothing:
// the channel delivers whole pushes, a push is a whole record, and the encode
// stage is what reads them back. spec-02 section 5 is about not making this
// thread do work.
void* receiver_thread(void* argument) {
  CUcontext ctx = static_cast<CUcontext>(argument);

  pthread_mutex_lock(&g_mutex);
  ContextState* state = g_contexts[ctx];
  ChannelHost* host = &state->channel_host;
  pthread_mutex_unlock(&g_mutex);

  std::vector<char> buffer(g_config.channel_bytes);
  while (state->receiver == ReceiverState::kWorking) {
    const std::uint32_t received =
        host->recv(buffer.data(), static_cast<std::uint32_t>(buffer.size()));
    if (received == 0) {
      continue;
    }
    pthread_mutex_lock(&g_spool_mutex);
    const Status appended = g_spool.append(buffer.data(), received);
    pthread_mutex_unlock(&g_spool_mutex);
    if (!appended.is_ok()) {
      fail_fast(appended);
    }
  }
  state->receiver = ReceiverState::kFinished;
  return nullptr;
}

}  // namespace
