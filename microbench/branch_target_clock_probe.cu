// Direct RTX 4090 branch-to-target timing probe. A runtime-uniform condition
// selects one of two exit paths. Each path starts by reading clock64 and then
// executes the same opcode sequence; retained SASS is the acceptance gate.

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace {

constexpr int kRepetitions = 15;

void require(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
    std::exit(1);
  }
}

#define NVARCHSIM_CLOCK_PATH_BODY                  \
  "add.u32 probe_value, probe_value, 1;\n"         \
  "add.u32 probe_value, probe_value, 2;\n"         \
  "add.u32 probe_value, probe_value, 3;\n"         \
  "add.u32 probe_value, probe_value, 4;\n"         \
  "add.u32 probe_value, probe_value, 5;\n"         \
  "add.u32 probe_value, probe_value, 6;\n"         \
  "add.u32 probe_value, probe_value, 7;\n"         \
  "add.u32 probe_value, probe_value, 8;\n"

__global__ void branch_target_clock(std::uint32_t mode, std::uint32_t seed,
                                    unsigned long long* not_taken_cycles,
                                    unsigned long long* taken_cycles,
                                    std::uint32_t* not_taken_sink,
                                    std::uint32_t* taken_sink) {
  asm volatile("{\n"
               ".reg .pred probe_pred;\n"
               ".reg .u32 probe_value;\n"
               ".reg .u64 probe_begin, probe_end, probe_elapsed;\n"
               "mov.u32 probe_value, %1;\n"
               "setp.ne.u32 probe_pred, %0, 0;\n"
               "mov.u64 probe_begin, %%clock64;\n"
               "@probe_pred bra.uni probe_taken;\n"
               "mov.u64 probe_end, %%clock64;\n"
               "sub.u64 probe_elapsed, probe_end, probe_begin;\n"
               "st.global.u64 [%2], probe_elapsed;\n"
               NVARCHSIM_CLOCK_PATH_BODY
               "st.global.u32 [%4], probe_value;\n"
               "exit;\n"
               "probe_taken:\n"
               "mov.u64 probe_end, %%clock64;\n"
               "sub.u64 probe_elapsed, probe_end, probe_begin;\n"
               "st.global.u64 [%3], probe_elapsed;\n"
               NVARCHSIM_CLOCK_PATH_BODY
               "st.global.u32 [%5], probe_value;\n"
               "exit;\n"
               "}\n"
               :
               : "r"(mode), "r"(seed), "l"(not_taken_cycles), "l"(taken_cycles),
                 "l"(not_taken_sink), "l"(taken_sink)
               : "memory");
}

unsigned long long run_once(std::uint32_t mode, unsigned long long* device_cycles,
                            std::uint32_t* device_sink) {
  branch_target_clock<<<1, 32>>>(mode, 17u, device_cycles, device_cycles + 1,
                                 device_sink, device_sink + 1);
  require(cudaGetLastError(), "branch_target_clock launch");
  unsigned long long cycles = 0;
  require(cudaMemcpy(&cycles, device_cycles + mode, sizeof(cycles), cudaMemcpyDeviceToHost),
          "cudaMemcpy cycles");
  return cycles;
}

}  // namespace

int main() {
  unsigned long long* device_cycles = nullptr;
  std::uint32_t* device_sink = nullptr;
  require(cudaMalloc(&device_cycles, 2 * sizeof(*device_cycles)), "cudaMalloc cycles");
  require(cudaMalloc(&device_sink, 2 * sizeof(*device_sink)), "cudaMalloc sink");
  require(cudaMemset(device_cycles, 0, 2 * sizeof(*device_cycles)), "cudaMemset cycles");
  require(cudaMemset(device_sink, 0, 2 * sizeof(*device_sink)), "cudaMemset sink");

  (void)run_once(0, device_cycles, device_sink);
  (void)run_once(1, device_cycles, device_sink);
  for (int repetition = 0; repetition < kRepetitions; ++repetition) {
    const unsigned long long not_taken = run_once(0, device_cycles, device_sink);
    const unsigned long long taken = run_once(1, device_cycles, device_sink);
    const long long delta = static_cast<long long>(taken) - static_cast<long long>(not_taken);
    std::printf("repetition=%d not_taken=%llu taken=%llu delta=%lld\n", repetition,
                not_taken, taken, delta);
  }

  std::uint32_t sink[2] = {0, 0};
  require(cudaMemcpy(sink, device_sink, sizeof(sink), cudaMemcpyDeviceToHost),
          "cudaMemcpy sink");
  cudaFree(device_sink);
  cudaFree(device_cycles);
  return sink[0] == 53u && sink[1] == 53u ? 0 : 1;
}
