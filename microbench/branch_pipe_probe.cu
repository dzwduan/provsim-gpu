// Direct RTX 4090 taken-branch redirect probe. A runtime-uniform condition
// selects one of two exit paths. Retained SASS must show that their non-branch
// bodies are identical before the branch-resolving PMU counter is used.

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace {

void require(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
    std::exit(1);
  }
}

#define NVARCHSIM_BRANCH_BODY                 \
  "add.u32 probe_value, probe_value, 1;\n"   \
  "add.u32 probe_value, probe_value, 2;\n"   \
  "add.u32 probe_value, probe_value, 3;\n"   \
  "add.u32 probe_value, probe_value, 4;\n"   \
  "add.u32 probe_value, probe_value, 5;\n"   \
  "add.u32 probe_value, probe_value, 6;\n"   \
  "add.u32 probe_value, probe_value, 7;\n"   \
  "add.u32 probe_value, probe_value, 8;\n"

__global__ void branch_redirect(std::uint32_t mode, std::uint32_t seed,
                                std::uint32_t* not_taken_sink,
                                std::uint32_t* taken_sink) {
  asm volatile("{\n"
               ".reg .pred probe_pred;\n"
               ".reg .u32 probe_value;\n"
               "mov.u32 probe_value, %1;\n"
               "setp.ne.u32 probe_pred, %0, 0;\n"
               "@probe_pred bra.uni probe_taken;\n"
               NVARCHSIM_BRANCH_BODY
               "st.global.u32 [%2], probe_value;\n"
               "exit;\n"
               "probe_taken:\n"
               NVARCHSIM_BRANCH_BODY
               "st.global.u32 [%3], probe_value;\n"
               "exit;\n"
               "}\n"
               :
               : "r"(mode), "r"(seed), "l"(not_taken_sink), "l"(taken_sink)
               : "memory");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2 || (argv[1][0] != '0' && argv[1][0] != '1') || argv[1][1] != '\0') {
    std::fprintf(stderr, "usage: branch-pipe-probe 0|1\n");
    return 2;
  }
  const std::uint32_t mode = argv[1][0] == '1' ? 1u : 0u;
  std::uint32_t* device_sink = nullptr;
  require(cudaMalloc(&device_sink, 2 * sizeof(*device_sink)), "cudaMalloc sink");
  require(cudaMemset(device_sink, 0, 2 * sizeof(*device_sink)), "cudaMemset sink");
  branch_redirect<<<1, 32>>>(mode, 17u, device_sink, device_sink + 1);
  require(cudaGetLastError(), "branch_redirect launch");
  std::uint32_t sink[2] = {0, 0};
  require(cudaMemcpy(sink, device_sink, sizeof(sink), cudaMemcpyDeviceToHost),
          "cudaMemcpy sink");
  cudaFree(device_sink);
  std::printf("mode=%u not_taken_sink=%u taken_sink=%u\n", mode, sink[0], sink[1]);
  return (mode == 0 ? sink[0] == 53u && sink[1] == 0u
                    : sink[0] == 0u && sink[1] == 53u)
             ? 0
             : 1;
}
