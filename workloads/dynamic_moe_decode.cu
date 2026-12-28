// Dynamic MoE decode proxy with fixed launch geometry and variable expert work.
//
// Every launch uses the same kernel, grid, block and resource footprint. A
// deterministic host-side route-load stream changes only the active token
// count, which changes the kernel's dynamic instruction count without changing
// its structural launch signature. This is a performance fixture, not a model
// quality workload or a claim about a production router distribution.

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {

struct LaunchSpec {
  int launch_index;
  int expert_id;
  int mode_tokens;
  int noise;
  int active_tokens;
  int segment_id;
};

[[noreturn]] void fail_cuda(cudaError_t error, const char* operation) {
  std::fprintf(stderr, "dynamic-moe: %s: %s\n", operation,
               cudaGetErrorString(error));
  std::exit(1);
}

void check_cuda(cudaError_t error, const char* operation) {
  if (error != cudaSuccess) {
    fail_cuda(error, operation);
  }
}

__global__ void dynamic_moe_ffn(float* output, int active_tokens,
                                int launch_index, int inner_iterations) {
  const int thread = blockIdx.x * blockDim.x + threadIdx.x;
  float accumulator = 0.001f * static_cast<float>((thread & 31) + 1);
  float gate = 0.0003f * static_cast<float>((launch_index % 17) + 1);

  for (int token = 0; token < active_tokens; ++token) {
    float value = static_cast<float>(((token + 1) * ((thread & 7) + 1)) & 255);
    value = value * 0.00390625f + gate;
    for (int iteration = 0; iteration < inner_iterations; ++iteration) {
      const float first_weight =
          0.97f + 0.001f * static_cast<float>((iteration + thread) & 3);
      const float second_weight =
          0.13f + 0.002f * static_cast<float>((token + iteration) & 7);
      const float hidden = fmaf(value, first_weight, accumulator);
      const float activated = hidden > 0.0f ? hidden : 0.0f;
      accumulator = fmaf(activated, second_weight, accumulator * 0.991f);
      gate = fmaf(gate, 0.999f, 0.00001f * activated);
    }
  }

  output[thread] = accumulator + gate;
}

int argument(char** values, int count, int index, int fallback) {
  return count > index ? std::atoi(values[index]) : fallback;
}

int clamp_tokens(int value) { return std::max(1, std::min(value, 320)); }

std::vector<LaunchSpec> route_loads(int launches, int seed, int experts) {
  std::mt19937 random(static_cast<unsigned int>(seed));
  std::uniform_int_distribution<int> expert_distribution(0, experts - 1);
  std::uniform_int_distribution<int> low_noise(-2, 2);
  std::uniform_int_distribution<int> medium_noise(-8, 8);
  std::uniform_int_distribution<int> high_noise(-24, 24);

  std::vector<LaunchSpec> specifications;
  specifications.reserve(static_cast<std::size_t>(launches));
  for (int index = 0; index < launches; ++index) {
    const int segment = (3 * index) / std::max(1, launches);
    int mode = 8;
    int noise = low_noise(random);
    if (segment == 1) {
      mode = 64;
      noise = medium_noise(random);
    } else if (segment == 2) {
      mode = 256;
      noise = high_noise(random);
    }
    specifications.push_back({index, expert_distribution(random), mode, noise,
                              clamp_tokens(mode + noise), segment});
  }
  return specifications;
}

}  // namespace

int main(int argc, char** argv) {
  const int launches = argument(argv, argc, 1, 180);
  const int seed = argument(argv, argc, 2, 4517);
  const int experts = argument(argv, argc, 3, 12);
  const int grid_blocks = argument(argv, argc, 4, 4);
  const int block_threads = argument(argv, argc, 5, 128);
  const int inner_iterations = argument(argv, argc, 6, 4);
  if (launches < 1 || experts < 1 || grid_blocks < 1 ||
      block_threads < 32 || inner_iterations < 1) {
    std::fprintf(stderr,
                 "dynamic-moe: invalid arguments: launches=%d experts=%d "
                 "grid_blocks=%d block_threads=%d inner_iterations=%d\n",
                 launches, experts, grid_blocks, block_threads,
                 inner_iterations);
    return 2;
  }

  const std::vector<LaunchSpec> specifications =
      route_loads(launches, seed, experts);
  float* output = nullptr;
  const std::size_t output_count =
      static_cast<std::size_t>(grid_blocks) *
      static_cast<std::size_t>(block_threads);
  check_cuda(cudaMalloc(&output, output_count * sizeof(float)),
             "cudaMalloc output");

  std::printf("dynamic_moe_decode launches=%d experts=%d seed=%d\n",
              launches, experts, seed);
  std::printf("grid_blocks=%d block_threads=%d inner_iterations=%d\n",
              grid_blocks, block_threads, inner_iterations);
  std::fflush(stdout);

  const dim3 grid(static_cast<unsigned int>(grid_blocks), 1, 1);
  const dim3 block(static_cast<unsigned int>(block_threads), 1, 1);
  for (const LaunchSpec& specification : specifications) {
    dynamic_moe_ffn<<<grid, block>>>(output, specification.active_tokens,
                                     specification.launch_index,
                                     inner_iterations);
    check_cuda(cudaGetLastError(), "dynamic_moe_ffn launch");
  }
  check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
  check_cuda(cudaFree(output), "cudaFree output");
  std::printf("launches_done total_launches=%d\n", launches);
  return 0;
}
