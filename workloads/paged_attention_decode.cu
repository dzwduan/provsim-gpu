// Paged-attention decode proxy with a growing KV-cache working set.
//
// One block handles one attention head. Every launch has the same grid, block
// and resource footprint, while the block-table reach and final-block token
// count grow across decode steps. This isolates paged KV-cache access behavior;
// it does not implement projection, softmax, or model-quality semantics.

#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

constexpr int kTokensPerBlock = 16;
constexpr int kHeadDimension = 64;

[[noreturn]] void fail_cuda(cudaError_t error, const char* operation) {
  std::fprintf(stderr, "paged-attention: %s: %s\n", operation,
               cudaGetErrorString(error));
  std::exit(1);
}

void check_cuda(cudaError_t error, const char* operation) {
  if (error != cudaSuccess) {
    fail_cuda(error, operation);
  }
}

int argument(char** values, int count, int index, int fallback) {
  return count > index ? std::atoi(values[index]) : fallback;
}

__global__ void paged_attention(const float* query, const float* key_cache,
                                const float* value_cache,
                                const int* block_table, float* output,
                                int block_count, int head_count,
                                int token_count) {
  const int head = static_cast<int>(blockIdx.x);
  const int dimension = static_cast<int>(threadIdx.x);
  if (head >= head_count || dimension >= kHeadDimension) {
    return;
  }

  float accumulator = 0.0f;
  const float query_value = query[head * kHeadDimension + dimension];
  for (int logical_block = 0; logical_block < block_count; ++logical_block) {
    const int physical_block = block_table[logical_block];
    int tokens = kTokensPerBlock;
    if (logical_block + 1 == block_count &&
        token_count % kTokensPerBlock != 0) {
      tokens = token_count % kTokensPerBlock;
    }
    for (int token = 0; token < tokens; ++token) {
      const std::size_t index =
          ((static_cast<std::size_t>(physical_block) *
            static_cast<std::size_t>(head_count) +
            static_cast<std::size_t>(head)) *
               static_cast<std::size_t>(kTokensPerBlock) +
           static_cast<std::size_t>(token)) *
              static_cast<std::size_t>(kHeadDimension) +
          static_cast<std::size_t>(dimension);
      accumulator = fmaf(query_value * key_cache[index], value_cache[index],
                         accumulator);
    }
  }
  output[head * kHeadDimension + dimension] = accumulator;
}

}  // namespace

int main(int argc, char** argv) {
  const int layers = argument(argv, argc, 1, 4);
  const int heads = argument(argv, argc, 2, 8);
  const int decode_tokens = argument(argv, argc, 3, 32);
  const int prompt_tokens = argument(argv, argc, 4, 16);
  if (layers < 1 || heads < 1 || decode_tokens < 1 || prompt_tokens < 1) {
    std::fprintf(stderr,
                 "paged-attention: invalid arguments: layers=%d heads=%d "
                 "decode_tokens=%d prompt_tokens=%d\n",
                 layers, heads, decode_tokens, prompt_tokens);
    return 2;
  }

  const int maximum_tokens = prompt_tokens + decode_tokens - 1;
  const int maximum_blocks =
      (maximum_tokens + kTokensPerBlock - 1) / kTokensPerBlock;
  const std::size_t head_values =
      static_cast<std::size_t>(heads) * kHeadDimension;
  const std::size_t cache_values =
      static_cast<std::size_t>(maximum_blocks) *
      static_cast<std::size_t>(heads) * kTokensPerBlock * kHeadDimension;

  float* query = nullptr;
  float* key_cache = nullptr;
  float* value_cache = nullptr;
  float* output = nullptr;
  int* block_table = nullptr;
  check_cuda(cudaMalloc(&query, head_values * sizeof(float)),
             "cudaMalloc query");
  check_cuda(cudaMalloc(&key_cache, cache_values * sizeof(float)),
             "cudaMalloc key cache");
  check_cuda(cudaMalloc(&value_cache, cache_values * sizeof(float)),
             "cudaMalloc value cache");
  check_cuda(cudaMalloc(&output, head_values * sizeof(float)),
             "cudaMalloc output");
  check_cuda(cudaMalloc(&block_table,
                        static_cast<std::size_t>(maximum_blocks) * sizeof(int)),
             "cudaMalloc block table");

  check_cuda(cudaMemset(query, 1, head_values * sizeof(float)),
             "cudaMemset query");
  check_cuda(cudaMemset(key_cache, 2, cache_values * sizeof(float)),
             "cudaMemset key cache");
  check_cuda(cudaMemset(value_cache, 3, cache_values * sizeof(float)),
             "cudaMemset value cache");
  std::vector<int> host_table(static_cast<std::size_t>(maximum_blocks));
  for (int block = 0; block < maximum_blocks; ++block) {
    host_table[static_cast<std::size_t>(block)] = block;
  }
  check_cuda(cudaMemcpy(block_table, host_table.data(),
                        host_table.size() * sizeof(int),
                        cudaMemcpyHostToDevice),
             "copy block table");

  for (int token = 0; token < decode_tokens; ++token) {
    const int context_tokens = prompt_tokens + token;
    const int context_blocks =
        (context_tokens + kTokensPerBlock - 1) / kTokensPerBlock;
    for (int layer = 0; layer < layers; ++layer) {
      paged_attention<<<static_cast<unsigned int>(heads), kHeadDimension>>>(
          query, key_cache, value_cache, block_table, output, context_blocks,
          heads, context_tokens);
      check_cuda(cudaGetLastError(), "paged_attention launch");
    }
  }
  check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");

  std::vector<float> host_output(head_values);
  check_cuda(cudaMemcpy(host_output.data(), output,
                        host_output.size() * sizeof(float),
                        cudaMemcpyDeviceToHost),
             "copy output");
  double checksum = 0.0;
  for (float value : host_output) {
    checksum += value;
  }
  std::printf("paged_attention_decode layers=%d heads=%d prompt=%d decode=%d "
              "launches=%d checksum=%.9g\n",
              layers, heads, prompt_tokens, decode_tokens,
              layers * decode_tokens, checksum);

  check_cuda(cudaFree(query), "cudaFree query");
  check_cuda(cudaFree(key_cache), "cudaFree key cache");
  check_cuda(cudaFree(value_cache), "cudaFree value cache");
  check_cuda(cudaFree(output), "cudaFree output");
  check_cuda(cudaFree(block_table), "cudaFree block table");
  return 0;
}
