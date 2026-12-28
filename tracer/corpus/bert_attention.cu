#include <cuda_runtime.h>

#include <cstdio>

namespace {
constexpr int kHeads = 12;
constexpr int kSequence = 128;
constexpr int kHeadDim = 64;

__global__ void attention_scores(const float* query, const float* key, float* scores) {
  const int q = blockIdx.x;
  const int h = blockIdx.y;
  const int k = threadIdx.x;
  float value = 0.0f;
  for (int d = 0; d < kHeadDim; ++d) {
    const int qi = (h * kSequence + q) * kHeadDim + d;
    const int ki = (h * kSequence + k) * kHeadDim + d;
    value += query[qi] * key[ki];
  }
  scores[(h * kSequence + q) * kSequence + k] = value * 0.125f;
}

__global__ void attention_softmax(float* scores) {
  const int row = blockIdx.x;
  const int lane = threadIdx.x;
  __shared__ float values[kSequence];
  const int index = row * kSequence + lane;
  values[lane] = __expf(scores[index]);
  for (int stride = kSequence / 2; stride > 0; stride /= 2) {
    __syncthreads();
    if (lane < stride) values[lane] += values[lane + stride];
  }
  __syncthreads();
  scores[index] = values[lane] / values[0];
}

__global__ void attention_context(const float* scores, const float* value, float* output) {
  const int q = blockIdx.x;
  const int h = blockIdx.y;
  const int d = threadIdx.x;
  float result = 0.0f;
  for (int k = 0; k < kSequence; ++k) {
    result += scores[(h * kSequence + q) * kSequence + k] *
              value[(h * kSequence + k) * kHeadDim + d];
  }
  output[(h * kSequence + q) * kHeadDim + d] = result;
}
}  // namespace

int main() {
  constexpr size_t vectors = kHeads * kSequence * kHeadDim * sizeof(float);
  constexpr size_t matrix = kHeads * kSequence * kSequence * sizeof(float);
  float *query, *key, *value, *scores, *output;
  cudaMalloc(&query, vectors);
  cudaMalloc(&key, vectors);
  cudaMalloc(&value, vectors);
  cudaMalloc(&scores, matrix);
  cudaMalloc(&output, vectors);
  cudaMemset(query, 1, vectors);
  cudaMemset(key, 2, vectors);
  cudaMemset(value, 3, vectors);
  attention_scores<<<dim3(kSequence, kHeads), kSequence>>>(query, key, scores);
  attention_softmax<<<kHeads * kSequence, kSequence>>>(scores);
  attention_context<<<dim3(kSequence, kHeads), kHeadDim>>>(scores, value, output);
  const cudaError_t status = cudaDeviceSynchronize();
  std::printf("bert_attention status=%s\n", cudaGetErrorString(status));
  cudaFree(query); cudaFree(key); cudaFree(value); cudaFree(scores); cudaFree(output);
  return status == cudaSuccess ? 0 : 1;
}
