// CIFAR ResNet-20 inference workload for target-selected tracing.
//
// The graph follows the 6n + 2, n=3 architecture from He et al., CVPR 2016.
// Parameters and input are deterministic performance fixtures, not trained
// CIFAR-10 values, so this program does not measure classification accuracy.

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

constexpr int kThreads = 256;

struct Layer {
    int in_channels;
    int out_channels;
    int in_extent;
    int out_extent;
    int stride;
    size_t weight_offset;
    size_t bn_offset;
};

[[noreturn]] void fail(const char* message) {
    std::fprintf(stderr, "resnet20: %s\n", message);
    std::exit(1);
}

void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "resnet20: %s: %s\n", operation,
                     cudaGetErrorString(status));
        std::exit(1);
    }
}

int output_extent(int input, int stride) {
    return (input - 1) / stride + 1;
}

__global__ void conv3x3_nchw(const float* input, const float* weights,
                             float* output, int in_channels,
                             int out_channels, int in_extent,
                             int out_extent, int stride) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int elements = out_channels * out_extent * out_extent;
    if (index >= elements) {
        return;
    }

    const int plane = out_extent * out_extent;
    const int out_channel = index / plane;
    const int spatial = index - out_channel * plane;
    const int out_y = spatial / out_extent;
    const int out_x = spatial - out_y * out_extent;
    float sum = 0.0f;

    for (int in_channel = 0; in_channel < in_channels; ++in_channel) {
        for (int kernel_y = 0; kernel_y < 3; ++kernel_y) {
            const int in_y = out_y * stride + kernel_y - 1;
            if (in_y < 0 || in_y >= in_extent) {
                continue;
            }
            for (int kernel_x = 0; kernel_x < 3; ++kernel_x) {
                const int in_x = out_x * stride + kernel_x - 1;
                if (in_x < 0 || in_x >= in_extent) {
                    continue;
                }
                const int input_index =
                    (in_channel * in_extent + in_y) * in_extent + in_x;
                const int weight_index =
                    ((out_channel * in_channels + in_channel) * 3 + kernel_y) *
                        3 +
                    kernel_x;
                sum = fmaf(input[input_index], weights[weight_index], sum);
            }
        }
    }
    output[index] = sum;
}

__global__ void batch_norm_relu(float* values, const float* scale,
                                const float* bias, int channels, int extent,
                                int apply_relu) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int plane = extent * extent;
    const int elements = channels * plane;
    if (index >= elements) {
        return;
    }
    const int channel = index / plane;
    float value = fmaf(values[index], scale[channel], bias[channel]);
    if (apply_relu && value < 0.0f) {
        value = 0.0f;
    }
    values[index] = value;
}

__global__ void residual_add_relu(float* main_path, const float* shortcut,
                                  int in_channels, int out_channels,
                                  int in_extent, int out_extent, int stride) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int plane = out_extent * out_extent;
    const int elements = out_channels * plane;
    if (index >= elements) {
        return;
    }

    const int out_channel = index / plane;
    const int spatial = index - out_channel * plane;
    const int out_y = spatial / out_extent;
    const int out_x = spatial - out_y * out_extent;
    float residual = 0.0f;
    if (stride == 1) {
        residual = shortcut[index];
    } else {
        const int channel_pad = (out_channels - in_channels) / 2;
        if (out_channel >= channel_pad &&
            out_channel < channel_pad + in_channels) {
            const int in_channel = out_channel - channel_pad;
            const int in_y = out_y * stride;
            const int in_x = out_x * stride;
            residual =
                shortcut[(in_channel * in_extent + in_y) * in_extent + in_x];
        }
    }

    const float value = main_path[index] + residual;
    main_path[index] = value > 0.0f ? value : 0.0f;
}

__global__ void global_average_pool(const float* input, float* output,
                                    int channels, int extent) {
    const int channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel >= channels) {
        return;
    }
    const int plane = extent * extent;
    float sum = 0.0f;
    for (int spatial = 0; spatial < plane; ++spatial) {
        sum += input[channel * plane + spatial];
    }
    output[channel] = sum / static_cast<float>(plane);
}

__global__ void fully_connected(const float* input, const float* weights,
                                const float* bias, float* output,
                                int input_features, int output_features) {
    const int out_feature = blockIdx.x * blockDim.x + threadIdx.x;
    if (out_feature >= output_features) {
        return;
    }
    float sum = bias[out_feature];
    for (int in_feature = 0; in_feature < input_features; ++in_feature) {
        sum = fmaf(input[in_feature],
                   weights[out_feature * input_features + in_feature], sum);
    }
    output[out_feature] = sum;
}

}  // namespace

int main() {
    std::vector<Layer> layers;
    std::vector<float> weights;
    std::vector<float> bn_scale;
    std::vector<float> bn_bias;

    auto append_layer = [&](int in_channels, int out_channels, int in_extent,
                            int stride) {
        Layer layer{};
        layer.in_channels = in_channels;
        layer.out_channels = out_channels;
        layer.in_extent = in_extent;
        layer.out_extent = output_extent(in_extent, stride);
        layer.stride = stride;
        layer.weight_offset = weights.size();
        layer.bn_offset = bn_scale.size();

        const size_t weight_count =
            static_cast<size_t>(out_channels) * in_channels * 3 * 3;
        weights.resize(weights.size() + weight_count);
        const float amplitude =
            std::sqrt(2.0f / static_cast<float>(in_channels * 3 * 3));
        for (size_t index = 0; index < weight_count; ++index) {
            const int centered = static_cast<int>(
                                     (index * 17 + layers.size() * 13) % 29) -
                                 14;
            weights[layer.weight_offset + index] =
                amplitude * static_cast<float>(centered) / 14.0f;
        }

        bn_scale.resize(bn_scale.size() + out_channels);
        bn_bias.resize(bn_bias.size() + out_channels);
        for (int channel = 0; channel < out_channels; ++channel) {
            const size_t index = layer.bn_offset + channel;
            bn_scale[index] =
                0.95f + 0.005f * static_cast<float>((index * 7) % 11);
            bn_bias[index] =
                0.002f * static_cast<float>(static_cast<int>((index * 5) % 9) - 4);
        }
        layers.push_back(layer);
    };

    append_layer(3, 16, 32, 1);
    int channels = 16;
    int extent = 32;
    for (int stage = 0; stage < 3; ++stage) {
        const int stage_channels = 16 << stage;
        for (int block = 0; block < 3; ++block) {
            const int stride = stage > 0 && block == 0 ? 2 : 1;
            append_layer(channels, stage_channels, extent, stride);
            extent = output_extent(extent, stride);
            channels = stage_channels;
            append_layer(channels, channels, extent, 1);
        }
    }
    if (layers.size() != 19 || channels != 64 || extent != 8) {
        fail("internal graph construction failed");
    }

    const size_t fc_weight_offset = weights.size();
    constexpr int kClasses = 10;
    weights.resize(weights.size() + kClasses * channels);
    for (int index = 0; index < kClasses * channels; ++index) {
        const int centered = (index * 11 + 3) % 23 - 11;
        weights[fc_weight_offset + index] =
            0.025f * static_cast<float>(centered) / 11.0f;
    }
    std::vector<float> fc_bias(kClasses);
    for (int index = 0; index < kClasses; ++index) {
        fc_bias[index] = 0.001f * static_cast<float>(index - 5);
    }

    std::vector<float> input(3 * 32 * 32);
    for (size_t index = 0; index < input.size(); ++index) {
        input[index] =
            static_cast<float>(static_cast<int>((index * 19 + 7) % 61) - 30) /
            30.0f;
    }

    float* device_input = nullptr;
    float* device_weights = nullptr;
    float* device_bn_scale = nullptr;
    float* device_bn_bias = nullptr;
    float* device_fc_bias = nullptr;
    float* buffers[3] = {nullptr, nullptr, nullptr};
    float* device_pool = nullptr;
    float* device_logits = nullptr;
    const size_t max_activation_elements = 16 * 32 * 32;

    check_cuda(cudaMalloc(reinterpret_cast<void**>(&device_input),
                          input.size() * sizeof(float)),
               "cudaMalloc input");
    check_cuda(cudaMalloc(reinterpret_cast<void**>(&device_weights),
                          weights.size() * sizeof(float)),
               "cudaMalloc weights");
    check_cuda(cudaMalloc(reinterpret_cast<void**>(&device_bn_scale),
                          bn_scale.size() * sizeof(float)),
               "cudaMalloc batch-norm scale");
    check_cuda(cudaMalloc(reinterpret_cast<void**>(&device_bn_bias),
                          bn_bias.size() * sizeof(float)),
               "cudaMalloc batch-norm bias");
    check_cuda(cudaMalloc(reinterpret_cast<void**>(&device_fc_bias),
                          fc_bias.size() * sizeof(float)),
               "cudaMalloc fully-connected bias");
    for (float*& buffer : buffers) {
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&buffer),
                              max_activation_elements * sizeof(float)),
                   "cudaMalloc activation buffer");
    }
    check_cuda(cudaMalloc(reinterpret_cast<void**>(&device_pool),
                          channels * sizeof(float)),
               "cudaMalloc pooling output");
    check_cuda(cudaMalloc(reinterpret_cast<void**>(&device_logits),
                          kClasses * sizeof(float)),
               "cudaMalloc logits");

    check_cuda(cudaMemcpy(device_input, input.data(), input.size() * sizeof(float),
                          cudaMemcpyHostToDevice),
               "copy input");
    check_cuda(cudaMemcpy(device_weights, weights.data(),
                          weights.size() * sizeof(float), cudaMemcpyHostToDevice),
               "copy weights");
    check_cuda(cudaMemcpy(device_bn_scale, bn_scale.data(),
                          bn_scale.size() * sizeof(float), cudaMemcpyHostToDevice),
               "copy batch-norm scale");
    check_cuda(cudaMemcpy(device_bn_bias, bn_bias.data(),
                          bn_bias.size() * sizeof(float), cudaMemcpyHostToDevice),
               "copy batch-norm bias");
    check_cuda(cudaMemcpy(device_fc_bias, fc_bias.data(),
                          fc_bias.size() * sizeof(float), cudaMemcpyHostToDevice),
               "copy fully-connected bias");

    int launches = 0;
    auto run_layer = [&](const Layer& layer, const float* layer_input,
                         float* layer_output, int apply_relu) {
        const int elements =
            layer.out_channels * layer.out_extent * layer.out_extent;
        const int blocks = (elements + kThreads - 1) / kThreads;
        conv3x3_nchw<<<blocks, kThreads>>>(
            layer_input, device_weights + layer.weight_offset, layer_output,
            layer.in_channels, layer.out_channels, layer.in_extent,
            layer.out_extent, layer.stride);
        check_cuda(cudaGetLastError(), "launch conv3x3_nchw");
        ++launches;
        batch_norm_relu<<<blocks, kThreads>>>(
            layer_output, device_bn_scale + layer.bn_offset,
            device_bn_bias + layer.bn_offset, layer.out_channels,
            layer.out_extent, apply_relu);
        check_cuda(cudaGetLastError(), "launch batch_norm_relu");
        ++launches;
    };

    run_layer(layers[0], device_input, buffers[0], 1);
    float* current = buffers[0];
    float* first_path = buffers[1];
    float* second_path = buffers[2];
    channels = 16;
    extent = 32;
    size_t layer_index = 1;

    for (int stage = 0; stage < 3; ++stage) {
        for (int block = 0; block < 3; ++block) {
            const Layer& first = layers[layer_index++];
            const Layer& second = layers[layer_index++];
            run_layer(first, current, first_path, 1);
            run_layer(second, first_path, second_path, 0);

            const int elements =
                second.out_channels * second.out_extent * second.out_extent;
            const int blocks = (elements + kThreads - 1) / kThreads;
            residual_add_relu<<<blocks, kThreads>>>(
                second_path, current, channels, second.out_channels, extent,
                second.out_extent, first.stride);
            check_cuda(cudaGetLastError(), "launch residual_add_relu");
            ++launches;

            float* old_current = current;
            current = second_path;
            second_path = old_current;
            channels = second.out_channels;
            extent = second.out_extent;
        }
    }
    if (layer_index != layers.size() || channels != 64 || extent != 8) {
        fail("forward graph did not consume all layers");
    }

    global_average_pool<<<1, kThreads>>>(current, device_pool, channels, extent);
    check_cuda(cudaGetLastError(), "launch global_average_pool");
    ++launches;
    fully_connected<<<1, kThreads>>>(
        device_pool, device_weights + fc_weight_offset, device_fc_bias,
        device_logits, channels, kClasses);
    check_cuda(cudaGetLastError(), "launch fully_connected");
    ++launches;
    check_cuda(cudaDeviceSynchronize(), "run forward pass");

    std::vector<float> logits(kClasses);
    check_cuda(cudaMemcpy(logits.data(), device_logits,
                          logits.size() * sizeof(float), cudaMemcpyDeviceToHost),
               "copy logits");
    float checksum = 0.0f;
    for (int index = 0; index < kClasses; ++index) {
        if (!std::isfinite(logits[index])) {
            fail("forward pass produced a non-finite logit");
        }
        checksum += static_cast<float>(index + 1) * logits[index];
    }
    const int predicted = static_cast<int>(
        std::max_element(logits.begin(), logits.end()) - logits.begin());
    if (launches != 49) {
        fail("unexpected kernel launch count");
    }
    std::printf(
        "resnet20 weighted_layers=20 launches=%d predicted=%d checksum=%.9g\n",
        launches, predicted, checksum);

    check_cuda(cudaFree(device_logits), "cudaFree logits");
    check_cuda(cudaFree(device_pool), "cudaFree pooling output");
    for (float* buffer : buffers) {
        check_cuda(cudaFree(buffer), "cudaFree activation buffer");
    }
    check_cuda(cudaFree(device_fc_bias), "cudaFree fully-connected bias");
    check_cuda(cudaFree(device_bn_bias), "cudaFree batch-norm bias");
    check_cuda(cudaFree(device_bn_scale), "cudaFree batch-norm scale");
    check_cuda(cudaFree(device_weights), "cudaFree weights");
    check_cuda(cudaFree(device_input), "cudaFree input");
    return 0;
}
