#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

constexpr std::uint64_t kLineBytes = 128;

void require(cudaError_t status, const char* operation) {
  if (status == cudaSuccess) {
    return;
  }
  std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
  std::exit(1);
}

__device__ __forceinline__ std::uint64_t load_ca(
    const std::uint64_t* address) {
  std::uint64_t value = 0;
  asm volatile("ld.global.ca.u64 %0, [%1];"
               : "=l"(value)
               : "l"(address)
               : "memory");
  return value;
}

__global__ void initialize_selected(std::uint8_t* allocation,
                                    const std::uint32_t* selected,
                                    std::uint32_t selected_count) {
  const std::uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= selected_count) {
    return;
  }
  const std::uint32_t next =
      index + 1u == selected_count ? selected[0] : selected[index + 1u];
  std::uint64_t* line = reinterpret_cast<std::uint64_t*>(
      allocation + static_cast<std::uint64_t>(selected[index]) * kLineBytes);
  *line = reinterpret_cast<std::uint64_t>(
      allocation + static_cast<std::uint64_t>(next) * kLineBytes);
}

struct ProbeResult {
  std::uint64_t cycles;
  std::uint64_t value;
};

__global__ void run_selected_chain(const std::uint64_t* first,
                                   std::uint64_t warm_steps,
                                   std::uint64_t measured_steps,
                                   ProbeResult* result) {
  std::uint64_t address = reinterpret_cast<std::uint64_t>(first);
  for (std::uint64_t index = 0; index < warm_steps; ++index) {
    address = load_ca(reinterpret_cast<const std::uint64_t*>(address));
  }
  const std::uint64_t began = clock64();
  for (std::uint64_t index = 0; index < measured_steps; ++index) {
    address = load_ca(reinterpret_cast<const std::uint64_t*>(address));
  }
  const std::uint64_t ended = clock64();
  result->cycles = ended - began;
  result->value = address;
}

enum class MappingKind {
  Low,
  XorShift,
  XorFold,
};

std::uint32_t mapped_set(std::uint64_t line, MappingKind kind,
                         unsigned shift) {
  if (kind == MappingKind::Low) {
    return static_cast<std::uint32_t>(line & 3u);
  }
  if (kind == MappingKind::XorShift) {
    return static_cast<std::uint32_t>((line ^ (line >> shift)) & 3u);
  }
  std::uint32_t set = 0;
  while (line != 0) {
    set ^= static_cast<std::uint32_t>(line & 3u);
    line >>= 2u;
  }
  return set;
}

const char* kind_name(MappingKind kind) {
  switch (kind) {
    case MappingKind::Low:
      return "low2";
    case MappingKind::XorShift:
      return "low2_xor_high2";
    case MappingKind::XorFold:
      return "xor_fold_2";
  }
  return "unknown";
}

double median(std::vector<double>* values) {
  std::sort(values->begin(), values->end());
  return (*values)[values->size() / 2];
}

void usage(std::FILE* out) {
  std::fprintf(out,
               "usage: l1-hash-probe [--repetitions N]\n"
               "\n"
               "Tests four-set index candidates with steady-state dependent chains.\n");
}

}  // namespace

int main(int argc, char** argv) {
  int repetitions = 9;
  for (int index = 1; index < argc; ++index) {
    const std::string argument(argv[index]);
    if (argument == "--help" || argument == "-h") {
      usage(stdout);
      return 0;
    }
    if (argument == "--repetitions" && index + 1 < argc) {
      repetitions = std::atoi(argv[++index]);
      if (repetitions <= 0 || repetitions > 31) {
        usage(stderr);
        return 2;
      }
      continue;
    }
    usage(stderr);
    return 2;
  }

  int device = 0;
  require(cudaGetDevice(&device), "cudaGetDevice");
  cudaDeviceProp properties;
  require(cudaGetDeviceProperties(&properties, device),
          "cudaGetDeviceProperties");

  constexpr std::uint32_t kCandidateRegionLines = 32768;
  constexpr std::uint32_t kAllocationLines = kCandidateRegionLines;
  std::uint8_t* allocation = nullptr;
  std::uint32_t* device_selected = nullptr;
  ProbeResult* device_result = nullptr;
  require(cudaMalloc(&allocation,
                     static_cast<std::size_t>(kAllocationLines) * kLineBytes),
          "cudaMalloc allocation");
  require(cudaMalloc(&device_selected,
                     kCandidateRegionLines * sizeof(*device_selected)),
          "cudaMalloc selected");
  require(cudaMalloc(&device_result, sizeof(*device_result)),
          "cudaMalloc result");
  require(cudaFuncSetCacheConfig(run_selected_chain, cudaFuncCachePreferL1),
          "cudaFuncSetCacheConfig");

  const std::uint32_t target_lines[] = {0, 1, 2, 3, 17, 257};
  const std::uint32_t candidate_counts[] = {64,  128, 224, 256, 288,
                                            320, 384, 512, 768, 1024,
                                            1280, 1536, 2048, 3072};
  std::vector<std::pair<MappingKind, unsigned> > mappings;
  mappings.push_back(std::make_pair(MappingKind::Low, 0));
  for (unsigned shift = 2; shift <= 20; shift += 2) {
    mappings.push_back(std::make_pair(MappingKind::XorShift, shift));
  }
  mappings.push_back(std::make_pair(MappingKind::XorFold, 0));

  std::printf("# gpu=%s cc=%d%d repetitions=%d line_bytes=%llu\n",
              properties.name, properties.major, properties.minor,
              repetitions, static_cast<unsigned long long>(kLineBytes));
  std::printf("mapping_kind,shift,target_line,candidate_count,"
              "candidate_last_line,cycles_per_access,min_cycles_per_access,"
              "max_cycles_per_access\n");

  const std::uint64_t absolute_first_line =
      reinterpret_cast<std::uint64_t>(allocation) / kLineBytes;
  for (std::size_t mapping_index = 0; mapping_index < mappings.size();
       ++mapping_index) {
    const MappingKind kind = mappings[mapping_index].first;
    const unsigned shift = mappings[mapping_index].second;
    for (std::size_t target_index = 0;
         target_index < sizeof(target_lines) / sizeof(target_lines[0]);
         ++target_index) {
      const std::uint32_t target_line = target_lines[target_index];
      const std::uint32_t target_set = mapped_set(
          absolute_first_line + target_line, kind, shift);
      std::vector<std::uint32_t> selected;
      for (std::uint32_t line = 0;
           line < kCandidateRegionLines &&
           selected.size() < candidate_counts[
                                    sizeof(candidate_counts) /
                                        sizeof(candidate_counts[0]) -
                                    1];
           ++line) {
        if (line != target_line &&
            mapped_set(absolute_first_line + line, kind, shift) ==
                target_set) {
          selected.push_back(line);
        }
      }
      if (selected.size() < candidate_counts[
                                sizeof(candidate_counts) /
                                    sizeof(candidate_counts[0]) -
                                1]) {
        std::fprintf(stderr, "candidate region is too small\n");
        return 1;
      }
      require(cudaMemcpy(device_selected, selected.data(),
                         selected.size() * sizeof(selected[0]),
                         cudaMemcpyHostToDevice),
              "cudaMemcpy selected");

      for (std::size_t count_index = 0;
           count_index < sizeof(candidate_counts) /
                             sizeof(candidate_counts[0]);
           ++count_index) {
        const std::uint32_t count = candidate_counts[count_index];
        initialize_selected<<<(count + 255u) / 256u, 256>>>(
            allocation, device_selected, count);
        require(cudaGetLastError(), "initialize_selected launch");
        require(cudaDeviceSynchronize(), "initialize_selected");
        const std::uint64_t measured_steps = std::max<std::uint64_t>(
            65536u, static_cast<std::uint64_t>(count) * 256u);
        std::vector<double> samples;
        for (int repetition = 0; repetition < repetitions; ++repetition) {
          run_selected_chain<<<1, 1>>>(
              reinterpret_cast<const std::uint64_t*>(
                  allocation + static_cast<std::uint64_t>(selected[0]) *
                                   kLineBytes),
              static_cast<std::uint64_t>(count) * 8u, measured_steps,
              device_result);
          require(cudaGetLastError(), "run_selected_chain launch");
          ProbeResult result;
          require(cudaMemcpy(&result, device_result, sizeof(result),
                             cudaMemcpyDeviceToHost),
                  "cudaMemcpy result");
          if (result.value < reinterpret_cast<std::uint64_t>(allocation) ||
              result.value >= reinterpret_cast<std::uint64_t>(allocation) +
                                  static_cast<std::uint64_t>(kAllocationLines) *
                                      kLineBytes) {
            std::fprintf(stderr, "selected chain returned an invalid address\n");
            return 1;
          }
          samples.push_back(static_cast<double>(result.cycles) /
                            static_cast<double>(measured_steps));
        }
        const double central = median(&samples);
        std::printf("%s,%u,%u,%u,%u,%.4f,%.4f,%.4f\n", kind_name(kind),
                    shift, target_line, count, selected[count - 1u], central,
                    samples.front(), samples.back());
      }
    }
  }

  cudaFree(device_result);
  cudaFree(device_selected);
  cudaFree(allocation);
  return 0;
}
