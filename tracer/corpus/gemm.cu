// The corpus kernel that is a workload rather than a mechanism.
//
// Every other program this project measures isolates one thing: a dependent
// chain, a bank conflict, a fetch footprint. A tiled GEMM isolates nothing. Its
// inner loop holds a global load, a shared store, a barrier, a shared load and
// a run of FFMA, and what it costs is the interaction of all of them -- which
// is the reason it is here. The correlation figures in docs/validation come
// from rows that each hold one mechanism still, and a reader is entitled to ask
// what the model does when the mechanisms are not separated.
//
// It is a corpus program and not a microbenchmark row, so it carries its own
// host side; what it does not carry is its own ground truth. DR-0006 fixes that
// for every measured region in this project and this program meets it by using
// the same machinery the rows use rather than a second copy:
//
//     the region        microbench/harness.cuh's two macros, so the interval is
//                       a difference of two in-kernel clock64() reads and the
//                       delimiters are the same two instructions as every row's
//     one resident CTA  the shared-memory reservation below, counted per SM by
//                       the harness's %smid registration and asserted here
//                       against what the machine reported, not against what the
//                       launch asked for
//     locked clocks     microbench/clock_lock.h, and the outcome is printed in
//                       every branch because a record that does not say what
//                       the clock did is not a measurement
//     stored SASS       cuobjdump at build time, and validate::
//                       extract_sass_region reads the region back out of it and
//                       checks its instruction count against the number
//                       recorded below, so a toolchain that hoisted half the
//                       k-loop out of the region fails here rather than
//                       reporting a smaller number
//
// It also writes the region declaration nvas-sim replays against, in the same
// form microbench-run --trace writes, so the container this program produces
// under the NVBit tool can be replayed over exactly the interval the clock
// difference charged for.
//
//     ./gemm --sass gemm.sass --region-out gemm.region.txt
//     CUDA_INJECTION64_PATH=nvtrc_trace.so NVTRC_OUT=gemm.nvtrc ./gemm ...
//     nvas-sim --config ... --region gemm.region.txt gemm.nvtrc

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "../../microbench/clock_lock.h"
#include "../../microbench/harness.cuh"
#include "validate/sass_region.h"

namespace {

namespace validate = nvarchsim::validate;

// The tile is 32 by 32 so that one CTA is 32 warps and a warp holds one row of
// the output tile: a warp's 32 lanes then read one shared row broadcast and 32
// distinct shared columns, which is the access pattern a GEMM has and not one
// contrived to avoid conflicts.
//
// The block is one-dimensional and the row and column are derived from the lane
// index, because the harness's region macros index their per-warp output by
// blockIdx.x and threadIdx.x alone. A two-dimensional block would give every
// warp of a column the same slot and the intervals would overwrite each other.
constexpr int kTile = 32;

// Instructions between the two clock reads, per architecture, as the listing
// holds them. Recorded rather than derived for the reason
// microbench/rows/instruction_supply.cu records its block size: the source asks
// for a k-loop and the toolchain decides what that is, so the number that says
// the region was not eliminated has to come from a listing that was read. A
// value of zero means this architecture has not been measured yet and the run
// prints what it found instead of checking it.
struct RegionSize {
  const char* architecture;
  std::size_t instructions;
};
const RegionSize kRegionSizes[] = {
    {"sm_89", 96},
    {"sm_80", 96},
};

__global__ void gemm_tile32(RegionOutput out, const float* a, const float* b, float* c, int n,
                            int tiles) {
  // The reservation is dynamic shared memory and the tiles live in the front of
  // it. A static declaration of two 32 by 32 tiles would be 8 KB and would let
  // a second CTA onto the SM; the rest of the reservation is not addressed by
  // anything and exists only to make that impossible.
  extern __shared__ float shared[];
  float* tile_a = shared;
  float* tile_b = shared + kTile * kTile;

  const int row = static_cast<int>(threadIdx.x) / kTile;
  const int column = static_cast<int>(threadIdx.x) % kTile;
  const int tile_row = blockIdx.x / (n / kTile);
  const int tile_column = blockIdx.x % (n / kTile);
  const int global_row = tile_row * kTile + row;
  const int global_column = tile_column * kTile + column;

  float sum = 0.0f;

  NVARCHSIM_REGION_BEGIN(out);
  for (int t = 0; t < tiles; ++t) {
    tile_a[row * kTile + column] = a[global_row * n + t * kTile + column];
    tile_b[row * kTile + column] = b[(t * kTile + row) * n + global_column];
    __syncthreads();
#pragma unroll
    for (int k = 0; k < kTile; ++k) {
      sum = fmaf(tile_a[row * kTile + k], tile_b[k * kTile + column], sum);
    }
    __syncthreads();
  }
  // One warp is one row of the tile, so the operations a warp issued are the
  // FFMA of one thread and the passes are the k-tiles it went round. Both are
  // per warp, which is the unit the region interval is stored in.
  NVARCHSIM_REGION_END(out, static_cast<unsigned long long>(tiles) * kTile,
                       static_cast<unsigned long long>(tiles));

  c[global_row * n + global_column] = sum;
}

struct Options {
  Options() : n(1024), blocks(0), repeats(15), sass(), region_out() {}
  int n;
  int blocks;  // 0 means the whole grid
  int repeats;
  std::string sass;
  std::string region_out;
};

void write_usage(std::FILE* out) {
  std::fprintf(out,
               "usage: gemm [--n <size>] [--blocks <count>] [--repeats <count>]\n"
               "            [--sass <listing>] [--region-out <file>]\n"
               "\n"
               "A tiled single-precision GEMM measured over the two in-kernel clock reads\n"
               "of DR-0006, with one CTA per SM forced by a shared-memory reservation and\n"
               "asserted against what the machine reported.\n"
               "\n"
               "  --n <size>         the matrix order, a multiple of 32; 1024 by default\n"
               "  --blocks <count>   launch only the first <count> CTAs of the grid. One is\n"
               "                     what a trace wants: the container then holds one CTA's\n"
               "                     warps and the replay charges for the same region the\n"
               "                     clock difference did. The whole grid by default.\n"
               "  --repeats <count>  launches to take the median interval over; 15 by\n"
               "                     default, which is what the microbenchmark record uses.\n"
               "                     One is what a trace wants: the tool writes one container\n"
               "                     per process and fifteen launches put fifteen of the same\n"
               "                     region in it.\n"
               "  --sass <listing>   the stored cuobjdump -sass listing of this binary. With\n"
               "                     it the region is read back out of the listing and its\n"
               "                     instruction count checked; without it the run reports\n"
               "                     that the region was not inspected.\n"
               "  --region-out <f>   where to write the region declaration nvas-sim replays\n"
               "                     against. Requires --sass: the two clock reads are\n"
               "                     visible in a listing and not in a container.\n");
}

bool parse_options(int argc, char** argv, Options* out) {
  for (int i = 1; i < argc; ++i) {
    const std::string argument(argv[i]);
    const bool has_value = i + 1 < argc;
    if (argument == "--help" || argument == "-h") {
      write_usage(stdout);
      std::exit(0);
    }
    if (argument == "--n" && has_value) {
      out->n = std::atoi(argv[++i]);
      continue;
    }
    if (argument == "--blocks" && has_value) {
      out->blocks = std::atoi(argv[++i]);
      continue;
    }
    if (argument == "--repeats" && has_value) {
      out->repeats = std::atoi(argv[++i]);
      continue;
    }
    if (argument == "--sass" && has_value) {
      out->sass = argv[++i];
      continue;
    }
    if (argument == "--region-out" && has_value) {
      out->region_out = argv[++i];
      continue;
    }
    std::fprintf(stderr, "gemm: unrecognised argument %s\n", argument.c_str());
    write_usage(stderr);
    return false;
  }
  if (out->n <= 0 || (out->n % kTile) != 0) {
    std::fprintf(stderr, "gemm: --n must be a positive multiple of %d\n", kTile);
    return false;
  }
  if (out->repeats <= 0) {
    std::fprintf(stderr, "gemm: --repeats must be positive\n");
    return false;
  }
  if (!out->region_out.empty() && out->sass.empty()) {
    std::fprintf(stderr,
                 "gemm: --region-out needs --sass; the two clock reads that delimit the region\n"
                 "are visible in a listing and not in a container\n");
    return false;
  }
  return true;
}

bool check(cudaError_t error, const char* what) {
  if (error == cudaSuccess) {
    return true;
  }
  std::fprintf(stderr, "gemm: %s failed: %s\n", what, cudaGetErrorString(error));
  return false;
}

double median_of(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  const std::size_t middle = values.size() / 2;
  if ((values.size() % 2) == 1) {
    return values[middle];
  }
  return 0.5 * (values[middle - 1] + values[middle]);
}

std::string architecture_of(const cudaDeviceProp& properties) {
  std::ostringstream text;
  text << "sm_" << properties.major << properties.minor;
  return text.str();
}

}  // namespace

int main(int argc, char** argv) {
  Options options;
  if (!parse_options(argc, argv, &options)) {
    return 2;
  }

  int device_id = 0;
  if (!check(cudaGetDevice(&device_id), "cudaGetDevice")) {
    return 3;
  }
  cudaDeviceProp properties;
  if (!check(cudaGetDeviceProperties(&properties, device_id), "cudaGetDeviceProperties")) {
    return 3;
  }
  char bus_id[64];
  if (!check(cudaDeviceGetPCIBusId(bus_id, sizeof(bus_id), device_id), "cudaDeviceGetPCIBusId")) {
    return 3;
  }
  const std::string architecture = architecture_of(properties);

  // The reservation that forces one CTA per SM. Strictly more than half the
  // shared memory the SM has, so two of these cannot both be resident, and it
  // is computed from the part rather than written down: an SM with 100 KB and
  // an SM with 164 KB both need the reservation that is more than their own
  // half, and a constant that forced one CTA on one part would silently allow
  // two on the other.
  const std::size_t per_sm = properties.sharedMemPerMultiprocessor;
  const std::size_t opt_in = properties.sharedMemPerBlockOptin;
  const std::size_t reservation = per_sm / 2 + 1024;
  if (reservation > opt_in) {
    std::fprintf(stderr,
                 "gemm: this part has %zu bytes of shared memory per SM and caps one block at "
                 "%zu, so no reservation forces a single resident CTA\n",
                 per_sm, opt_in);
    return 3;
  }

  const int tiles_per_side = options.n / kTile;
  const int grid = tiles_per_side * tiles_per_side;
  const int blocks = options.blocks > 0 && options.blocks < grid ? options.blocks : grid;
  const int warps_per_block = (kTile * kTile) / 32;

  const std::size_t elements = static_cast<std::size_t>(options.n) * options.n;
  const std::size_t bytes = elements * sizeof(float);
  std::vector<float> host_a(elements);
  std::vector<float> host_b(elements);
  std::vector<float> host_c(elements, 0.0f);
  for (std::size_t i = 0; i < elements; ++i) {
    host_a[i] = static_cast<float>((i % 13) + 1) * 0.125f;
    host_b[i] = static_cast<float>((i % 7) + 1) * 0.25f;
  }

  float* a = nullptr;
  float* b = nullptr;
  float* c = nullptr;
  if (!check(cudaMalloc(&a, bytes), "cudaMalloc a") ||
      !check(cudaMalloc(&b, bytes), "cudaMalloc b") ||
      !check(cudaMalloc(&c, bytes), "cudaMalloc c")) {
    return 3;
  }
  if (!check(cudaMemcpy(a, &host_a[0], bytes, cudaMemcpyHostToDevice), "cudaMemcpy a") ||
      !check(cudaMemcpy(b, &host_b[0], bytes, cudaMemcpyHostToDevice), "cudaMemcpy b") ||
      !check(cudaMemset(c, 0, bytes), "cudaMemset c")) {
    return 3;
  }

  RegionOutput out;
  std::memset(&out, 0, sizeof(out));
  const std::size_t slots = static_cast<std::size_t>(blocks) * warps_per_block;
  if (!check(cudaMalloc(&out.cycles, slots * sizeof(unsigned long long)), "cudaMalloc cycles") ||
      !check(cudaMalloc(&out.ops, slots * sizeof(unsigned long long)), "cudaMalloc ops") ||
      !check(cudaMalloc(&out.passes, slots * sizeof(unsigned long long)), "cudaMalloc passes") ||
      !check(cudaMalloc(&out.live, properties.multiProcessorCount * sizeof(unsigned)),
             "cudaMalloc live") ||
      !check(cudaMalloc(&out.peak, properties.multiProcessorCount * sizeof(unsigned)),
             "cudaMalloc peak")) {
    return 3;
  }
  // `sink` and `input` are unused here: C is written from the region's
  // accumulator, so the region cannot be eliminated, and there is no value the
  // compiler could fold that a matrix element does not already supply.

  std::string clock_behaviour;
  const bool locked = nvarchsim::microbench::lock_clocks(bus_id, &clock_behaviour);

  if (!check(cudaFuncSetAttribute(gemm_tile32, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  static_cast<int>(reservation)),
             "cudaFuncSetAttribute")) {
    return 3;
  }

  std::vector<double> intervals;
  unsigned peak_ctas = 0;
  std::vector<unsigned long long> cycles(slots);
  std::vector<unsigned> peak(properties.multiProcessorCount);
  const int threads = kTile * kTile;
  for (int r = 0; r < options.repeats; ++r) {
    if (!check(cudaMemset(out.live, 0, properties.multiProcessorCount * sizeof(unsigned)),
               "cudaMemset live") ||
        !check(cudaMemset(out.peak, 0, properties.multiProcessorCount * sizeof(unsigned)),
               "cudaMemset peak")) {
      return 3;
    }
    gemm_tile32<<<blocks, threads, reservation>>>(out, a, b, c, options.n, tiles_per_side);
    if (!check(cudaGetLastError(), "kernel launch") ||
        !check(cudaDeviceSynchronize(), "cudaDeviceSynchronize")) {
      return 3;
    }
    if (!check(cudaMemcpy(&cycles[0], out.cycles, slots * sizeof(unsigned long long),
                          cudaMemcpyDeviceToHost),
               "cudaMemcpy cycles") ||
        !check(cudaMemcpy(&peak[0], out.peak, properties.multiProcessorCount * sizeof(unsigned),
                          cudaMemcpyDeviceToHost),
               "cudaMemcpy peak")) {
      return 3;
    }
    double total = 0.0;
    for (std::size_t i = 0; i < slots; ++i) {
      total += static_cast<double>(cycles[i]);
    }
    intervals.push_back(total / static_cast<double>(slots));
    for (int s = 0; s < properties.multiProcessorCount; ++s) {
      if (peak[s] > peak_ctas) {
        peak_ctas = peak[s];
      }
    }
  }

  if (locked) {
    nvarchsim::microbench::reset_clocks(bus_id);
  }

  if (!check(cudaMemcpy(&host_c[0], c, bytes, cudaMemcpyDeviceToHost), "cudaMemcpy c")) {
    return 3;
  }

  // The first output tile against a host reference. The whole matrix would be
  // an order-cubed host loop for a program whose subject is the region, and the
  // tile is enough to say the k-loop computed a product: an eliminated or
  // reordered loop does not land on the same value.
  double worst = 0.0;
  for (int row = 0; row < kTile; ++row) {
    for (int column = 0; column < kTile; ++column) {
      double reference = 0.0;
      for (int k = 0; k < options.n; ++k) {
        reference += static_cast<double>(host_a[static_cast<std::size_t>(row) * options.n + k]) *
                     static_cast<double>(host_b[static_cast<std::size_t>(k) * options.n + column]);
      }
      const double got = host_c[static_cast<std::size_t>(row) * options.n + column];
      const double error = std::fabs(got - reference) / (reference != 0.0 ? reference : 1.0);
      if (error > worst) {
        worst = error;
      }
    }
  }

  const double interval = median_of(intervals);
  std::printf("gemm: %s n %d tiles %d blocks %d of %d threads %d reservation %zu bytes\n",
              architecture.c_str(), options.n, tiles_per_side, blocks, grid, kTile * kTile,
              reservation);
  std::printf("gemm: clocks %s\n", clock_behaviour.c_str());
  std::printf("gemm: peak CTAs per SM %u (one is what the reservation forces)\n", peak_ctas);
  std::printf("gemm: interval %.1f cycles over %d operations and %d passes, median of %d\n",
              interval, tiles_per_side * kTile, tiles_per_side, options.repeats);
  std::printf("gemm: worst relative error against the host reference on tile 0, %.3e\n", worst);

  int status = 0;
  if (peak_ctas != 1) {
    std::fprintf(stderr,
                 "gemm: %u CTAs were resident on one SM at once. DR-0006's ground truth is an "
                 "interval measured with one, so this value is not one of them\n",
                 peak_ctas);
    status = 1;
  }
  if (worst > 1e-4) {
    std::fprintf(stderr, "gemm: the first output tile does not match the host reference\n");
    status = 1;
  }

  if (!options.sass.empty()) {
    std::ifstream listing_file(options.sass.c_str());
    if (!listing_file.is_open()) {
      std::fprintf(stderr, "gemm: cannot read the SASS listing at %s\n", options.sass.c_str());
      return 3;
    }
    std::ostringstream body;
    body << listing_file.rdbuf();
    validate::SassRegion region;
    const nvarchsim::support::Status extracted =
        validate::extract_sass_region(body.str(), architecture, "gemm_tile32", &region);
    if (!extracted.is_ok()) {
      std::fprintf(stderr, "gemm: %s: %s\n", extracted.identifier(), extracted.detail().c_str());
      return 1;
    }
    std::size_t declared = 0;
    for (std::size_t i = 0; i < sizeof(kRegionSizes) / sizeof(kRegionSizes[0]); ++i) {
      if (architecture == kRegionSizes[i].architecture) {
        declared = kRegionSizes[i].instructions;
      }
    }
    if (declared == 0) {
      std::printf(
          "gemm: region %zu instructions between the two clock reads on %s, not checked: no "
          "count is recorded for this architecture\n",
          region.instructions.size(), architecture.c_str());
    } else {
      const nvarchsim::support::Status unchanged =
          validate::check_region_instructions(region, declared);
      if (!unchanged.is_ok()) {
        std::fprintf(stderr, "gemm: %s: %s\n", unchanged.identifier(), unchanged.detail().c_str());
        status = 1;
      } else {
        std::printf("gemm: region %zu instructions between the two clock reads, as recorded\n",
                    region.instructions.size());
      }
    }

    if (!options.region_out.empty()) {
      std::ofstream declaration(options.region_out.c_str());
      if (!declaration.is_open()) {
        std::fprintf(stderr, "gemm: cannot write the region declaration to %s\n",
                     options.region_out.c_str());
        return 3;
      }
      declaration << "# The region nvas-sim replays, written by the run that produced the\n"
                     "# container. The two offsets are the clock reads' own: what the hardware\n"
                     "# timed is what the warp ran between them.\n";
      declaration << "region.function = gemm_tile32\n";
      declaration << "region.open_pc = " << std::strtoul(region.begin_address.c_str(), nullptr, 16)
                  << "\n";
      declaration << "region.close_pc = " << std::strtoul(region.end_address.c_str(), nullptr, 16)
                  << "\n";
      declaration << "trace.region_instructions = " << region.instructions.size() << "\n";
      declaration << "trace.operations = " << tiles_per_side * kTile << "\n";
      declaration << "trace.passes = " << tiles_per_side << "\n";
      // The interval this run measured, and whether it was measured under
      // instrumentation. A traced run is the one that writes the container and
      // it is also the one whose region interval is two orders of magnitude
      // longer than the same region's on an uninstrumented launch, so the two
      // are named apart here rather than in whatever reads them: an
      // instrumented interval quoted as a hardware figure would compare the
      // model against the tracer.
      declaration << "run.interval_cycles = " << interval << "\n";
      declaration << "run.instrumented = "
                  << (std::getenv("CUDA_INJECTION64_PATH") != nullptr ? 1 : 0) << "\n";
      declaration.flush();
      if (!declaration.good()) {
        std::fprintf(stderr, "gemm: the region declaration at %s was not fully written\n",
                     options.region_out.c_str());
        return 3;
      }
    }
  } else {
    std::printf("gemm: the region was not inspected; --sass names the stored listing\n");
  }

  cudaFree(out.cycles);
  cudaFree(out.ops);
  cudaFree(out.passes);
  cudaFree(out.live);
  cudaFree(out.peak);
  cudaFree(a);
  cudaFree(b);
  cudaFree(c);
  return status;
}
