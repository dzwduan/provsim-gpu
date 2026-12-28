// The ground-truth harness driver. spec-07 sections 2 and 3, DR-0006.
//
// What one invocation does, in order, and why it refuses rather than reports at
// each step:
//
//     load config/microbench.txt          the run settings, no defaults
//     load microbench/rows/*.manifest     the rows, no defaults
//     cross-check manifests <-> table     a declared row nothing launches and a
//                                         launchable kernel nothing declares are
//                                         both refusals; one direction alone
//                                         lets a row be silently skipped
//     query the device                    name, capability, driver, toolkit, SM
//                                         count, shared memory per SM
//     lock the clocks if permitted        and record what happened either way
//     per point:
//         extract the region from SASS    delimited by the two clock reads
//         check the instruction count     against what the manifest records
//         reserve shared memory           more than half the SM's, so a second
//                                         CTA cannot be placed
//         run N repetitions               each one a clock64() difference taken
//                                         inside the kernel, never a wall time
//         assert the observed residency   read out of %smid inside the kernel
//         discard repetitions the clock   rather than averaging them in
//           moved through
//     write the record                    every field of section 3, including
//                                         the region's SASS as it was read
//
// There is no accuracy threshold anywhere in this file and there is no pass
// condition that compares a measured value with an expected one. DR-0003's gate
// is structural: the run states what it measured, what was expected and where
// the expectation came from, and a person decides. What this program refuses is
// a number it cannot stand behind -- a region that is not the recorded one, a
// CTA that was not alone, a repetition taken while the part changed state.

#include <cuda_runtime.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "clock_lock.h"
#include "nvcc_command_line.h"  // generated: the command line that built this
#include "row.h"
#include "support/config_tree.h"
#include "support/diagnostic.h"
#include "support/parameter_provenance.h"
#include "validate/bench_manifest.h"
#include "validate/measurement_record.h"
#include "validate/sass_region.h"

namespace {

constexpr int kUnsupportedArchitectureExit = 77;

namespace support = nvarchsim::support;
namespace validate = nvarchsim::validate;
namespace diagnostic_id = nvarchsim::support::diagnostic_id;

using support::Status;

int report(const Status& status) {
  std::fprintf(stderr, "%s: %s\n", status.identifier(), status.detail().c_str());
  return 1;
}

Status device_failure(const char* what, cudaError_t error) {
  std::ostringstream detail;
  detail << what << ": " << cudaGetErrorString(error);
  return Status::error(diagnostic_id::kDeviceApiFailed, detail.str());
}

Status read_file(const std::string& path, std::string* out) {
  std::ifstream file(path.c_str(), std::ios::binary);
  if (!file.is_open()) {
    return Status::error(diagnostic_id::kFileUnreadable, "cannot read " + path);
  }
  std::ostringstream body;
  body << file.rdbuf();
  *out = body.str();
  return Status::ok();
}

// The clock reading and the clock lock are microbench/clock_lock.h's, shared
// with tracer/corpus/gemm.cu, which measures a region of its own and owes the
// same statement about the clock it counted.
using nvarchsim::microbench::lock_clocks;
using nvarchsim::microbench::query_clock;
using nvarchsim::microbench::reset_clocks;
using nvarchsim::microbench::run_command;
using nvarchsim::microbench::trim;

double median_of(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  const std::size_t middle = values.size() / 2;
  if ((values.size() % 2) == 1) {
    return values[middle];
  }
  return 0.5 * (values[middle - 1] + values[middle]);
}

std::string now_iso8601() {
  const std::time_t stamp = std::time(nullptr);
  char text[32];
  std::strftime(text, sizeof(text), "%Y-%m-%dT%H:%M:%S", std::localtime(&stamp));
  return std::string(text);
}

std::string host_name() {
  char buffer[256];
  if (gethostname(buffer, sizeof(buffer)) != 0) {
    return std::string("unknown");
  }
  buffer[sizeof(buffer) - 1] = '\0';
  return std::string(buffer);
}

// Three decimals for a value and four for a spread, which is the precision the
// record prints its dispersion field at. A bound that read "spread 0.000" for a
// spread of 0.0006 would state something the run did not observe.
std::string number(double value, int precision = 3) {
  std::ostringstream text;
  text.setf(std::ios_base::fixed, std::ios_base::floatfield);
  text.precision(precision);
  text << value;
  return text.str();
}

std::string region_listing(const validate::SassRegion& region) {
  std::ostringstream text;
  for (std::size_t i = 0; i < region.instructions.size(); ++i) {
    text << "/*" << region.instructions[i].address << "*/  " << region.instructions[i].text << " ;\n";
  }
  return text.str();
}

// The compiled table, indexed by the manifest's names. The two directions are
// checked here and nowhere else.
Status match_table_to_manifests(const std::vector<validate::BenchManifest>& manifests) {
  unsigned row_count = 0;
  const BenchRowCode* table = microbench_row_table(&row_count);

  std::ostringstream detail;
  bool wrong = false;

  for (std::size_t m = 0; m < manifests.size(); ++m) {
    const BenchRowCode* row = nullptr;
    for (unsigned r = 0; r < row_count; ++r) {
      if (manifests[m].entry == table[r].entry) {
        row = &table[r];
      }
    }
    if (row == nullptr) {
      detail << manifests[m].path << " names row.entry \"" << manifests[m].entry
             << "\", which this binary does not hold\n";
      wrong = true;
      continue;
    }
    for (std::size_t p = 0; p < manifests[m].points.size(); ++p) {
      bool found = false;
      for (unsigned k = 0; k < row->point_count; ++k) {
        if (manifests[m].points[p].symbol == row->points[k].symbol) {
          found = true;
        }
      }
      if (!found) {
        detail << manifests[m].path << " declares the point \"" << manifests[m].points[p].symbol
               << "\", which the compiled entry \"" << manifests[m].entry << "\" does not launch\n";
        wrong = true;
      }
    }
  }

  for (unsigned r = 0; r < row_count; ++r) {
    const validate::BenchManifest* manifest = nullptr;
    for (std::size_t m = 0; m < manifests.size(); ++m) {
      if (manifests[m].entry == table[r].entry) {
        manifest = &manifests[m];
      }
    }
    if (manifest == nullptr) {
      detail << "the compiled entry \"" << table[r].entry
             << "\" has no manifest, so it would be built and never run\n";
      wrong = true;
      continue;
    }
    for (unsigned k = 0; k < table[r].point_count; ++k) {
      if (manifest->point(table[r].points[k].symbol) == nullptr) {
        detail << "the compiled kernel \"" << table[r].points[k].symbol
               << "\" is not a point of " << manifest->path << "\n";
        wrong = true;
      }
    }
  }

  if (wrong) {
    return Status::error(diagnostic_id::kConfigKeyMissing, detail.str());
  }
  return Status::ok();
}

const BenchPointCode* find_point_code(const std::string& entry, const std::string& symbol) {
  unsigned row_count = 0;
  const BenchRowCode* table = microbench_row_table(&row_count);
  for (unsigned r = 0; r < row_count; ++r) {
    if (entry != table[r].entry) {
      continue;
    }
    for (unsigned k = 0; k < table[r].point_count; ++k) {
      if (symbol == table[r].points[k].symbol) {
        return &table[r].points[k];
      }
    }
  }
  return nullptr;
}

struct RunSettings {
  unsigned repetitions;
  double clock_tolerance_percent;
  unsigned reservation_margin_bytes;
};

Status load_settings(const std::string& path, RunSettings* out) {
  support::ConfigTree tree;
  std::vector<std::string> paths;
  paths.push_back(path);
  Status loaded = support::load_config(paths, &tree);
  if (!loaded.is_ok()) {
    return loaded;
  }
  std::uint64_t repetitions = 0;
  loaded = tree.get_u64("microbench.repetitions", &repetitions);
  if (!loaded.is_ok()) {
    return loaded;
  }
  std::uint64_t margin = 0;
  loaded = tree.get_u64("microbench.reservation_margin_bytes", &margin);
  if (!loaded.is_ok()) {
    return loaded;
  }
  double tolerance = 0.0;
  loaded = tree.get_f64("microbench.clock_tolerance_percent", &tolerance);
  if (!loaded.is_ok()) {
    return loaded;
  }
  if (repetitions == 0) {
    return Status::error(diagnostic_id::kParameterDomain,
                         "microbench.repetitions is 0, so no point can report a value");
  }
  out->repetitions = static_cast<unsigned>(repetitions);
  out->clock_tolerance_percent = tolerance;
  out->reservation_margin_bytes = static_cast<unsigned>(margin);
  return Status::ok();
}

struct Device {
  int index;
  cudaDeviceProp properties;
  std::string bus_id;
  std::string architecture;  // "sm_89", as a SASS listing spells it
  std::string driver_version;
  int runtime_version;
};

Status query_device(Device* out) {
  cudaError_t error = cudaGetDevice(&out->index);
  if (error != cudaSuccess) {
    return device_failure("cudaGetDevice", error);
  }
  error = cudaGetDeviceProperties(&out->properties, out->index);
  if (error != cudaSuccess) {
    return device_failure("cudaGetDeviceProperties", error);
  }
  char bus[32];
  error = cudaDeviceGetPCIBusId(bus, sizeof(bus), out->index);
  if (error != cudaSuccess) {
    return device_failure("cudaDeviceGetPCIBusId", error);
  }
  out->bus_id = bus;
  int driver_status = 0;
  out->driver_version = trim(run_command(
      "nvidia-smi --query-gpu=driver_version --format=csv,noheader,nounits --id=" + out->bus_id,
      &driver_status));
  if (driver_status != 0 || out->driver_version.empty()) {
    return Status::error(diagnostic_id::kDeviceApiFailed,
                         "nvidia-smi did not report the NVIDIA driver version for " + out->bus_id);
  }
  error = cudaRuntimeGetVersion(&out->runtime_version);
  if (error != cudaSuccess) {
    return device_failure("cudaRuntimeGetVersion", error);
  }
  std::ostringstream architecture;
  architecture << "sm_" << out->properties.major << out->properties.minor;
  out->architecture = architecture.str();
  return Status::ok();
}

std::string version_text(int packed) {
  std::ostringstream text;
  text << (packed / 1000) << "." << ((packed % 1000) / 10);
  return text.str();
}

// The reservation that forces one resident CTA. It is a launch parameter and
// not a source change, which is what spec-07 section 2 asks for: the kernel does
// not know it happened, and the only evidence it worked is what the kernel
// observes about its own SM.
Status exclusive_reservation(const Device& device, unsigned margin, unsigned* out) {
  const unsigned per_sm = static_cast<unsigned>(device.properties.sharedMemPerMultiprocessor);
  const unsigned per_block = static_cast<unsigned>(device.properties.sharedMemPerBlockOptin);
  const unsigned wanted = per_sm / 2u + margin;
  if (wanted > per_block) {
    std::ostringstream detail;
    detail << "this part reports " << per_sm << " B of shared memory per SM and admits at most "
           << per_block << " B per block, so no reservation exceeds half the SM";
    return Status::error(diagnostic_id::kParameterDomain, detail.str());
  }
  *out = wanted;
  return Status::ok();
}

// The launch geometry of one point. The block count is the caller's: a
// measurement fills the part, because the value is the median over every warp
// that ran the region, while a trace wants exactly the CTAs the hardware had
// resident on one SM and nothing else in the container.
Status point_launch(const Device& device, const RunSettings& settings,
                    const validate::BenchManifest& manifest,
                    const validate::BenchPointManifest& point, int blocks, BenchLaunch* out) {
  out->blocks = blocks;
  out->threads = static_cast<int>(point.threads);
  out->dynamic_shared_bytes = 0;
  if (manifest.reservation == validate::SharedMemoryReservation::kExclusive) {
    return exclusive_reservation(device, settings.reservation_margin_bytes,
                                 &out->dynamic_shared_bytes);
  }
  return Status::ok();
}

// What one launch of a region kernel writes into. The sizes follow the launch,
// so a one-CTA trace allocates for one CTA and a full-part measurement for the
// whole part; `sms` is the part's, because the residency counters are indexed
// by %smid whatever the launch is.
struct RegionBuffers {
  RegionOutput region;
  unsigned* input;
  std::size_t slots;
  std::size_t lanes;
  std::size_t sms;
};

Status allocate_region(const Device& device, const BenchLaunch& launch, unsigned threads,
                       RegionBuffers* out) {
  out->input = nullptr;
  out->slots = static_cast<std::size_t>(launch.blocks) * (threads / 32u);
  out->lanes = static_cast<std::size_t>(launch.blocks) * threads;
  out->sms = static_cast<std::size_t>(device.properties.multiProcessorCount);
  RegionOutput& region = out->region;

  cudaError_t error = cudaMalloc(&region.cycles, out->slots * sizeof(unsigned long long));
  if (error != cudaSuccess) {
    return device_failure("cudaMalloc(cycles)", error);
  }
  error = cudaMalloc(&region.ops, out->slots * sizeof(unsigned long long));
  if (error != cudaSuccess) {
    return device_failure("cudaMalloc(ops)", error);
  }
  error = cudaMalloc(&region.passes, out->slots * sizeof(unsigned long long));
  if (error != cudaSuccess) {
    return device_failure("cudaMalloc(passes)", error);
  }
  error = cudaMalloc(&region.live, out->sms * sizeof(unsigned));
  if (error != cudaSuccess) {
    return device_failure("cudaMalloc(live)", error);
  }
  error = cudaMalloc(&region.peak, out->sms * sizeof(unsigned));
  if (error != cudaSuccess) {
    return device_failure("cudaMalloc(peak)", error);
  }
  error = cudaMalloc(&region.sink, out->lanes * sizeof(float));
  if (error != cudaSuccess) {
    return device_failure("cudaMalloc(sink)", error);
  }
  error = cudaMalloc(&out->input, kRegionInputWords * sizeof(unsigned));
  if (error != cudaSuccess) {
    return device_failure("cudaMalloc(input)", error);
  }
  error = cudaMemset(out->input, 0, kRegionInputWords * sizeof(unsigned));
  if (error != cudaSuccess) {
    return device_failure("cudaMemset(input)", error);
  }

  // Values the compiler cannot fold, written from the host. Word 0 is the bit
  // pattern of 1.0f and word 1 of 0.0f, so an FFMA chain neither overflows nor
  // denormalises; words 2 to 7 are half2 ones, which is what an m16n8k16
  // fragment reads.
  unsigned seed[16];
  seed[0] = 0x3f800000u;
  seed[1] = 0x00000000u;
  for (unsigned i = 2; i < 16; ++i) {
    seed[i] = 0x3c003c00u;
  }
  error = cudaMemcpy(out->input, seed, sizeof(seed), cudaMemcpyHostToDevice);
  if (error != cudaSuccess) {
    return device_failure("cudaMemcpy(input)", error);
  }
  region.input = out->input;
  return Status::ok();
}

void free_region(RegionBuffers* buffers) {
  cudaFree(buffers->region.cycles);
  cudaFree(buffers->region.ops);
  cudaFree(buffers->region.passes);
  cudaFree(buffers->region.live);
  cudaFree(buffers->region.peak);
  cudaFree(buffers->region.sink);
  cudaFree(buffers->input);
}

struct PointRun {
  double value;  // the median over repetitions of cycles per operation
  double cycles;  // the median over repetitions of the clock64() difference
  double dispersion;
  unsigned kept;
  unsigned discarded;
  unsigned peak_ctas;
  unsigned long long passes;
  unsigned long long operations;
};

Status run_point(const Device& device, const RunSettings& settings,
                 const validate::BenchManifest& manifest, const validate::BenchPointManifest& point,
                 const BenchPointCode& code, PointRun* out) {
  BenchLaunch launch;
  Status prepared = point_launch(device, settings, manifest, point,
                                 device.properties.multiProcessorCount *
                                     static_cast<int>(manifest.blocks_per_sm),
                                 &launch);
  if (!prepared.is_ok()) {
    return prepared;
  }

  RegionBuffers buffers;
  prepared = allocate_region(device, launch, point.threads, &buffers);
  if (!prepared.is_ok()) {
    return prepared;
  }
  const RegionOutput& region = buffers.region;
  const std::size_t slots = buffers.slots;
  const std::size_t sms = buffers.sms;
  cudaError_t error = cudaSuccess;

  std::vector<unsigned long long> cycles(slots, 0);
  std::vector<unsigned long long> operations(slots, 0);
  std::vector<unsigned long long> passes(slots, 0);
  std::vector<unsigned> peak(sms, 0);

  std::vector<double> values;
  // The same interval, undivided. A replay of this region reports a cycle
  // count and has nothing to divide it by, so the correlation needs the
  // numerator on its own; it is taken here rather than recovered later from a
  // ratio and a divisor.
  std::vector<double> intervals;
  std::vector<double> clocks;
  unsigned observed_peak = 0;

  // One untimed launch first. A part that has been idle raises its clock over
  // the first launch, and a repetition taken across that transition is the one
  // the tolerance below would discard; running it before the repetitions start
  // costs one launch and removes the transition from the sample.
  for (unsigned repetition = 0; repetition <= settings.repetitions; ++repetition) {
    error = cudaMemset(region.live, 0, sms * sizeof(unsigned));
    if (error != cudaSuccess) {
      return device_failure("cudaMemset(live)", error);
    }
    error = cudaMemset(region.peak, 0, sms * sizeof(unsigned));
    if (error != cudaSuccess) {
      return device_failure("cudaMemset(peak)", error);
    }
    error = code.launch(launch, region);
    if (error != cudaSuccess) {
      std::ostringstream what;
      what << "launching " << point.symbol << " with " << launch.blocks << " blocks of "
           << launch.threads << " threads and " << launch.dynamic_shared_bytes
           << " B of dynamic shared memory";
      return device_failure(what.str().c_str(), error);
    }
    error = cudaDeviceSynchronize();
    if (error != cudaSuccess) {
      return device_failure("cudaDeviceSynchronize", error);
    }
    if (repetition == 0) {
      continue;
    }

    double achieved = 0.0;
    if (!query_clock(device.bus_id, "clocks.current.sm", &achieved)) {
      return Status::error(diagnostic_id::kClockUnstable,
                           "the achieved SM clock could not be read from nvidia-smi, so a "
                           "repetition cannot be judged against the recorded tolerance");
    }
    clocks.push_back(achieved);

    error = cudaMemcpy(&cycles[0], region.cycles, slots * sizeof(unsigned long long),
                       cudaMemcpyDeviceToHost);
    if (error != cudaSuccess) {
      return device_failure("cudaMemcpy(cycles)", error);
    }
    error = cudaMemcpy(&operations[0], region.ops, slots * sizeof(unsigned long long),
                       cudaMemcpyDeviceToHost);
    if (error != cudaSuccess) {
      return device_failure("cudaMemcpy(ops)", error);
    }
    error = cudaMemcpy(&passes[0], region.passes, slots * sizeof(unsigned long long),
                       cudaMemcpyDeviceToHost);
    if (error != cudaSuccess) {
      return device_failure("cudaMemcpy(passes)", error);
    }
    error = cudaMemcpy(&peak[0], region.peak, sms * sizeof(unsigned), cudaMemcpyDeviceToHost);
    if (error != cudaSuccess) {
      return device_failure("cudaMemcpy(peak)", error);
    }

    for (std::size_t i = 0; i < sms; ++i) {
      observed_peak = std::max(observed_peak, peak[i]);
    }

    std::vector<double> per_warp;
    std::vector<double> per_warp_cycles;
    per_warp.reserve(slots);
    per_warp_cycles.reserve(slots);
    for (std::size_t i = 0; i < slots; ++i) {
      if (operations[i] == 0) {
        std::ostringstream detail;
        detail << point.symbol << " reported zero operations for warp slot " << i
               << "; the region did not run or a runtime precondition was not met";
        return Status::error(diagnostic_id::kRegionNotDelimited, detail.str());
      }
      per_warp.push_back(static_cast<double>(cycles[i]) / static_cast<double>(operations[i]));
      per_warp_cycles.push_back(static_cast<double>(cycles[i]));
    }
    values.push_back(median_of(per_warp));
    intervals.push_back(median_of(per_warp_cycles));
    out->passes = passes[0];
    out->operations = operations[0];
  }

  free_region(&buffers);

  // The clock a repetition ran at is judged against the run's own median rather
  // than against a nominal figure, because what invalidates a repetition is the
  // part having been in a different state for it than for the others. The value
  // itself is in SM clocks and does not scale with frequency; a clock that moved
  // is evidence that something else about the part moved with it.
  const double reference = median_of(clocks);
  std::vector<double> kept;
  std::vector<double> kept_intervals;
  unsigned discarded = 0;
  for (std::size_t i = 0; i < values.size(); ++i) {
    const double drift = reference > 0.0 ? 100.0 * (clocks[i] - reference) / reference : 0.0;
    if (drift < -settings.clock_tolerance_percent || drift > settings.clock_tolerance_percent) {
      ++discarded;
      continue;
    }
    kept.push_back(values[i]);
    kept_intervals.push_back(intervals[i]);
  }
  if (kept.empty()) {
    std::ostringstream detail;
    detail << point.symbol << ": all " << values.size()
           << " repetitions were taken at an SM clock more than " << settings.clock_tolerance_percent
           << "% from the run's median of " << reference << " MHz";
    return Status::error(diagnostic_id::kClockUnstable, detail.str());
  }

  out->value = median_of(kept);
  out->cycles = median_of(kept_intervals);
  out->dispersion = *std::max_element(kept.begin(), kept.end()) -
                    *std::min_element(kept.begin(), kept.end());
  out->kept = static_cast<unsigned>(kept.size());
  out->discarded = discarded;
  out->peak_ctas = observed_peak;
  return Status::ok();
}

// One launch, once. A container holds every launch the traced process made, so
// the measurement path's untimed warm-up plus its repetitions would put N+1
// copies of the region into one container and a replay would charge for all of
// them. Nothing here queries a clock or judges a value: the subject of a trace
// is the instruction stream.
//
//     measurement   warm-up, then N timed repetitions, whole part
//     trace         one launch, the CTAs one SM had resident
//
// The cycle count printed below is this launch's own, and under an instrumented
// launch it is the instrumented cost: NVBit's injected calls run between the
// same two clock64() reads as the region, and on the FFMA latency row that
// raises the interval by two orders of magnitude. It is printed because a
// region that did not run has to be visible, not as a ground truth. The
// operation and pass counts beside it are unaffected -- instrumentation does not
// change how many times the region went round -- and they are what a replay's
// cycle count is divided by to reach the unit the row's record is in.
Status trace_point(const Device& device, const RunSettings& settings,
                   const validate::BenchManifest& manifest,
                   const validate::BenchPointManifest& point, const BenchPointCode& code,
                   int blocks, std::ostream& report) {
  BenchLaunch launch;
  Status prepared = point_launch(device, settings, manifest, point, blocks, &launch);
  if (!prepared.is_ok()) {
    return prepared;
  }

  RegionBuffers buffers;
  prepared = allocate_region(device, launch, point.threads, &buffers);
  if (!prepared.is_ok()) {
    return prepared;
  }

  cudaError_t error = cudaMemset(buffers.region.live, 0, buffers.sms * sizeof(unsigned));
  if (error != cudaSuccess) {
    return device_failure("cudaMemset(live)", error);
  }
  error = cudaMemset(buffers.region.peak, 0, buffers.sms * sizeof(unsigned));
  if (error != cudaSuccess) {
    return device_failure("cudaMemset(peak)", error);
  }
  error = code.launch(launch, buffers.region);
  if (error != cudaSuccess) {
    std::ostringstream what;
    what << "launching " << point.symbol << " with " << launch.blocks << " blocks of "
         << launch.threads << " threads and " << launch.dynamic_shared_bytes
         << " B of dynamic shared memory";
    return device_failure(what.str().c_str(), error);
  }
  error = cudaDeviceSynchronize();
  if (error != cudaSuccess) {
    return device_failure("cudaDeviceSynchronize", error);
  }

  std::vector<unsigned long long> cycles(buffers.slots, 0);
  std::vector<unsigned long long> operations(buffers.slots, 0);
  std::vector<unsigned long long> passes(buffers.slots, 0);
  std::vector<unsigned> peak(buffers.sms, 0);
  error = cudaMemcpy(&cycles[0], buffers.region.cycles,
                     buffers.slots * sizeof(unsigned long long), cudaMemcpyDeviceToHost);
  if (error != cudaSuccess) {
    return device_failure("cudaMemcpy(cycles)", error);
  }
  error = cudaMemcpy(&operations[0], buffers.region.ops,
                     buffers.slots * sizeof(unsigned long long), cudaMemcpyDeviceToHost);
  if (error != cudaSuccess) {
    return device_failure("cudaMemcpy(ops)", error);
  }
  error = cudaMemcpy(&passes[0], buffers.region.passes,
                     buffers.slots * sizeof(unsigned long long), cudaMemcpyDeviceToHost);
  if (error != cudaSuccess) {
    return device_failure("cudaMemcpy(passes)", error);
  }
  error = cudaMemcpy(&peak[0], buffers.region.peak, buffers.sms * sizeof(unsigned),
                     cudaMemcpyDeviceToHost);
  if (error != cudaSuccess) {
    return device_failure("cudaMemcpy(peak)", error);
  }
  free_region(&buffers);

  std::vector<double> per_warp_cycles;
  for (std::size_t i = 0; i < cycles.size(); ++i) {
    if (operations[i] == 0) {
      std::ostringstream detail;
      detail << point.symbol << " left warp slot " << i
             << " unwritten, so the region did not run in every warp this launch had";
      return Status::error(diagnostic_id::kRegionNotDelimited, detail.str());
    }
    per_warp_cycles.push_back(static_cast<double>(cycles[i]));
  }
  unsigned observed_peak = 0;
  for (std::size_t i = 0; i < peak.size(); ++i) {
    observed_peak = std::max(observed_peak, peak[i]);
  }

  report << "trace.row = " << manifest.entry << "\n";
  report << "trace.symbol = " << point.symbol << "\n";
  report << "trace.blocks = " << launch.blocks << "\n";
  report << "trace.threads = " << launch.threads << "\n";
  report << "trace.dynamic_shared_bytes = " << launch.dynamic_shared_bytes << "\n";
  report << "trace.region_cycles = " << number(median_of(per_warp_cycles), 1) << "\n";
  report << "trace.operations = " << operations[0] << "\n";
  report << "trace.passes = " << passes[0] << "\n";
  report << "trace.peak_ctas = " << observed_peak << "\n";
  return Status::ok();
}

struct Options {
  std::string manifests;
  std::string sass;
  std::string config;
  std::string record;
  std::string alias;
  std::string trace;         // "<row>:<symbol>", the one point to launch once
  std::string trace_report;  // where the trace mode's facts go
  bool report_regions;
};

void usage() {
  std::fprintf(stderr,
               "usage: microbench-run --manifests <dir> --sass <listing> --config <file>\n"
               "                      [--record <file>] [--host <alias>] [--report-regions]\n"
               "                      [--trace <row>:<symbol>] [--trace-report <file>]\n"
               "\n"
               "  --manifests       the directory holding <row>.manifest\n"
               "  --sass            a cuobjdump -sass listing of this binary\n"
               "  --config          config/microbench.txt\n"
               "  --record          where to write the measurement record\n"
               "  --host            the alias the working agreement names this host by\n"
               "  --report-regions  print the observed region instruction counts in manifest\n"
               "                    syntax and exit. This is how the counts a manifest records\n"
               "                    are obtained; it measures nothing and checks nothing\n"
               "  --trace           launch one point exactly once and exit, with the CTA count\n"
               "                    the hardware measurement had resident on one SM. This is\n"
               "                    the mode a tracer attaches to: one launch per container.\n"
               "                    <row> is the manifest's row.entry\n"
               "  --trace-report    where the trace mode's facts go, as key = value; standard\n"
               "                    output when absent, which an instrumented launch shares\n"
               "                    with the tracer's banner\n");
}

bool parse_options(int argc, char** argv, Options* out) {
  out->report_regions = false;
  for (int i = 1; i < argc; ++i) {
    const std::string flag = argv[i];
    const bool has_value = (i + 1) < argc;
    if (flag == "--report-regions") {
      out->report_regions = true;
    } else if (flag == "--manifests" && has_value) {
      out->manifests = argv[++i];
    } else if (flag == "--sass" && has_value) {
      out->sass = argv[++i];
    } else if (flag == "--config" && has_value) {
      out->config = argv[++i];
    } else if (flag == "--record" && has_value) {
      out->record = argv[++i];
    } else if (flag == "--host" && has_value) {
      out->alias = argv[++i];
    } else if (flag == "--trace" && has_value) {
      out->trace = argv[++i];
    } else if (flag == "--trace-report" && has_value) {
      out->trace_report = argv[++i];
    } else {
      std::fprintf(stderr, "error: unrecognised or incomplete option '%s'\n", flag.c_str());
      return false;
    }
  }
  if (out->manifests.empty() || out->sass.empty() || out->config.empty()) {
    std::fprintf(stderr, "error: --manifests, --sass and --config are all required\n");
    return false;
  }
  if (out->record.empty() && !out->report_regions && out->trace.empty()) {
    std::fprintf(stderr, "error: --record is required unless --report-regions or --trace is given\n");
    return false;
  }
  if (!out->trace.empty() && out->trace.find(':') == std::string::npos) {
    std::fprintf(stderr, "error: --trace takes <row>:<symbol>, and '%s' has no colon\n",
                 out->trace.c_str());
    return false;
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  Options options;
  if (!parse_options(argc, argv, &options)) {
    usage();
    return 2;
  }

  RunSettings settings;
  Status step = load_settings(options.config, &settings);
  if (!step.is_ok()) {
    return report(step);
  }

  std::vector<validate::BenchManifest> manifests;
  step = validate::load_bench_manifests(options.manifests, &manifests);
  if (!step.is_ok()) {
    return report(step);
  }
  step = match_table_to_manifests(manifests);
  if (!step.is_ok()) {
    return report(step);
  }

  std::string listing;
  step = read_file(options.sass, &listing);
  if (!step.is_ok()) {
    return report(step);
  }

  if (options.report_regions) {
    for (std::size_t m = 0; m < manifests.size(); ++m) {
      std::printf("# %s\n", manifests[m].path.c_str());
      for (std::size_t p = 0; p < manifests[m].points.size(); ++p) {
        const validate::BenchPointManifest& point = manifests[m].points[p];
        for (std::size_t a = 0; a < point.architectures.size(); ++a) {
          validate::SassRegion region;
          const Status extracted =
              validate::extract_sass_region(listing, point.architectures[a], point.symbol, &region);
          if (!extracted.is_ok()) {
            return report(extracted);
          }
          std::printf("launch.point.%s.%s.instructions = %zu\n", point.symbol.c_str(),
                      point.architectures[a].c_str(), region.instructions.size());
        }
      }
    }
    return 0;
  }

  Device device;
  step = query_device(&device);
  if (!step.is_ok()) {
    return report(step);
  }

  if (options.trace.empty()) {
    for (std::size_t m = 0; m < manifests.size(); ++m) {
      for (std::size_t p = 0; p < manifests[m].points.size(); ++p) {
        const validate::BenchPointManifest& point = manifests[m].points[p];
        if (std::find(point.architectures.begin(), point.architectures.end(),
                      device.architecture) == point.architectures.end()) {
          std::fprintf(
              stderr,
              "microbench-run: skip: %s has no declared region and expected value for %s\n",
              point.symbol.c_str(), device.architecture.c_str());
          return kUnsupportedArchitectureExit;
        }
      }
    }
  }

  if (!options.trace.empty()) {
    const std::string row = options.trace.substr(0, options.trace.find(':'));
    const std::string symbol = options.trace.substr(options.trace.find(':') + 1);
    const validate::BenchManifest* manifest = nullptr;
    const validate::BenchPointManifest* point = nullptr;
    for (std::size_t m = 0; m < manifests.size() && point == nullptr; ++m) {
      // The entry group and not the row's prose name: it is the identifier the
      // point code is registered under, and it is one word.
      if (manifests[m].entry != row) {
        continue;
      }
      manifest = &manifests[m];
      for (std::size_t p = 0; p < manifests[m].points.size(); ++p) {
        if (manifests[m].points[p].symbol == symbol) {
          point = &manifests[m].points[p];
          break;
        }
      }
    }
    if (point == nullptr) {
      std::fprintf(stderr, "error: no point '%s' in row '%s' among the manifests in %s\n",
                   symbol.c_str(), row.c_str(), options.manifests.c_str());
      return 2;
    }

    // The same region check the measurement path runs. A container is only
    // worth replaying if the binary that produced it holds the region the
    // manifest describes, and that is decided from the listing either way.
    validate::SassRegion region;
    step = validate::extract_sass_region(listing, device.architecture, point->symbol, &region);
    if (!step.is_ok()) {
      return report(step);
    }
    std::size_t declared = 0;
    step = point->region_instruction_count(device.architecture, &declared);
    if (!step.is_ok()) {
      return report(step);
    }
    step = validate::check_region_instructions(region, declared);
    if (!step.is_ok()) {
      return report(step);
    }

    // One CTA for a row that reserved the SM to itself, and the row's own count
    // for a row whose mechanism does not exist without a second CTA. Either way
    // it is the residency the hardware number was taken under, so the container
    // holds the same CTAs the clock64() difference charged for.
    const int blocks = manifest->residency == validate::ResidencyExpectation::kOneCta
                           ? 1
                           : static_cast<int>(manifest->blocks_per_sm);
    std::ostringstream trace_report;
    step = trace_point(device, settings, *manifest, *point,
                       *find_point_code(manifest->entry, point->symbol), blocks, trace_report);
    if (!step.is_ok()) {
      return report(step);
    }
    trace_report << "trace.region_instructions = " << region.instructions.size() << "\n";

    // The region declaration nvas-sim replays against. It is stated here
    // because this is the only place that knows it: the two clock reads are
    // `CS2R Rn, SR_CLOCKLO` in a listing and an operand-less CS2R in a
    // container, indistinguishable there from the `CS2R Rn, SRZ` a compiler
    // emits to zero a register pair. The listing says which is which, so the
    // region travels with the container as the two reads' own byte offsets.
    //
    // The reads and not the instructions between them. Those two say the same
    // thing only for a region that does not call: instruction_supply's region
    // is a loop of calls, and the toolchain puts the called blocks after the
    // function's straight-line code, so their offsets are past the second read
    // even though the warp runs them between the two. A consumer that kept the
    // rows whose offset lies between the first and the last instruction of the
    // listed region would drop the whole called body -- for
    // instruction_supply_32_blocks, 543744 of the 545950 rows the hardware
    // timed -- and compare a hardware interval over a quarter of a megabyte of
    // code against a model interval over the loop that called it. Stating the
    // reads lets the consumer follow execution from one to the other, which is
    // the interval clock64() actually returned.
    trace_report << "region.function = " << point->symbol << "\n";
    trace_report << "region.open_pc = " << std::strtoul(region.begin_address.c_str(), nullptr, 16)
                 << "\n";
    trace_report << "region.close_pc = " << std::strtoul(region.end_address.c_str(), nullptr, 16)
                 << "\n";

    // Not standard output. An instrumented launch shares it with the tracer's
    // banner and with NVBit's own, and the result would be a file that reads as
    // a configuration until something in the banner happens to look like a key.
    if (options.trace_report.empty()) {
      std::printf("%s", trace_report.str().c_str());
    } else {
      std::ofstream out(options.trace_report.c_str());
      if (!out.is_open()) {
        return report(Status::error(diagnostic_id::kFileUnwritable,
                                    "cannot write the trace report to " + options.trace_report));
      }
      out << trace_report.str();
      out.flush();
      if (!out.good()) {
        return report(Status::error(diagnostic_id::kFileUnwritable,
                                    "the trace report at " + options.trace_report +
                                        " was not fully written"));
      }
    }
    return 0;
  }

  // Locking is attempted and its outcome is recorded either way, because the
  // record has to say what the clocks did and not what the harness asked them
  // to do. A driver that refuses the lock is a fact about the host, not a
  // failure of the measurement: the value is in SM clocks.
  std::string clock_behaviour;
  const bool locked = lock_clocks(device.bus_id, &clock_behaviour);

  std::vector<validate::MeasurementPoint> results;
  Status failure = Status::ok();
  for (std::size_t m = 0; m < manifests.size() && failure.is_ok(); ++m) {
    const validate::BenchManifest& manifest = manifests[m];
    for (std::size_t p = 0; p < manifest.points.size(); ++p) {
      const validate::BenchPointManifest& point = manifest.points[p];

      validate::SassRegion region;
      failure = validate::extract_sass_region(listing, device.architecture, point.symbol, &region);
      if (!failure.is_ok()) {
        break;
      }
      std::size_t declared = 0;
      failure = point.region_instruction_count(device.architecture, &declared);
      if (!failure.is_ok()) {
        break;
      }
      failure = validate::check_region_instructions(region, declared);
      if (!failure.is_ok()) {
        break;
      }

      const BenchPointCode* code = find_point_code(manifest.entry, point.symbol);
      PointRun run;
      failure = run_point(device, settings, manifest, point, *code, &run);
      if (!failure.is_ok()) {
        break;
      }
      failure = validate::check_residency(manifest, point.symbol, run.peak_ctas);
      if (!failure.is_ok()) {
        break;
      }

      validate::MeasurementPoint result;
      result.row = manifest.name;
      result.symbol = point.symbol;
      result.label = point.label;
      result.mechanism = manifest.mechanism;
      result.spec = manifest.spec;
      result.repetitions = run.kept;
      result.discarded = run.discarded;
      result.dispersion = run.dispersion;
      result.observed_peak_ctas = run.peak_ctas;
      result.residency_claim = manifest.residency == validate::ResidencyExpectation::kOneCta
                                   ? std::string("one-cta")
                                   : std::string("co-resident: ") + manifest.residency_exception;
      result.region_instructions = region.instructions.size();
      result.region_sass = region_listing(region);
      result.region_cycles = run.cycles;
      result.operations = run.operations;
      result.passes = run.passes;

      // The historical two-host campaign names sm_80 as the Ampere comparison
      // lane and sm_89 as the Ada lane. Any other native target is the target
      // being measured, not another Ampere sample.
      support::ProvenanceTag measured_tag = support::ProvenanceTag::kTargetMeasured;
      if (device.properties.major == 8 && device.properties.minor == 0) {
        measured_tag = support::ProvenanceTag::kAmpereMeasured;
      } else if (device.properties.major == 8 && device.properties.minor == 9) {
        measured_tag = support::ProvenanceTag::kAdaMeasured;
      }
      std::ostringstream bound;
      bound << "spread " << number(run.dispersion, 4) << " over " << run.kept << " repetitions";
      failure = support::QuotedValue::make(manifest.unit, number(run.value), measured_tag,
                                           bound.str(), &result.measured);
      if (!failure.is_ok()) {
        break;
      }

      if (manifest.expected_kind == validate::ExpectedValueKind::kDeclared) {
        failure = point.expected_quoted(device.architecture, manifest.unit, &result.expected);
        if (!failure.is_ok()) {
          break;
        }
      } else {
        std::uint64_t predicted = 0;
        failure = validate::region_predicted_cycles(region, &predicted);
        if (!failure.is_ok()) {
          break;
        }
        // Per pass to per operation. The prediction is for one pass through the
        // region's repeated part and the kernel counted both, so the conversion
        // is arithmetic on numbers the run produced rather than a factor typed
        // in here.
        const double per_operation = static_cast<double>(predicted) *
                                     static_cast<double>(run.passes) /
                                     static_cast<double>(run.operations);
        failure = support::QuotedValue::make(manifest.unit, number(per_operation),
                                             support::ProvenanceTag::kSassDerived, std::string(),
                                             &result.expected);
        if (!failure.is_ok()) {
          break;
        }
      }

      std::printf("%-34s %-24s measured %10s   expected %10s   %u/%u reps   peak %u CTA\n",
                  point.symbol.c_str(), point.label.c_str(), number(run.value).c_str(),
                  result.expected.value().c_str(), run.kept, run.kept + run.discarded,
                  run.peak_ctas);
      std::fflush(stdout);
      results.push_back(result);
    }
  }

  if (locked) {
    reset_clocks(device.bus_id);
  }

  if (!failure.is_ok()) {
    return report(failure);
  }

  validate::MeasurementEnvironment environment;
  environment.host = options.alias.empty() ? host_name() : options.alias + " (" + host_name() + ")";
  environment.gpu_name = device.properties.name;
  std::ostringstream capability;
  capability << device.properties.major << "." << device.properties.minor;
  environment.compute_capability = capability.str();
  environment.driver_version = device.driver_version;
  environment.toolkit_version = version_text(device.runtime_version);
  environment.nvcc_command_line = NVARCHSIM_NVCC_COMMAND_LINE;
  environment.clock_behaviour = clock_behaviour;
  environment.recorded_at = now_iso8601();
  environment.architecture = device.architecture;

  std::ostringstream preamble;
  preamble << "Produced by microbench/main.cu. Every value is a clock64() difference taken inside "
              "the kernel around\nthe region whose SASS is printed with it, with exactly one CTA "
              "resident on the SM, asserted from\ninside the kernel through %smid rather than "
              "inferred from the launch. One row below is one manifest\nin microbench/rows, and "
              "the manifests are the acceptance set of spec-07 section 4.\n\nTwo rows of that set "
              "are deferred and this harness does not measure them. L1 and L2 capacity\nwould have "
              "measured the working-set size at which each level stops holding the set, and DRAM"
              "\nbandwidth would have measured the rate the memory system sustains once neither "
              "level does.\nBoth need a sweep over a working set larger than an SM's own "
              "structures rather than a region\nbetween two clock reads on one resident CTA, so "
              "they are named here and not silently absent.";

  const Status written = validate::write_measurement_record(
      options.record, "Ground-truth measurements on " + environment.gpu_name, preamble.str(),
      environment, results);
  if (!written.is_ok()) {
    return report(written);
  }
  std::printf("wrote %s\n", options.record.c_str());
  return 0;
}
