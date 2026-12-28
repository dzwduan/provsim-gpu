#ifndef NVARCHSIM_VALIDATE_MEASUREMENT_RECORD_H
#define NVARCHSIM_VALIDATE_MEASUREMENT_RECORD_H

#include <cstddef>
#include <string>
#include <vector>

#include "support/status.h"
#include "support/toolchain.h"
#include "support/parameter_provenance.h"

// The record spec-07 section 3 requires, written by the run that produced it.
//
//     record per measurement
//     ----------------------
//     host, GPU name, compute capability, driver version
//     CUDA toolkit version, nvcc command line, SASS of the measured region
//     clock behaviour during the run: locked or not, and to what
//     the value, over how many repetitions, with the dispersion
//     provenance tag
//
// Every one of those is a field here and none of them has a default. A record
// the harness could write without knowing which machine produced it would be a
// record that cannot be compared with the next one, and comparing two of them
// across two machines is the entire purpose of the working agreement in
// spec-07 section 10: a row is run first on the Ampere host against an
// independent expected value, and only then on the correlation target.
//
// The value and the expected value are QuotedValue, so neither can reach the
// file without its provenance tag beside it.

namespace nvarchsim {
namespace validate {

struct MeasurementEnvironment {
  std::string host;
  std::string gpu_name;
  std::string compute_capability;
  std::string driver_version;
  std::string toolkit_version;
  std::string nvcc_command_line;
  std::string clock_behaviour;  // "locked to N MHz" or why it is not
  std::string recorded_at;      // ISO-8601, local time of the run
  std::string architecture;     // the SASS architecture the region was read at
};

struct MeasurementPoint {
  std::string row;
  std::string symbol;
  std::string label;
  std::string mechanism;
  std::string spec;

  support::QuotedValue measured;
  support::QuotedValue expected;

  unsigned repetitions;           // repetitions that survived the clock tolerance
  unsigned discarded;             // repetitions discarded because the clock moved
  double dispersion;              // max minus min over the surviving repetitions

  // The interval itself, before it is divided. `measured` above is the row's
  // unit -- cycles per operation, per issue, per pass -- and a correlation
  // against a replay needs the numerator and the denominator separately: a
  // replay of the same region reports a cycle count and nothing it could
  // divide by. Recording only the ratio would leave the consumer to recover
  // the interval from a divisor it does not have.
  double region_cycles;            // the clock64() difference, median over warps
  unsigned long long operations;   // what the kernel counted between the reads
  unsigned long long passes;       // times the warp went round the region's loop
  unsigned observed_peak_ctas;    // the co-residency the kernel observed per SM
  std::string residency_claim;    // what the row declared about co-residency
  std::size_t region_instructions;
  std::string region_sass;  // the disassembled region, as read
};

// Markdown, because every other record in docs/ is markdown and because the
// region listings are only readable as preformatted text. `title` and
// `preamble` are the run's own statement of what it was measuring; the fields
// above are written verbatim under it.
support::Status write_measurement_record(const std::string& path, const std::string& title,
                                         const std::string& preamble,
                                         const MeasurementEnvironment& environment,
                                         const std::vector<MeasurementPoint>& points);

// The same format, read back. A correlation is a comparison against a recorded
// hardware number, so something has to read the record, and the only place a
// reader belongs is beside the writer: two files would be two statements of one
// format, and the one that was not edited would go stale silently.
//
// The region listing is not read back. It is there for a person deciding
// whether the region is the one the row claims, which is a judgement no
// consumer of this function makes, and carrying it would make every point cost
// a kilobyte to hold. `region_sass` is left empty and `region_instructions` is
// read from the count the record states.
support::Status read_measurement_record(const std::string& path,
                                        MeasurementEnvironment* environment,
                                        std::vector<MeasurementPoint>* points);

}  // namespace validate
}  // namespace nvarchsim

#endif  // NVARCHSIM_VALIDATE_MEASUREMENT_RECORD_H
