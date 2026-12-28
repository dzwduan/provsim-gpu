// The producer's sm_89 control extractor against the reader's, over every
// region there is.
//
// spec-02 section 4 requires the two implementations not to be shared, and
// spec-01 s.6.3's round trip is what establishes that a container's decoded
// fields match its raw word. A round trip run inside one implementation checks
// that implementation against itself; what it cannot detect is the two
// implementations having drifted apart, which is exactly what would make a
// container this tool writes decode differently in the simulator that reads it.
// This is the only place the two are compared, and it is committed because
// either side may be edited by a plan that never looks at the other.
//
// Exhaustive rather than sampled: the region is twenty bits, so the whole space
// is 1048576 words and costs less than a second. A sampled version of this check
// would be weaker for no saving.

#include <cstdint>
#include <cstring>
#include <string>

#include "check.h"
#include "support/diagnostic.h"
#include "trace/sm120_control.h"
#include "trace/sm89_control.h"
#include "tracer/host/control_decode.h"

namespace {

namespace ids = nvarchsim::support::diagnostic_id;
using nvarchsim::test::Failures;

constexpr std::uint32_t kRegionCount =
    1u << nvarchsim::trace::kControlRegionBitCount;

// The sixteen bytes in file order with a given target's control region and
// reserved field, everything else zero.
void compose_word_at(std::uint32_t region, std::uint8_t reserved,
                     unsigned region_first, unsigned region_bits,
                     unsigned reserved_first, unsigned reserved_bits,
                     std::uint8_t* word) {
  std::memset(word, 0, 16);
  for (unsigned i = 0; i < region_bits; ++i) {
    if ((region & (1u << i)) != 0) {
      const unsigned bit = region_first + i;
      word[bit / 8] |= static_cast<std::uint8_t>(1u << (bit % 8));
    }
  }
  for (unsigned i = 0; i < reserved_bits; ++i) {
    if ((reserved & (1u << i)) != 0) {
      const unsigned bit = reserved_first + i;
      word[bit / 8] |= static_cast<std::uint8_t>(1u << (bit % 8));
    }
  }
}

void compose_word(std::uint32_t region, std::uint8_t reserved,
                  std::uint8_t* word) {
  compose_word_at(region, reserved,
                  nvarchsim::trace::kControlRegionFirstBit,
                  nvarchsim::trace::kControlRegionBitCount,
                  nvarchsim::trace::kControlReservedFirstBit,
                  nvarchsim::trace::kControlReservedBitCount, word);
}

void compose_sm120_word(std::uint32_t region, std::uint8_t reserved,
                        std::uint8_t* word) {
  compose_word_at(region, reserved,
                  nvarchsim::trace::kSm120ControlRegionFirstBit,
                  nvarchsim::trace::kSm120ControlRegionBitCount,
                  nvarchsim::trace::kSm120ControlReservedFirstBit,
                  nvarchsim::trace::kSm120ControlReservedBitCount, word);
}

nvarchsim::trace::RawWord as_raw(const std::uint8_t* word) {
  nvarchsim::trace::RawWord raw;
  std::memcpy(raw.byte, word, 16);
  return raw;
}

std::string field_report(std::uint32_t region, const nvarchsim::tracer::ControlFields& producer,
                         const nvarchsim::trace::ControlFields& reader) {
  return "region " + std::to_string(region) + ": producer (" +
         std::to_string(producer.stall_count) + "," + std::to_string(producer.yield_encoded) + "," +
         std::to_string(producer.write_barrier) + "," + std::to_string(producer.read_barrier) +
         "," + std::to_string(producer.wait_mask) + "," + std::to_string(producer.reuse_mask) +
         ") reader (" + std::to_string(reader.stall_count) + "," +
         std::to_string(reader.yield_encoded) + "," + std::to_string(reader.write_barrier) + "," +
         std::to_string(reader.read_barrier) + "," + std::to_string(reader.wait_mask) + "," +
         std::to_string(reader.reuse_mask) + ")";
}

// Every region, both directions. The counters exist so that a systematic
// disagreement reports one line naming the first region rather than a million.
void check_agreement(Failures& failures) {
  std::uint64_t field_mismatches = 0;
  std::uint64_t region_mismatches = 0;
  std::uint64_t encode_mismatches = 0;
  std::uint32_t first_field_mismatch = 0;
  std::uint32_t first_region_mismatch = 0;
  std::uint32_t first_encode_mismatch = 0;
  nvarchsim::tracer::ControlFields first_producer;
  nvarchsim::trace::ControlFields first_reader;
  std::memset(&first_producer, 0, sizeof(first_producer));
  std::memset(&first_reader, 0, sizeof(first_reader));

  std::uint8_t word[16];
  for (std::uint32_t region = 0; region < kRegionCount; ++region) {
    compose_word(region, 0, word);
    const nvarchsim::trace::RawWord raw = as_raw(word);

    // The two implementations compose the region from the bytes differently,
    // so this is a check and not a restatement of the loop variable.
    if (nvarchsim::tracer::control_region(word) != region ||
        nvarchsim::trace::control_region_of(raw) != region) {
      if (region_mismatches == 0) {
        first_region_mismatch = region;
      }
      ++region_mismatches;
    }

    const nvarchsim::tracer::ControlFields producer = nvarchsim::tracer::decode_control(word);
    const nvarchsim::trace::ControlFields reader = nvarchsim::trace::decode_sm89_control(region);
    if (producer.stall_count != reader.stall_count ||
        producer.yield_encoded != reader.yield_encoded ||
        producer.write_barrier != reader.write_barrier ||
        producer.read_barrier != reader.read_barrier || producer.wait_mask != reader.wait_mask ||
        producer.reuse_mask != reader.reuse_mask) {
      if (field_mismatches == 0) {
        first_field_mismatch = region;
        first_producer = producer;
        first_reader = reader;
      }
      ++field_mismatches;
    }

    if (nvarchsim::tracer::encode_control(producer) != region) {
      if (encode_mismatches == 0) {
        first_encode_mismatch = region;
      }
      ++encode_mismatches;
    }
  }

  NVARCHSIM_CHECK_MSG(failures, region_mismatches == 0,
                      std::to_string(region_mismatches) + " regions compose differently, first " +
                          std::to_string(first_region_mismatch));
  NVARCHSIM_CHECK_MSG(failures, field_mismatches == 0,
                      std::to_string(field_mismatches) + " regions decode differently; " +
                          field_report(first_field_mismatch, first_producer, first_reader));
  NVARCHSIM_CHECK_MSG(failures, encode_mismatches == 0,
                      std::to_string(encode_mismatches) +
                          " regions do not re-encode to themselves, first " +
                          std::to_string(first_encode_mismatch));
}

bool is_error(const nvarchsim::support::Status& status, const char* identifier) {
  return !status.is_ok() && std::string(status.identifier()) == std::string(identifier);
}

std::string describe(const nvarchsim::support::Status& status) {
  if (status.is_ok()) {
    return "ok";
  }
  return std::string(status.identifier()) + ": " + status.detail();
}

// A control region with the named field set to the named value, everything else
// zero. The field offsets within the region are spec-01 s.6.1's.
std::uint32_t region_with_write_barrier(std::uint32_t value) { return (value & 0x7u) << 5; }
std::uint32_t region_with_read_barrier(std::uint32_t value) { return (value & 0x7u) << 8; }

// The three refusals of verify_control, and the order they are made in. The
// order is the part that is checked here: a word with a reserved bit set and a
// barrier index of six fails both tests, and reporting the barrier would name a
// consequence of a word this tool should not have been handed at all.
void check_refusals(Failures& failures) {
  std::uint8_t word[16];
  nvarchsim::tracer::ControlFields fields;

  compose_word(0, 0, word);
  NVARCHSIM_CHECK_MSG(failures, nvarchsim::tracer::verify_control(word, &fields).is_ok(),
                      describe(nvarchsim::tracer::verify_control(word, &fields)));

  for (std::uint8_t reserved = 1; reserved < 8; ++reserved) {
    compose_word(0, reserved, word);
    NVARCHSIM_CHECK(failures, nvarchsim::tracer::control_reserved(word) == reserved);
    const nvarchsim::support::Status status = nvarchsim::tracer::verify_control(word, &fields);
    NVARCHSIM_CHECK_MSG(failures, is_error(status, ids::kReservedValue), describe(status));
  }

  compose_word(region_with_write_barrier(6), 0, word);
  nvarchsim::support::Status status = nvarchsim::tracer::verify_control(word, &fields);
  NVARCHSIM_CHECK_MSG(failures, is_error(status, ids::kRangeBarrier), describe(status));

  compose_word(region_with_read_barrier(6), 0, word);
  status = nvarchsim::tracer::verify_control(word, &fields);
  NVARCHSIM_CHECK_MSG(failures, is_error(status, ids::kRangeBarrier), describe(status));

  compose_word(region_with_read_barrier(6), 1, word);
  status = nvarchsim::tracer::verify_control(word, &fields);
  NVARCHSIM_CHECK_MSG(failures, is_error(status, ids::kReservedValue), describe(status));

  // Seven is "no barrier" and is not the reserved index.
  compose_word(region_with_write_barrier(7) | region_with_read_barrier(7), 0, word);
  status = nvarchsim::tracer::verify_control(word, &fields);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), describe(status));
  NVARCHSIM_CHECK(failures, fields.write_barrier == 7 && fields.read_barrier == 7);
}

void check_ampere_target_dispatch(Failures& failures) {
  std::uint8_t word[16];
  compose_word(region_with_write_barrier(7) | region_with_read_barrier(7), 0,
               word);
  for (const std::uint32_t sm_version : {80u, 86u, 89u}) {
    nvarchsim::tracer::ControlFields fields = {};
    const nvarchsim::support::Status status =
        nvarchsim::tracer::verify_control(sm_version, word, &fields);
    NVARCHSIM_CHECK_MSG(failures, status.is_ok(), describe(status));
    NVARCHSIM_CHECK(failures,
                    fields.write_barrier == 7 && fields.read_barrier == 7);
    const nvarchsim::trace::TraceTargetDescriptor* target =
        nvarchsim::trace::trace_target_by_sm_version(sm_version);
    NVARCHSIM_CHECK(failures,
                    target != nullptr &&
                        target->control_encoding ==
                            nvarchsim::trace::ControlEncoding::Ampere);
  }

  nvarchsim::tracer::ControlFields fields = {};
  const nvarchsim::support::Status unsupported =
      nvarchsim::tracer::verify_control(90, word, &fields);
  NVARCHSIM_CHECK(failures,
                  is_error(unsupported, ids::kDecoderUnavailable));
}

void check_sm120_agreement(Failures& failures) {
  std::uint64_t mismatches = 0;
  std::uint8_t word[16];
  const std::uint32_t region_count =
      1u << nvarchsim::trace::kSm120ControlRegionBitCount;
  for (std::uint32_t region = 0; region < region_count; ++region) {
    compose_sm120_word(region, 0, word);
    const nvarchsim::trace::RawWord raw = as_raw(word);
    nvarchsim::tracer::ControlFields producer = {};
    const nvarchsim::support::Status verified =
        nvarchsim::tracer::verify_control(120, word, &producer);
    const nvarchsim::trace::ControlFields reader =
        nvarchsim::trace::decode_sm120_control(region);
    if (nvarchsim::trace::sm120_control_region_of(raw) != region ||
        nvarchsim::trace::sm120_control_reserved_of(raw) != 0) {
      ++mismatches;
      continue;
    }
    if (reader.write_barrier == 6 || reader.read_barrier == 6) {
      if (!is_error(verified, ids::kRangeBarrier)) ++mismatches;
      continue;
    }
    if (!verified.is_ok() || producer.stall_count != reader.stall_count ||
        producer.yield_encoded != reader.yield_encoded ||
        producer.write_barrier != reader.write_barrier ||
        producer.read_barrier != reader.read_barrier ||
        producer.wait_mask != reader.wait_mask ||
        producer.reuse_mask != reader.reuse_mask ||
        nvarchsim::trace::encode_sm120_control(reader) != region) {
      ++mismatches;
    }
  }
  NVARCHSIM_CHECK_MSG(failures, mismatches == 0,
                      std::to_string(mismatches) +
                          " sm_120 regions differ between producer and reader");
}

}  // namespace

int main() {
  Failures failures;
  check_agreement(failures);
  check_refusals(failures);
  check_ampere_target_dispatch(failures);
  check_sm120_agreement(failures);
  return failures.report("tracer-control-decode");
}
