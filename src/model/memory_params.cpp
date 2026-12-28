#include "model/memory_params.h"

#include <sstream>
#include <string>
#include <vector>

#include "support/diagnostic.h"
#include "support/parameter_provenance.h"

namespace nvarchsim {
namespace model {

namespace {

support::Status read_u32(const support::ConfigTree& config, const char* key, std::uint32_t* out) {
  std::uint64_t value = 0;
  const support::Status status = config.get_u64(key, &value);
  if (!status.is_ok()) {
    return status;
  }
  if (value > 0xFFFFFFFFull) {
    std::ostringstream detail;
    detail << key << " is " << value << ", which does not fit the 32-bit field that holds it";
    return support::Status::error(support::diagnostic_id::kConfigTypeMismatch, detail.str());
  }
  *out = static_cast<std::uint32_t>(value);
  return support::Status::ok();
}

support::Status read_cycles(const support::ConfigTree& config, const char* key,
                            engine::Cycle* out) {
  std::uint64_t value = 0;
  const support::Status status = config.get_u64(key, &value);
  if (!status.is_ok()) {
    return status;
  }
  *out = value;
  return support::Status::ok();
}

support::Status read_line_mapping(const support::ConfigTree& config, LineMapping* out) {
  const char* const key = "memory.a1.hash";
  std::string name;
  const support::Status status = config.get_str(key, &name);
  if (!status.is_ok()) {
    return status;
  }
  if (name == "line_aligned_allocation") {
    *out = LineMapping::LineAlignedAllocation;
    return support::Status::ok();
  }
  if (name == "packed_logical") {
    // Declared and refused rather than absent. Packing allocations end to end
    // needs each allocation's base and length, which is trace::AllocationRow,
    // and spec-00 section 5.4 puts no allocation table below this seam. A run
    // selecting it fails here naming what is missing, instead of getting the
    // other mapping under this name.
    std::ostringstream detail;
    detail << key
           << " selects packed_logical, which needs each allocation's base and length. "
              "spec-00 section 5.4 gives this layer an allocation identifier and an offset "
              "and no allocation table, so the mapping cannot be evaluated below this seam";
    return support::Status::error(support::diagnostic_id::kFidelityUnavailable, detail.str());
  }
  std::ostringstream detail;
  detail << key << " is " << name
         << ", which is not one of line_aligned_allocation, packed_logical";
  return support::Status::error(support::diagnostic_id::kConfigTypeMismatch, detail.str());
}

}  // namespace

support::Status load_memory_params(const support::ConfigTree& config, MemoryParams* out) {
  MemoryParams params;
  params.line_mapping = LineMapping::LineAlignedAllocation;
  params.line_bytes = 0;
  params.sector_bytes = 0;
  params.prt_entries = 0;
  params.l1_port_bytes_per_cycle = 0;
  params.l1_hit_latency_cycles = 0;
  params.shared_bank_count = 0;
  params.shared_bank_bytes = 0;
  params.shared_block_optin_max_bytes = 0;
  params.release_map_max_entries = 0;
  params.constant_line_bytes = 0;
  params.constant_l0_lines = 0;
  params.constant_l1_lines = 0;
  params.constant_l0_miss_penalty_cycles = 0;
  params.constant_l1_miss_penalty_cycles = 0;

  support::Status status = read_line_mapping(config, &params.line_mapping);
  if (!status.is_ok()) {
    return status;
  }

  struct U32Field {
    const char* key;
    std::uint32_t* field;
  };
  const U32Field u32_fields[] = {
      {"memory.line_bytes", &params.line_bytes},
      {"memory.sector_bytes", &params.sector_bytes},
      {"memory.prt.entries", &params.prt_entries},
      {"memory.l1.port_bytes_per_cycle", &params.l1_port_bytes_per_cycle},
      {"memory.shared.bank_count", &params.shared_bank_count},
      {"memory.shared.bank_bytes", &params.shared_bank_bytes},
      {"memory.shared.block_optin_max_bytes", &params.shared_block_optin_max_bytes},
      {"memory.constant.line_bytes", &params.constant_line_bytes},
      {"memory.constant.l0_lines", &params.constant_l0_lines},
      {"memory.constant.l1_lines", &params.constant_l1_lines},
  };
  for (std::size_t i = 0; i < sizeof(u32_fields) / sizeof(u32_fields[0]); ++i) {
    status = read_u32(config, u32_fields[i].key, u32_fields[i].field);
    if (!status.is_ok()) {
      return status;
    }
  }

  // Read on its own and not in the table above, because it is not a figure
  // about the part. It is how large the release map may grow before the run is
  // failed rather than allowed to lose an entry, so it has no origin in the
  // hardware to record and the completeness check below does not name it. The
  // separate read is where that distinction is stated in code, which is what
  // config/memory_structure.txt's block for the key says it is.
  status = read_u32(config, "memory.release_map.max_entries", &params.release_map_max_entries);
  if (!status.is_ok()) {
    return status;
  }

  struct CycleField {
    const char* key;
    engine::Cycle* field;
  };
  const CycleField cycle_fields[] = {
      {"memory.l1.hit_latency_cycles", &params.l1_hit_latency_cycles},
      {"memory.constant.l0_miss_penalty_cycles", &params.constant_l0_miss_penalty_cycles},
      {"memory.constant.l1_miss_penalty_cycles", &params.constant_l1_miss_penalty_cycles},
  };
  for (std::size_t i = 0; i < sizeof(cycle_fields) / sizeof(cycle_fields[0]); ++i) {
    status = read_cycles(config, cycle_fields[i].key, cycle_fields[i].field);
    if (!status.is_ok()) {
      return status;
    }
  }

  // Four parameters divide, and a zero in any of them is undefined behaviour
  // rather than a wrong cycle count. They are refused where they enter, which
  // is the reasoning engine::Channel's constructor already applies to its own
  // bandwidth; the difference is that this call has a Status to return, so it
  // returns one instead of ending the process.
  struct NonZero {
    const char* key;
    std::uint64_t value;
  };
  const NonZero non_zero[] = {
      {"memory.line_bytes", params.line_bytes},
      {"memory.sector_bytes", params.sector_bytes},
      {"memory.l1.port_bytes_per_cycle", params.l1_port_bytes_per_cycle},
      {"memory.shared.bank_count", params.shared_bank_count},
      {"memory.shared.bank_bytes", params.shared_bank_bytes},
      {"memory.constant.line_bytes", params.constant_line_bytes},
  };
  for (std::size_t i = 0; i < sizeof(non_zero) / sizeof(non_zero[0]); ++i) {
    if (non_zero[i].value == 0) {
      std::ostringstream detail;
      detail << non_zero[i].key << " is 0, and it is a divisor";
      return support::Status::error(support::diagnostic_id::kConfigTypeMismatch, detail.str());
    }
  }
  if (params.line_bytes % params.sector_bytes != 0 ||
      params.line_bytes / params.sector_bytes > 8) {
    return support::Status::error(
        support::diagnostic_id::kParameterDomain,
        "memory.sector_bytes must divide memory.line_bytes into at most eight sectors");
  }

  // The pending request table is the one structure whose exhaustion is a
  // modelled outcome, so a table with no entries would refuse every access and
  // report it as back pressure rather than as a configuration error.
  if (params.prt_entries == 0) {
    return support::Status::error(support::diagnostic_id::kConfigTypeMismatch,
                                  "memory.prt.entries is 0, so no access could ever be accepted");
  }

  // spec-07 section 3 over the two tables above and nothing else under
  // "memory.". memory.a1.hash is a mapping the run selects and
  // memory.release_map.max_entries bounds a table this model keeps; neither is
  // a claim about the part, and a prefix over "memory." would demand a tag on
  // both.
  std::vector<std::string> hardware_keys;
  for (std::size_t i = 0; i < sizeof(u32_fields) / sizeof(u32_fields[0]); ++i) {
    hardware_keys.push_back(u32_fields[i].key);
  }
  for (std::size_t i = 0; i < sizeof(cycle_fields) / sizeof(cycle_fields[0]); ++i) {
    hardware_keys.push_back(cycle_fields[i].key);
  }
  status = support::check_parameter_provenance(config, hardware_keys);
  if (!status.is_ok()) {
    return status;
  }

  *out = params;
  return support::Status::ok();
}

}  // namespace model
}  // namespace nvarchsim
