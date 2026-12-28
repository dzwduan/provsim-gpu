#include "model/sm_parameters.h"

#include <algorithm>
#include <cstdlib>

#include "model/sm_dependence.h"
#include "support/diagnostic.h"

namespace nvarchsim {
namespace model {
namespace {

support::Status get_u32(const support::ConfigTree& config, const std::string& key,
                        std::uint32_t* out) {
  std::uint64_t value = 0;
  const support::Status status = config.get_u64(key, &value);
  if (!status.is_ok()) {
    return status;
  }
  if (value > 0xFFFFFFFFull) {
    return support::Status::error(support::diagnostic_id::kConfigTypeMismatch,
                                  key + " does not fit a 32-bit parameter");
  }
  *out = static_cast<std::uint32_t>(value);
  return support::Status::ok();
}

bool latency_precedes(const LatencyEntry& entry, std::uint32_t base_opcode) {
  return entry.base_opcode < base_opcode;
}

// "sm.latency.opcode_47.cycles" -> 47. The table is keyed by the identifier
// spec-01 section 6 assigns rather than by the mnemonic, because the mnemonic
// table is the trace layer's and a second copy of it here would be a second
// owner of the mapping. The file carries the mnemonic in a comment beside each
// row, which is what a reader needs and what nothing parses.
bool parse_opcode_key(const std::string& key, const char* suffix, std::uint32_t* out) {
  static const std::string kPrefix = "sm.latency.opcode_";
  if (key.compare(0, kPrefix.size(), kPrefix) != 0) {
    return false;
  }
  const std::size_t dot = key.find('.', kPrefix.size());
  if (dot == std::string::npos || key.compare(dot + 1, std::string::npos, suffix) != 0) {
    return false;
  }
  const std::string digits = key.substr(kPrefix.size(), dot - kPrefix.size());
  if (digits.empty()) {
    return false;
  }
  std::uint32_t value = 0;
  for (std::size_t i = 0; i < digits.size(); ++i) {
    if (digits[i] < '0' || digits[i] > '9') {
      return false;
    }
    value = value * 10 + static_cast<std::uint32_t>(digits[i] - '0');
  }
  *out = value;
  return true;
}

// One tag, read and parsed against spec-07 section 3's closed set. The value
// stored is the tag and not the spelling: a spelling nobody checks is how
// `estimate`, which is in no set, sat in this file's parameters for as long as
// it did.
support::Status load_provenance(const support::ConfigTree& config, const std::string& key,
                                support::ProvenanceTag* out) {
  std::string text;
  const support::Status read = config.get_str(key, &text);
  if (!read.is_ok()) {
    return read;
  }
  const support::Status parsed = support::parse_provenance_tag(text, out);
  if (!parsed.is_ok()) {
    return support::Status::error(parsed.identifier(), key + ": " + parsed.detail());
  }
  return support::Status::ok();
}

support::Status load_pipe_table(const support::ConfigTree& config, SmParameters* out) {
  for (std::uint8_t i = 0; i < kExecPipeCount; ++i) {
    const ExecPipe pipe = static_cast<ExecPipe>(i);
    if (pipe == ExecPipe::None) {
      // Not a pipe with no keys but the absence of one: the interval of one per
      // cycle and the latency of zero are what "no execution seat" means here
      // and are not timings anyone measured. There is no origin to tag, which
      // is what pipe_has_latency says.
      out->pipe_interval[i] = 1;
      out->pipe_latency[i] = 0;
      out->pipe_has_latency[i] = false;
      continue;
    }
    if (pipe == ExecPipe::Tensor) {
      // The tensor seat has no scalar interval and no scalar latency, and it
      // must not have one. spec-06 section 5 gives both per opcode and per
      // target, derived from six measured rates by
      // interval = max(floor, 4 sub-cores * 2MNK / rate), and they range over
      // 4..32 on this part alone. config/sm_core.txt used to carry 32 for both,
      // which is the QMMA.16832.F32 case specifically: consumed as a pipe-wide
      // number it would raise the sm_80 intervals of 4, 8 and 16 to 32 and
      // report the compiler's assumption of section 5.3 as the hardware's rate.
      //
      // Zero here is not a timing. SubCore reads the interval and the latency of
      // a tensor row from TensorPipe and never from these two, and a run that
      // reached them would accept an MMA every cycle -- which is why they are
      // zero and not some plausible constant that would hide the same mistake.
      // A slot holding no timing has no origin to state either, which is what
      // pipe_has_latency says; where a tensor row's real interval comes from is
      // a statement about config/tensor_pipe.txt's rates and not about this
      // seat.
      out->pipe_interval[i] = 0;
      out->pipe_latency[i] = 0;
      out->pipe_has_latency[i] = false;
      continue;
    }
    const std::string prefix = std::string("sm.pipe.") + exec_pipe_name(pipe) + ".";
    support::Status status = get_u32(config, prefix + "interval", &out->pipe_interval[i]);
    if (!status.is_ok()) {
      return status;
    }
    status = get_u32(config, prefix + "latency", &out->pipe_latency[i]);
    if (!status.is_ok()) {
      return status;
    }
    status = load_provenance(config, prefix + "latency.provenance",
                             &out->pipe_latency_provenance[i]);
    if (!status.is_ok()) {
      return status;
    }
    out->pipe_has_latency[i] = true;
  }
  return support::Status::ok();
}

support::Status load_opcode_latency(const support::ConfigTree& config, SmParameters* out) {
  const std::vector<std::string> keys = config.keys_under("sm.latency");
  for (std::size_t i = 0; i < keys.size(); ++i) {
    std::uint32_t base_opcode = 0;
    if (!parse_opcode_key(keys[i], "cycles", &base_opcode)) {
      continue;
    }
    LatencyEntry entry;
    entry.base_opcode = base_opcode;
    support::Status status = get_u32(config, keys[i], &entry.cycles);
    if (!status.is_ok()) {
      return status;
    }
    // The provenance is mandatory beside the value. An entry whose origin is
    // not stated cannot be told apart later from one that was measured.
    const std::string provenance_key =
        keys[i].substr(0, keys[i].size() - std::string("cycles").size()) + "provenance";
    status = load_provenance(config, provenance_key, &entry.provenance);
    if (!status.is_ok()) {
      return status;
    }
    out->opcode_latency.push_back(entry);
  }
  std::sort(out->opcode_latency.begin(), out->opcode_latency.end(),
            [](const LatencyEntry& left, const LatencyEntry& right) {
              return left.base_opcode < right.base_opcode;
            });
  return support::Status::ok();
}

}  // namespace

SmParameters::SmParameters()
    : warps_per_sm(0),
      ib_entries_per_warp(0),
      icache_line_bytes(0),
      instruction_bytes(0),
      l0_sets(0),
      l0_ways(0),
      l0_hit_latency(0),
      stream_buffer_entries(0),
      stream_buffer_hit_latency(0),
      l1_sets(0),
      l1_ways(0),
      l1_hit_latency(0),
      l1_miss_latency(0),
      constant_miss_abandon_cycles(0),
      taken_immediate_branch_issue_floor(0),
      rf_banks(0),
      rf_read_ports_per_bank(0),
      operand_read_cycles(0),
      allocate_lookahead_cycles(0),
      rfc_sub_entries(0),
      pipe_interval(),
      pipe_latency(),
      pipe_has_latency(),
      pipe_latency_provenance(),
      opcode_latency(),
      variable_latency_writeback_extra(0),
      memory_lg_queue_capacity(0),
      memory_lg_queue_capacity_provenance(support::ProvenanceTag::kAssumed),
      memory_mio_queue_capacity(0),
      memory_mio_queue_capacity_provenance(support::ProvenanceTag::kAssumed),
      address_calculation_period(0),
      address_calculation_latency(0),
      spinloop_extra_iteration_bound(0),
      arbiter_kind(),
      dependence_kind(),
      register_file_kind(),
      divergence_kind(),
      spinloop_kind() {
  // Before a load there is no seat with a configured latency and nothing that
  // could have an origin, so the flag is clear and the tag is the weakest of
  // the five rather than the first enumerator, which is ada-measured.
  for (std::uint8_t i = 0; i < kExecPipeCount; ++i) {
    pipe_interval[i] = 1;
    pipe_latency[i] = 0;
    pipe_has_latency[i] = false;
    pipe_latency_provenance[i] = support::ProvenanceTag::kAssumed;
  }
}

std::uint32_t SmParameters::latency_of(const trace::StaticInstruction& row) const {
  std::vector<LatencyEntry>::const_iterator at = std::lower_bound(
      opcode_latency.begin(), opcode_latency.end(), row.base_opcode, latency_precedes);
  if (at != opcode_latency.end() && at->base_opcode == row.base_opcode) {
    return at->cycles;
  }
  return pipe_latency[static_cast<std::uint8_t>(pipe_of(row))];
}

std::uint32_t SmParameters::interval_of(ExecPipe pipe) const {
  return pipe_interval[static_cast<std::uint8_t>(pipe)];
}

support::Status load_sm_parameters(const support::ConfigTree& config, SmParameters* out) {
  SmParameters loaded;
  struct Field {
    const char* key;
    std::uint32_t* target;
  };
  // The scalar keys split by role rather than by prefix. Every key in the first
  // table is a figure about the part and carries a spec-07 section 3 tag beside
  // it; the second table is the run's own -- two points spec-04 section 11
  // sweeps and one bound on a simulated wait -- and none of the three has an
  // origin in the hardware to state. Both tables live under "sm.", which is the
  // reason the completeness check at the end of this function is over a named
  // set and not over that prefix.
  const Field hardware_fields[] = {
      {"sm.warps_per_sm", &loaded.warps_per_sm},
      {"sm.ib_entries_per_warp", &loaded.ib_entries_per_warp},
      {"sm.icache.line_bytes", &loaded.icache_line_bytes},
      {"sm.instruction_bytes", &loaded.instruction_bytes},
      {"sm.icache.l0.sets", &loaded.l0_sets},
      {"sm.icache.l0.ways", &loaded.l0_ways},
      {"sm.icache.l0.hit_latency", &loaded.l0_hit_latency},
      {"sm.icache.stream_buffer.hit_latency", &loaded.stream_buffer_hit_latency},
      {"sm.icache.l1.sets", &loaded.l1_sets},
      {"sm.icache.l1.ways", &loaded.l1_ways},
      {"sm.icache.l1.hit_latency", &loaded.l1_hit_latency},
      {"sm.icache.l1.miss_latency", &loaded.l1_miss_latency},
      {"sm.issue.constant_miss_abandon_cycles", &loaded.constant_miss_abandon_cycles},
      {"sm.branch.taken_immediate_issue_floor", &loaded.taken_immediate_branch_issue_floor},
      {"sm.rf.banks", &loaded.rf_banks},
      {"sm.rf.operand_read_cycles", &loaded.operand_read_cycles},
      {"sm.rf.allocate_lookahead_cycles", &loaded.allocate_lookahead_cycles},
      {"sm.rfc.sub_entries", &loaded.rfc_sub_entries},
      {"sm.pipe.variable_latency_writeback_extra", &loaded.variable_latency_writeback_extra},
      {"sm.memory_queue.lg_capacity", &loaded.memory_lg_queue_capacity},
      {"sm.memory_queue.mio_capacity", &loaded.memory_mio_queue_capacity},
      {"sm.memory_queue.address_calculation_period", &loaded.address_calculation_period},
      {"sm.memory_queue.address_calculation_latency", &loaded.address_calculation_latency},
  };
  const Field run_fields[] = {
      {"sm.icache.stream_buffer.entries", &loaded.stream_buffer_entries},
      {"sm.rf.read_ports_per_bank", &loaded.rf_read_ports_per_bank},
      {"sm.spinloop.extra_iteration_bound", &loaded.spinloop_extra_iteration_bound},
  };
  for (std::size_t i = 0; i < sizeof(hardware_fields) / sizeof(hardware_fields[0]); ++i) {
    const support::Status status =
        get_u32(config, hardware_fields[i].key, hardware_fields[i].target);
    if (!status.is_ok()) {
      return status;
    }
  }
  for (std::size_t i = 0; i < sizeof(run_fields) / sizeof(run_fields[0]); ++i) {
    const support::Status status = get_u32(config, run_fields[i].key, run_fields[i].target);
    if (!status.is_ok()) {
      return status;
    }
  }

  struct Selection {
    const char* key;
    std::string* target;
  };
  const Selection selections[] = {
      {kArbiterKindKey, &loaded.arbiter_kind},
      {kDependenceKindKey, &loaded.dependence_kind},
      {kRegisterFileKindKey, &loaded.register_file_kind},
      {kDivergenceKindKey, &loaded.divergence_kind},
      {kSpinloopKindKey, &loaded.spinloop_kind},
  };
  for (std::size_t i = 0; i < sizeof(selections) / sizeof(selections[0]); ++i) {
    const support::Status status = config.get_str(selections[i].key, selections[i].target);
    if (!status.is_ok()) {
      return status;
    }
  }

  // Not one of the selections above. A selection names an implementation this
  // layer registers; this names where a number came from, and the two are read
  // against different closed sets.
  support::Status status =
      load_provenance(config, "sm.memory_queue.lg_capacity.provenance",
                      &loaded.memory_lg_queue_capacity_provenance);
  if (!status.is_ok()) {
    return status;
  }
  status = load_provenance(config, "sm.memory_queue.mio_capacity.provenance",
                           &loaded.memory_mio_queue_capacity_provenance);
  if (!status.is_ok()) {
    return status;
  }

  status = load_pipe_table(config, &loaded);
  if (!status.is_ok()) {
    return status;
  }
  status = load_opcode_latency(config, &loaded);
  if (!status.is_ok()) {
    return status;
  }

  // spec-07 section 3 over exactly the keys read above as figures about the
  // part: the hardware table and each configured pipe's interval. The pipe
  // latencies and the per-opcode latency rows are not repeated here because
  // load_pipe_table and load_opcode_latency already refuse a row whose tag is
  // absent, at the point they read it. The three keys of run_fields are absent
  // by construction and a tag on any of them would assert an origin that does
  // not exist.
  std::vector<std::string> hardware_keys;
  for (std::size_t i = 0; i < sizeof(hardware_fields) / sizeof(hardware_fields[0]); ++i) {
    hardware_keys.push_back(hardware_fields[i].key);
  }
  for (std::uint8_t i = 0; i < kExecPipeCount; ++i) {
    const ExecPipe pipe = static_cast<ExecPipe>(i);
    if (pipe == ExecPipe::None || pipe == ExecPipe::Tensor) {
      continue;  // no seat keys at all; see load_pipe_table
    }
    hardware_keys.push_back(std::string("sm.pipe.") + exec_pipe_name(pipe) + ".interval");
  }
  status = support::check_parameter_provenance(config, hardware_keys);
  if (!status.is_ok()) {
    return status;
  }

  *out = loaded;
  return support::Status::ok();
}

}  // namespace model
}  // namespace nvarchsim
