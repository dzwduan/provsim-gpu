#ifndef NVARCHSIM_MODEL_SM_PARAMETERS_H
#define NVARCHSIM_MODEL_SM_PARAMETERS_H

#include <cstdint>
#include <string>
#include <vector>

#include "model/sm_pipes.h"
#include "support/config_tree.h"
#include "support/parameter_provenance.h"
#include "support/status.h"
#include "trace/trace_seam.h"

// Everything the SM reads from configuration, in one place, loaded once.
//
// There are no defaults here. A missing key is an error from ConfigTree and
// stays one: a parameter a reader cannot see in the composed configuration
// cannot take effect in the run. Two keys have no default anywhere -- the
// instruction stream buffer's entry count and the register file's read ports
// per bank -- because spec-04 section 11 sweeps both and a default in a layer
// file would make the sweep unrunnable without editing that file.

namespace nvarchsim {
namespace model {

// The five selections this layer registers. They are stated by the run and not
// by a layer default, for the same reason: a swept or compared parameter that
// has a default is a parameter a run can forget to state.
inline constexpr const char* kArbiterKindKey = "sm.arbiter.kind";
inline constexpr const char* kRegisterFileKindKey = "sm.register_file.kind";
inline constexpr const char* kDivergenceKindKey = "sm.divergence.kind";
inline constexpr const char* kSpinloopKindKey = "sm.spinloop.kind";
// sm.dependence.kind is declared beside the resolvers it selects.

// One opcode's fixed latency and where the number came from. The provenance is
// carried rather than dropped so that replacing a compiler-inferred entry with
// a measured one is a data change and not a code change. It is the tag and not
// the string it was spelled with: a string is anything the file happens to say,
// which is how `estimate` -- a word outside spec-07 section 3's set -- was
// accepted here for as long as it was.
struct LatencyEntry {
  std::uint32_t base_opcode;
  std::uint32_t cycles;
  support::ProvenanceTag provenance;
};

struct SmParameters {
  SmParameters();

  std::uint32_t warps_per_sm;
  std::uint32_t ib_entries_per_warp;

  // Instruction supply, spec-04 section 3.
  std::uint32_t icache_line_bytes;
  std::uint32_t instruction_bytes;
  std::uint32_t l0_sets;
  std::uint32_t l0_ways;
  std::uint32_t l0_hit_latency;
  std::uint32_t stream_buffer_entries;  // swept; no layer default
  std::uint32_t stream_buffer_hit_latency;
  std::uint32_t l1_sets;
  std::uint32_t l1_ways;
  std::uint32_t l1_hit_latency;
  std::uint32_t l1_miss_latency;

  // Issue, spec-04 section 4. The scheduler abandons a constant-cache miss
  // after this many cycles and switches to the youngest ready warp.
  std::uint32_t constant_miss_abandon_cycles;

  // A taken direct BRA cannot issue its traced successor before this many
  // cycles have elapsed. This is a floor on the existing control stall, not an
  // execution-pipe interval or an issue-to-write-back latency.
  std::uint32_t taken_immediate_branch_issue_floor;

  // Register file, spec-04 section 7.
  std::uint32_t rf_banks;
  std::uint32_t rf_read_ports_per_bank;  // swept; no layer default
  std::uint32_t operand_read_cycles;
  std::uint32_t allocate_lookahead_cycles;
  std::uint32_t rfc_sub_entries;

  // Execution pipes, spec-04 section 8.
  //
  // Two of the seats carry no configured latency at all and pipe_has_latency is
  // how they say so. A tag records where a number came from, so a seat with no
  // number has nothing to tag; those two used to hold the strings "structural"
  // and "spec-06-rate-table", which state why there is no number rather than
  // where one came from and are in no tag set. The flag is separate rather than
  // a reserved tag value for the reason LatencyRow::has_raw is separate: every
  // member of the set is also a legal answer to the question the sentinel would
  // be standing in for.
  std::uint32_t pipe_interval[kExecPipeCount];
  std::uint32_t pipe_latency[kExecPipeCount];
  bool pipe_has_latency[kExecPipeCount];
  // Meaningful only where pipe_has_latency is set.
  support::ProvenanceTag pipe_latency_provenance[kExecPipeCount];
  std::vector<LatencyEntry> opcode_latency;  // ascending by base_opcode
  std::uint32_t variable_latency_writeback_extra;

  // The sub-core memory queues and their shared address service.
  std::uint32_t memory_lg_queue_capacity;
  support::ProvenanceTag memory_lg_queue_capacity_provenance;
  std::uint32_t memory_mio_queue_capacity;
  support::ProvenanceTag memory_mio_queue_capacity_provenance;
  std::uint32_t address_calculation_period;
  std::uint32_t address_calculation_latency;

  // The spinloop bound of spec-04 section 10.4.
  std::uint32_t spinloop_extra_iteration_bound;

  // The five selections, resolved from the run's own file.
  std::string arbiter_kind;
  std::string dependence_kind;
  std::string register_file_kind;
  std::string divergence_kind;
  std::string spinloop_kind;

  // The configured latency of one row: the opcode's own entry when the table
  // names it, otherwise its pipe's.
  std::uint32_t latency_of(const trace::StaticInstruction& row) const;
  std::uint32_t interval_of(ExecPipe pipe) const;
};

support::Status load_sm_parameters(const support::ConfigTree& config, SmParameters* out);

}  // namespace model
}  // namespace nvarchsim

#endif  // NVARCHSIM_MODEL_SM_PARAMETERS_H
