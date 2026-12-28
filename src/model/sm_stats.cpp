#include "model/sm_stats.h"

#include "model/sm_pipes.h"

namespace nvarchsim {
namespace model {
namespace {

// Emitted with the component's name beside them, so a renamed statistic is a
// visible diff rather than a silently missing column. The order matches the
// enumerator order and the static assertion checks the complete name table.
constexpr const char* kCounterNames[] = {
    "issue.instructions",
    "issue.instructions.sub_core_0",
    "issue.instructions.sub_core_1",
    "issue.instructions.sub_core_2",
    "issue.instructions.sub_core_3",
    "issue.cycles_no_eligible_warp",

    "issue.blocked.buffer_empty",
    "issue.blocked.stall_counter",
    "issue.blocked.yield_rule",
    "issue.blocked.wait_mask",
    "issue.blocked.constant_miss",
    "issue.blocked.pipe_busy",
    "issue.blocked.memory_queue_full",
    "issue.blocked.cta_barrier",

    "issue.constant_miss_abandoned",

    "fetch.requests",
    "fetch.l0_hits",
    "fetch.l0_misses",
    "fetch.stream_buffer_hits",
    "fetch.l1_hits",
    "fetch.l1_misses",
    "decode.instructions",

    "register_file.bank_conflict_bubbles",
    "register_file.port_reads",
    "register_file_cache.hits",
    "register_file_cache.misses",
    "register_file_cache.invalidations",
    "register_file_cache.hits_across_yield",
    "allocate.stall_cycles",

    "memory.submitted",
    "memory.completions",
    "memory.completion_unknown_token",
    "memory.queue_structural_stalls",
    "memory.environment_structural_stalls",
    "memory.address_calculation_stalls",

    "async_copy.groups_opened",
    "async_copy.groups_closed",
    "async_copy.group_overflow",
    "async_copy.wait_cycles",

    "divergence.divergent_instructions",
    "divergence.active_lanes",
    "divergence.yield_instructions",
    "scheduler.yield_bit_set",

    "control_bits.anomalous_stall_zero_with_yield_bit",
    "control_bits.anomalous_stall_high_with_yield_bit",

    "memory_order.fences_charged_without_ordering",

    "cta_barrier.arrivals",
    "cta_barrier.releases",

    "tensor.mma_issued",
    "tensor.rows_unsupported",
    "tensor.pipe_occupancy_cycles",
    "tensor.pipe_blocked_cycles",

    "spinloop.regions_entered",
    "spinloop.traced_iterations",
    "spinloop.simulated_iterations",
    "spinloop.instructions_drained",
    "spinloop.instructions_reissued",
    "spinloop.fallback_unsupported_opcode",
    "spinloop.fallback_no_operands",
    "spinloop.unreleased_failures",
    "spinloop.releases_published",
    "spinloop.releases_observed",

    "seam.events_undeliverable",

    "pmu.global_load_instructions",
    "pmu.global_store_instructions",
    "pmu.global_atomic_instructions",
    "pmu.global_reduction_instructions",
    "pmu.global_async_copy_instructions",
    "pmu.shared_load_instructions",
    "pmu.shared_store_instructions",
    "pmu.shared_atomic_instructions",
    "pmu.shared_reduction_instructions",
    "pmu.shared_async_copy_instructions",
    "pmu.other_memory_instructions",
    "pmu.pipe_lsu_instructions",
    "pmu.pipe_alu_instructions",
    "pmu.pipe_fma_instructions",
    "pmu.pipe_fp64_instructions",
    "pmu.pipe_tensor_instructions",
    "pmu.pipe_cbu_instructions",
    "pmu.pipe_uniform_instructions",
    "pmu.pipe_mio_instructions",
    "pmu.pipe_special_function_instructions",

    "pmu.hw_pipe_lsu_instructions",
    "pmu.hw_pipe_adu_instructions",
    "pmu.hw_pipe_alu_instructions",
    "pmu.hw_pipe_fma_instructions",
    "pmu.hw_pipe_fp64_instructions",
    "pmu.hw_pipe_tensor_instructions",
    "pmu.hw_pipe_cbu_instructions",
    "pmu.hw_pipe_uniform_instructions",
    "pmu.hw_pipe_xu_instructions",
};

static_assert(sizeof(kCounterNames) / sizeof(kCounterNames[0]) ==
                  static_cast<std::size_t>(SmStats::kIdCount),
              "every counter identifier needs a name and every name an identifier");

struct PhysicalPmuCounter {
  PmuPipe pipe;
  SmStats::Id id;
};

constexpr PhysicalPmuCounter kPhysicalPmuCounters[] = {
    {PmuPipe::Lsu, SmStats::kPmuHwPipeLsuInstructions},
    {PmuPipe::Adu, SmStats::kPmuHwPipeAduInstructions},
    {PmuPipe::Alu, SmStats::kPmuHwPipeAluInstructions},
    {PmuPipe::Fma, SmStats::kPmuHwPipeFmaInstructions},
    {PmuPipe::Fp64, SmStats::kPmuHwPipeFp64Instructions},
    {PmuPipe::Tensor, SmStats::kPmuHwPipeTensorInstructions},
    {PmuPipe::Cbu, SmStats::kPmuHwPipeCbuInstructions},
    {PmuPipe::Uniform, SmStats::kPmuHwPipeUniformInstructions},
    {PmuPipe::Xu, SmStats::kPmuHwPipeXuInstructions},
};

}  // namespace

SmStats::SmStats() : counters_(), regions_() {}

void SmStats::count_issue(std::uint32_t sub_core,
                          const trace::StaticInstruction& row) {
  count_issue(sub_core);

  if (row.klass == trace::InstructionClass::Memory) {
    const bool global_path = row.space == trace::MemorySpace::Global ||
                             row.space == trace::MemorySpace::Generic;
    const bool shared_path = row.space == trace::MemorySpace::Shared;
    if (global_path) {
      switch (row.access) {
        case trace::AccessKind::Load: count(kPmuGlobalLoadInstructions); break;
        case trace::AccessKind::Store: count(kPmuGlobalStoreInstructions); break;
        case trace::AccessKind::Atomic: count(kPmuGlobalAtomicInstructions); break;
        case trace::AccessKind::Reduction: count(kPmuGlobalReductionInstructions); break;
        case trace::AccessKind::AsyncCopy: count(kPmuGlobalAsyncCopyInstructions); break;
        case trace::AccessKind::None: count(kPmuOtherMemoryInstructions); break;
      }
    } else if (shared_path) {
      switch (row.access) {
        case trace::AccessKind::Load: count(kPmuSharedLoadInstructions); break;
        case trace::AccessKind::Store: count(kPmuSharedStoreInstructions); break;
        case trace::AccessKind::Atomic: count(kPmuSharedAtomicInstructions); break;
        case trace::AccessKind::Reduction: count(kPmuSharedReductionInstructions); break;
        case trace::AccessKind::AsyncCopy: count(kPmuSharedAsyncCopyInstructions); break;
        case trace::AccessKind::None: count(kPmuOtherMemoryInstructions); break;
      }
    } else {
      count(kPmuOtherMemoryInstructions);
    }
    if (row.space != trace::MemorySpace::Texture &&
        row.space != trace::MemorySpace::Surface) {
      count(kPmuPipeLsuInstructions);
    }
  } else {
    switch (pipe_of(row)) {
      case ExecPipe::Alu: count(kPmuPipeAluInstructions); break;
      case ExecPipe::Fma: count(kPmuPipeFmaInstructions); break;
      case ExecPipe::DoublePrecision: count(kPmuPipeFp64Instructions); break;
      case ExecPipe::Tensor: count(kPmuPipeTensorInstructions); break;
      case ExecPipe::Branch: count(kPmuPipeCbuInstructions); break;
      case ExecPipe::Uniform: count(kPmuPipeUniformInstructions); break;
      // ULDC and UMOV are uniform-datapath instructions on their own issue
      // seat; the logical bucket counts the datapath, not the seat.
      case ExecPipe::UniformMove: count(kPmuPipeUniformInstructions); break;
      case ExecPipe::Mio: count(kPmuPipeMioInstructions); break;
      case ExecPipe::SpecialFunction:
        count(kPmuPipeSpecialFunctionInstructions);
        break;
      case ExecPipe::None: break;
    }
  }

  const PmuPipeMask physical = pmu_pipe_mask(row);
  for (std::size_t i = 0;
       i < sizeof(kPhysicalPmuCounters) / sizeof(kPhysicalPmuCounters[0]); ++i) {
    if ((physical & pmu_pipe_bit(kPhysicalPmuCounters[i].pipe)) != 0) {
      count(kPhysicalPmuCounters[i].id);
    }
  }
}

void SmStats::emit(const char* component, engine::StatisticsSink& sink) const {
  for (std::size_t i = 0; i < counters_.size(); ++i) {
    engine::Counter counter(kCounterNames[i]);
    counter.add(counters_[i]);
    sink.emit_counter(component, counter);
  }
}

void SmStats::resize_regions(std::size_t count) {
  SpinloopRegionStats empty;
  empty.traced_iterations = 0;
  empty.simulated_iterations = 0;
  empty.instructions_drained = 0;
  empty.instructions_reissued = 0;
  empty.fallback_unsupported_opcode = 0;
  empty.fallback_no_operands = 0;
  empty.unreleased_failures = 0;
  regions_.assign(count, empty);
}

std::size_t SmStats::region_count() const { return regions_.size(); }

SmStats::SpinloopRegionStats& SmStats::region(std::size_t index) { return regions_[index]; }

const SmStats::SpinloopRegionStats& SmStats::region(std::size_t index) const {
  return regions_[index];
}

}  // namespace model
}  // namespace nvarchsim
