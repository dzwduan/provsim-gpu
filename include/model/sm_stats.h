#ifndef NVARCHSIM_MODEL_SM_STATS_H
#define NVARCHSIM_MODEL_SM_STATS_H

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "engine/statistics.h"
#include "trace/trace_seam.h"

// The SM's counters. model_seam.h declares this class and names this header as
// the place it is defined, because only a reference to it crosses the seam.
//
// A statistic is never read during the run by the model itself: a component
// that steered on its own counter would make the counter part of what is
// simulated. Everything here is written by the model and read by a report.

namespace nvarchsim {
namespace model {

inline constexpr std::uint32_t kSubCoreCount = 4;

class SmStats {
 public:
  // One enumerator per counter, so a mechanism adds a row here and a name in
  // the table beside it rather than a member and an emission site.
  enum Id {
    kIssuedInstructions = 0,
    kIssuedSubCore0,
    kIssuedSubCore1,
    kIssuedSubCore2,
    kIssuedSubCore3,
    kIssueCyclesNoEligibleWarp,

    // The six eligibility conditions of spec-04 section 4, counted where each
    // is the sole blocker, so a report can say which one held a warp.
    kBlockedBufferEmpty,
    kBlockedStallCounter,
    kBlockedYieldRule,
    kBlockedWaitMask,
    kBlockedConstantMiss,
    kBlockedPipeBusy,
    kBlockedMemoryQueueFull,
    kBlockedCtaBarrier,

    kConstantMissAbandoned,

    kFetchRequests,
    kFetchL0Hits,
    kFetchL0Misses,
    kFetchStreamBufferHits,
    kFetchL1Hits,
    kFetchL1Misses,
    kDecodedInstructions,

    kRegisterFileBankConflictBubbles,
    kRegisterFilePortReads,
    kRegisterFileCacheHits,
    kRegisterFileCacheMisses,
    kRegisterFileCacheInvalidations,
    // A validation observation: measured compiler streams should not reuse a
    // cached value across a yield, while a synthetic row can exercise it.
    kRegisterFileCacheHitsAcrossYield,
    kAllocateStallCycles,

    kMemorySubmitted,
    kMemoryCompletions,
    kMemoryCompletionUnknownToken,
    kMemoryQueueStructuralStalls,
    kMemoryEnvironmentStructuralStalls,
    kAddressCalculationStalls,

    kAsyncGroupsOpened,
    kAsyncGroupsClosed,
    kAsyncGroupOverflow,
    kAsyncCopyWaitCycles,

    kDivergentInstructions,
    kActiveLanes,
    kYieldInstructions,
    kYieldBitSet,

    // The two combinations of spec-04 section 5 that no compiler emits. They
    // are reported when they fire because nothing in the correlation set
    // exercises them.
    kAnomalousStallZeroWithYieldBit,
    kAnomalousStallHighWithYieldBit,

    // spec-04 section 10.3 charges a fence as an issue slot and lets it order
    // nothing. The count keeps the approximation visible per run.
    kFencesChargedWithoutOrdering,

    kCtaBarrierArrivals,
    kCtaBarrierReleases,

    // The tensor seat of spec-04 section 8. TensorStats counts what the matrix
    // unit did with a row; these count what the row cost the sub-core that
    // issued it, and they are here because this is the structure a report
    // reads. Neither set is derivable from the other: a report reading only
    // TensorStats cannot say how many cycles the seat was occupied, and one
    // reading only this cannot say how many registers the operand groups took.
    kTensorMmaIssued,
    // A row on the tensor seat that the measured taxonomy has no interval for,
    // or one this part does not implement. It is issued with no interval and no
    // latency of its own rather than given a default, which would be a
    // throughput claim about an instruction nobody timed. A non-zero value says
    // some of the run's tensor timing is absent, not approximate.
    kTensorRowsUnsupported,
    kTensorPipeOccupancyCycles,
    // The subset of kBlockedPipeBusy where the busy pipe was the tensor seat.
    // Counted separately and not instead: the interval here is spec-06's and
    // ranges over 4..32, so a run in which the tensor seat is the whole of the
    // issue stall reads the same in the general counter as one in which no
    // tensor row ever blocked anything.
    kTensorPipeBlockedCycles,

    kSpinloopRegionsEntered,
    kSpinloopTracedIterations,
    kSpinloopSimulatedIterations,
    kSpinloopInstructionsDrained,
    kSpinloopInstructionsReissued,
    kSpinloopFallbackUnsupportedOpcode,
    kSpinloopFallbackNoOperands,
    kSpinloopUnreleasedFailures,
    kSpinloopReleasesPublished,
    kSpinloopReleasesObserved,

    // Events handed to SmCore::deliver that it refused permanently: an event
    // whose kind this SM does not model, or one whose indices fall outside the
    // batch it came with. Retry is not counted here -- it asks the caller to
    // offer the same event again, so counting every offer would report a number
    // that grows with how often the caller retries rather than a number of
    // events. A non-zero value says the run's numbers are of a shorter stream
    // than the container holds.
    kSeamEventsUndeliverable,

    // Issue counters with direct NCU analogues. They are observational only:
    // no scheduling decision reads these values during a run.
    kPmuGlobalLoadInstructions,
    kPmuGlobalStoreInstructions,
    kPmuGlobalAtomicInstructions,
    kPmuGlobalReductionInstructions,
    kPmuGlobalAsyncCopyInstructions,
    kPmuSharedLoadInstructions,
    kPmuSharedStoreInstructions,
    kPmuSharedAtomicInstructions,
    kPmuSharedReductionInstructions,
    kPmuSharedAsyncCopyInstructions,
    kPmuOtherMemoryInstructions,
    kPmuPipeLsuInstructions,
    kPmuPipeAluInstructions,
    kPmuPipeFmaInstructions,
    kPmuPipeFp64Instructions,
    kPmuPipeTensorInstructions,
    kPmuPipeCbuInstructions,
    kPmuPipeUniformInstructions,
    kPmuPipeMioInstructions,
    kPmuPipeSpecialFunctionInstructions,

    // Physical-pipe observation buckets. These are a separate taxonomy from
    // ExecPipe because one Ada instruction can be visible in more than one
    // NCU pipe counter (for example S2R on LSU and ADU). They never steer
    // issue or timing.
    kPmuHwPipeLsuInstructions,
    kPmuHwPipeAduInstructions,
    kPmuHwPipeAluInstructions,
    kPmuHwPipeFmaInstructions,
    kPmuHwPipeFp64Instructions,
    kPmuHwPipeTensorInstructions,
    kPmuHwPipeCbuInstructions,
    kPmuHwPipeUniformInstructions,
    kPmuHwPipeXuInstructions,

    kIdCount
  };

  SmStats();

  void add(Id id, std::uint64_t amount) {
    counters_[static_cast<std::size_t>(id)] += amount;
  }
  void count(Id id) { add(id, 1); }
  std::uint64_t value(Id id) const {
    return counters_[static_cast<std::size_t>(id)];
  }

  // Per sub-core, so the AC-1 rate ceiling is checked against four counters
  // rather than one divided by four.
  void count_issue(std::uint32_t sub_core) {
    count(kIssuedInstructions);
    if (sub_core < kSubCoreCount) {
      add(static_cast<Id>(static_cast<std::size_t>(kIssuedSubCore0) + sub_core),
          1);
    }
  }

  // Records an issue and classifies the already-selected row for PMU
  // comparison. The row is not consulted by eligibility or timing.
  void count_issue(std::uint32_t sub_core,
                   const trace::StaticInstruction& row);

  void emit(const char* component, engine::StatisticsSink& sink) const;

  // spec-04 section 10.4 requires these per region rather than summed, because
  // a corpus on which traced and simulated agree everywhere is evidence the
  // mechanism is not reaching the workload.
  struct SpinloopRegionStats {
    std::uint64_t traced_iterations;
    std::uint64_t simulated_iterations;
    std::uint64_t instructions_drained;
    std::uint64_t instructions_reissued;
    std::uint64_t fallback_unsupported_opcode;
    std::uint64_t fallback_no_operands;
    std::uint64_t unreleased_failures;
  };

  void resize_regions(std::size_t count);
  std::size_t region_count() const;
  SpinloopRegionStats& region(std::size_t index);
  const SpinloopRegionStats& region(std::size_t index) const;

 private:
  std::array<std::uint64_t, static_cast<std::size_t>(kIdCount)> counters_;
  std::vector<SpinloopRegionStats> regions_;
};

}  // namespace model
}  // namespace nvarchsim

#endif  // NVARCHSIM_MODEL_SM_STATS_H
