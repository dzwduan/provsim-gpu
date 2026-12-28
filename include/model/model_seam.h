#ifndef NVARCHSIM_MODEL_MODEL_SEAM_H
#define NVARCHSIM_MODEL_MODEL_SEAM_H

#include <cstdint>
#include <memory>

#include "engine/engine_seam.h"
#include "support/config_tree.h"
#include "support/status.h"
#include "trace/trace_seam.h"

// The model seam, spec-00 section 5.4. Fixed here and unchanged between the
// single-SM stage and the full-GPU stage, per DR-0018.
//
// This header exists because three plans write the model layer at the same
// time and meet only here. Every type whose layout crosses between them is
// complete. Every class is declared and none is defined: the plan that owns
// each supplies the bodies, and it supplies them in its own directory, which
// is why the two classes at the end of this header carry a pointer to an
// implementation type declared and not defined here rather than the data
// members their owners will choose.

namespace nvarchsim {
namespace model {

// Identity of one in-flight warp-level memory access. Instance-owned: the high
// 16 bits are the sm_id and the low 48 a per-SM monotonic counter, so tokens
// are unique across the SMs one environment serves without a shared allocator,
// which DR-0002 would otherwise make awkward. Never a pointer, so a completion
// arriving after its issuer was torn down is detectable rather than undefined.
using RequestToken = std::uint64_t;

// The async_group value that says an access belongs to no group. 0 through 7
// name the eight groups, so the sentinel is outside that range rather than
// inside it: a group index that reads as "none" by being zero cannot be
// distinguished from group zero.
inline constexpr std::uint8_t kNoAsyncGroup = 0xFF;

// The third column of the spec-05 section 4 latency table.
//
// It is a property of the static instruction's address operand and not of the
// addresses themselves. A uniform register holds one value for the whole warp,
// so one address is computed; regular registers require 32, and the gap is 9
// against 11 cycles for a global load. It is never inferred from the lane
// addresses: 32 lanes that happen to carry one address were still computed 32
// times if the operand was a regular register.
//
// It is declared here and not with the memory layer's own types because it
// crosses this seam by value, in MemoryAccess below.
enum class AddressRegisterKind : std::uint8_t {
  Uniform = 0,
  Regular = 1,
  Immediate = 2,  // constant-bank offsets, which the table separates from both
};

// What the SM submits: one warp-level access, still expressed in lanes. lanes
// points into the caller's own storage and is valid only for the duration of
// the call.
struct MemoryAccess {
  RequestToken token;
  std::uint32_t sm_id;
  std::uint32_t sub_core;
  std::uint32_t static_id;  // attribution only; the memory hierarchy never reads the row
  trace::MemorySpace space;
  trace::AccessKind kind;
  std::uint8_t width_log2;
  std::uint8_t async_group;  // 0..7, or kNoAsyncGroup

  // The fourth index of the section 4 latency table the memory layer is
  // required to use. The other three -- space, kind and width_log2 -- are
  // already above, and this field is here for the same reason: static_id is
  // attribution only and the memory hierarchy never reads the static row, so an
  // access without this field leaves that layer no way to reach the row except
  // the one the line above forbids. The SM reads it from the address operand,
  // which is the only place it exists.
  AddressRegisterKind address_register;

  // The lanes that executed the instruction. Global/generic offsets name CUDA
  // allocations; shared offsets use allocation zero and their static memory
  // space disambiguates the CTA-relative namespace. Old containers can still
  // carry an active shared access without lane addresses, so this mask
  // distinguishes that case from a predicated-off access.
  std::uint32_t executing_mask;

  const trace::LaneAddress* lanes;
  std::uint16_t lane_count;
};

// What comes back. Exactly one per accepted access, carrying the token the
// submitter chose. The SM owns the mapping from token to the barriers it must
// decrement; the memory hierarchy holds the token and nothing else, which is
// what keeps dependence state out of the memory layer.
struct MemoryCompletion {
  RequestToken token;
  std::uint32_t lines;  // line requests the access became, for statistics
  engine::Cycle issued;
};

class MemoryCompletionSink {
 public:
  virtual ~MemoryCompletionSink() {}
  virtual void on_memory_complete(engine::Cycle now, const MemoryCompletion& completion) = 0;
};

// Receives an integrity fault produced by a void operation on an environment
// seam. The callback is optional so existing lightweight environments remain
// source-compatible; concrete environments invoke it only for their first
// fault.
class EnvironmentFaultSink {
 public:
  virtual ~EnvironmentFaultSink() {}
  virtual void on_environment_fault(const support::Status& status) = 0;
};

// What a CTA asks for and what it is given. Both are complete here rather than
// forward declarations because both cross this seam by value: the caller is the
// replay driver and the implementation is the environment, the two are written
// in parallel, and neither may define in its own directory a type the other
// must see. Every field comes from something the trace already carries.
//
// Nothing here is a residency model. The single-SM stage has one resident CTA,
// and the descriptor exists so that the second request is refused for a stated
// reason rather than accepted silently.
struct CtaDescriptor {
  std::uint32_t launch_seq;
  std::uint32_t cta[3];
  std::uint32_t block[3];  // threads per CTA
  std::uint32_t shared_bytes;
  std::uint32_t register_count;  // per thread
};

struct CtaSlot {
  std::uint32_t sm_id;
  std::uint32_t slot_index;  // 0 at the single-SM stage, which has one slot
};

// Defined by the component that owns the counters, not here: SmStats in
// include/model/sm_stats.h and GpuStats with the full-GPU stage. Declared here
// because only a reference to them crosses, which is the opposite case from
// CtaDescriptor above.
class SmStats;
class GpuStats;

enum class MemoryAdmissionBlock : std::uint8_t {
  None = 0,
  PrtFull,
  PortBusy,
  Unavailable,
};

struct MemoryAdmission {
  bool accepted;
  MemoryAdmissionBlock block;
  // Exact for PortBusy. Phase 3A records it; Phase 3B schedules the local wake.
  bool has_ready_cycle;
  engine::Cycle ready_cycle;
};

// Everything an SM needs from outside itself. The single-SM stage binds this to
// a single-client memory model and the full-GPU stage to the shared L2 and
// DRAM. The timing methods remain common between the stages; the optional fault
// observer only reports failures from void operations.
class SmEnvironment {
 public:
  virtual ~SmEnvironment() {}

  // Operations such as CTA release and release publication are deliberately
  // void at this stable seam. Implementations expose the first integrity fault
  // here so a caller does not have to know the concrete environment type to
  // terminate a run. A stateless test environment has no fault by default.
  virtual const support::Status& fault() const {
    static const support::Status kNoFault = support::Status::ok();
    return kNoFault;
  }

  virtual void bind_fault_sink(EnvironmentFaultSink* sink) {
    static_cast<void>(sink);
  }

  virtual void attach(std::uint32_t sm_id, MemoryCompletionSink* sink) = 0;

  // Back pressure is a query, exactly as a channel's is, and never a rejection
  // the caller resends: the framework model has no retry. A busy request port
  // names its exact release cycle; PRT release is completion-driven.
  virtual MemoryAdmission admission(std::uint32_t sm_id) const = 0;
  bool would_accept(std::uint32_t sm_id) const {
    return admission(sm_id).accepted;
  }

  // Adds cycles whose identical admission query was omitted while an SM slept.
  virtual void account_admission_wait(MemoryAdmissionBlock block,
                                      engine::Cycle cycles) = 0;

  // An accepted access promises exactly one completion carrying its token.
  // Returns an error only for a malformed access, never for a full structure.
  virtual support::Status submit(const MemoryAccess& access) = 0;

  // CCTL.IVALL invalidates the issuing SM's data-cache lines without
  // presenting a lane address. In-flight requests remain in flight and may
  // fill the cache after the invalidation.
  virtual void invalidate_l1(engine::Cycle now, std::uint32_t sm_id) = 0;

  virtual bool acquire_cta_slot(const CtaDescriptor& request, CtaSlot* out) = 0;
  virtual void release_cta_slot(const CtaSlot& slot) = 0;

  // Spinloop release visibility. Device-scope, because a release executed by
  // one SM ends a wait in another. The value becomes observable at the cycle
  // the releasing access completed and not before. Bounded by configuration; an
  // insertion past the bound is NVSIM-E-RELEASE-MAP-FULL and never an eviction.
  virtual void publish_release(engine::Cycle now, std::uint32_t allocation_id,
                               std::uint64_t offset, std::uint64_t value) = 0;
  virtual bool observe_release(engine::Cycle now, std::uint32_t allocation_id,
                               std::uint64_t offset, std::uint64_t* out) const = 0;
};

// This layer owns the factory for this layer's interface. Fidelity substitution
// for the memory hierarchy happens here, selected by configuration: the
// single-client environment and the full one are two implementations behind
// this one call.
class SmEnvironmentFactory {
 public:
  virtual ~SmEnvironmentFactory() {}
  virtual std::unique_ptr<SmEnvironment> create(engine::Engine& engine,
                                                const support::ConfigTree& config) = 0;
};

// What one delivered event did. An SM that cannot take an event now is not an
// SM that can never take it: the CTA slot may be held by a launch that is still
// draining, or the sub-core the warp belongs to may have no free slot. Retry
// says offer it again, Dropped says this event will never be placed and names a
// statistic that says why, and the two are not the same fact.
enum class DeliveryResult {
  Accepted,
  Retry,
  Dropped,
};

// The stable identity behind a dense warp handle.
//
// spec-01 section 3.6 makes the handle the reader's assignment and keeps the
// key behind it the reader's to answer, so an event alone does not name the CTA
// its warp belongs to or the warp's ordinal within that CTA -- and that ordinal
// is what spec-04 section 2 selects a sub-core with. This is the narrowest
// interface that answers it. A trace::TraceReader& would answer it too and
// would also give an SM open, next and seek, which is the dependency the push
// direction of deliver exists to remove.
class WarpKeySource {
 public:
  virtual ~WarpKeySource() {}
  virtual trace::WarpKey warp_key_of(trace::WarpHandle handle) const = 0;
};

// One SM. spec-00 section 5.4 fixes the two base classes, the constructor, and
// deliver and stats.
//
// The three overrides are part of this declaration rather than of the
// definition, and that is not a restatement of the base classes: SmCore is
// concrete here -- it has a constructor and a caller that constructs one --
// and a class that inherits two interfaces without overriding their pure
// virtual members is abstract. The plan that fills SmCore in owns src/model/
// and not this header, so an override it could not declare is an override it
// could not add.
class SmCore : public engine::Component,
               public MemoryCompletionSink,
               public EnvironmentFaultSink {
 public:
  SmCore(engine::Engine& engine, SmEnvironment& environment,
         const support::ConfigTree& config);
  ~SmCore() override;

  // What an event indexes and does not carry, bound once before the first
  // deliver. Both are the reader's and both are immutable for the container, so
  // they are bound once rather than repeated in every call; passing them per
  // event would make the per-event cost of this seam proportional to the size
  // of the tables.
  void bind_trace(const trace::StaticTables& tables, const WarpKeySource& warps);

  // Trace events routed to this SM by whatever holds the reader. The SM does
  // not pull: the trace-supply mechanism is the driver's and an SM that reached
  // for an event would need a reader, which is the dependency this seam
  // removes.
  //
  // The batch is the one the event came out of. An event of spec-01 section 3.6
  // names its lane addresses and its recorded operand values as ranges into
  // that batch's side arrays, so the event alone resolves to a shorter
  // instruction than the container holds. The batch changes per call and the
  // tables do not, which is why one is a parameter and the other a binding.
  DeliveryResult deliver(const trace::TraceEvent& event, const trace::EventBatch& batch);

  const SmStats& stats() const;
  void finalize_statistics();
  const support::Status& fault() const;

  // engine::Component.
  const char* name() const override;
  void on_event(engine::Engine& engine, engine::Cycle now,
                const engine::EventTag& tag) override;

  // MemoryCompletionSink.
  void on_memory_complete(engine::Cycle now, const MemoryCompletion& completion) override;

  // EnvironmentFaultSink.
  void on_environment_fault(const support::Status& status) override;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// The full-GPU stage only: it owns the grid scheduler, N SmCore and the memory
// hierarchy. Declared here at the single-SM stage rather than added when that
// stage ends, because spec-00 section 5.4 fixes this seam at the first stage and
// leaves it unchanged at the second, per DR-0018.
class Gpu {
 public:
  Gpu(engine::Engine& engine, const support::ConfigTree& config);
  ~Gpu();

  support::Status replay(trace::TraceReader& reader);
  const GpuStats& stats() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace model
}  // namespace nvarchsim

#endif  // NVARCHSIM_MODEL_MODEL_SEAM_H
