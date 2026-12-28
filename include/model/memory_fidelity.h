#ifndef NVARCHSIM_MODEL_MEMORY_FIDELITY_H
#define NVARCHSIM_MODEL_MEMORY_FIDELITY_H

#include <cstdint>
#include <memory>

#include "engine/engine_seam.h"
#include "engine/statistics.h"
#include "model/memory_model.h"
#include "model/memory_params.h"

// The memory.kind fidelities of spec-05 section 8.
//
//    fidelity name    stage    behaviour
//    --------------   ------   --------------------------------------------
//    fixed_latency    4        every request returns after a latency drawn
//                              from the section 4 table; no capacity, no
//                              contention beyond the L1 access port
//    two_level        6        sector caches, banked tag/data arrays, shared L2
//                              partitions and DRAM channels
//    null             tests    returns immediately; isolates spec-04

namespace nvarchsim {
namespace model {

class FixedLatencyMemory : public MemoryModel {
 public:
  explicit FixedLatencyMemory(const MemoryParams& params);

  const char* name() const override;
  MemoryIssue issue(engine::Cycle now, const MemoryRequest& request,
                    const LatencyRow& row, engine::Cycle completion_delay,
                    MemoryLineCompletionSink* sink,
                    std::uint32_t cookie) override;
  bool port_would_block(engine::Cycle now) const override;
  engine::Cycle port_ready_cycle(engine::Cycle now) const override;
  void invalidate_l1(engine::Cycle now) override;
  void emit(engine::StatisticsSink& sink) const override;

 private:
  engine::Cycle hit_latency_;
  engine::Channel port_;

  // spec-05 section 10's last entry: requests whose latency came from this
  // model rather than from a modelled level. At this stage it is every request,
  // and that is exactly what it exists to say -- a Stage 4 number read as a
  // Stage 6 one is the error the row prevents.
  engine::Counter requests_;
};

// Returns at the cycle it was offered. No port, no latency, no capacity.
//
// It is a fidelity and not a test double: it is registered under memory.kind
// like the others and selected by configuration, so a run that isolates
// spec-04's pipeline from the memory hierarchy is a configuration of the
// shipped simulator rather than a second build of it.
class NullMemory : public MemoryModel {
 public:
  NullMemory();

  const char* name() const override;
  MemoryIssue issue(engine::Cycle now, const MemoryRequest& request,
                    const LatencyRow& row, engine::Cycle completion_delay,
                    MemoryLineCompletionSink* sink,
                    std::uint32_t cookie) override;
  bool port_would_block(engine::Cycle now) const override;
  engine::Cycle port_ready_cycle(engine::Cycle now) const override;
  void invalidate_l1(engine::Cycle now) override;
  void emit(engine::StatisticsSink& sink) const override;

 private:
  engine::Counter requests_;
};

class TwoLevelMemoryState : public engine::Component {
 public:
  static support::Status create(engine::Engine& engine,
                                const support::ConfigTree& config,
                                std::shared_ptr<TwoLevelMemoryState>* out,
                                std::uint32_t modeled_sm_count = 0);
  ~TwoLevelMemoryState();

  void issue(engine::Cycle now, std::uint32_t sm_id,
             const MemoryRequest& request, const LatencyRow& row,
             engine::Cycle completion_delay,
             MemoryLineCompletionSink* sink, std::uint32_t cookie);
  bool port_would_block(engine::Cycle now, std::uint32_t sm_id) const;
  engine::Cycle port_ready_cycle(engine::Cycle now,
                                 std::uint32_t sm_id) const;
  support::Status configure_allocations(const trace::StaticTables& tables);
  support::Status configure_l1_carveout(std::uint32_t carveout_bytes,
                                        std::uint32_t* capacity_bytes);
  void observe_memcpy(engine::Cycle now, bool to_device, std::uint32_t allocation_id,
                      std::uint64_t offset, std::uint64_t length);
  void invalidate_l1(engine::Cycle now, std::uint32_t sm_id);
  void emit(engine::StatisticsSink& sink) const;

  const char* name() const override;
  void on_event(engine::Engine& engine, engine::Cycle now,
                const engine::EventTag& tag) override;

 private:
  TwoLevelMemoryState(engine::Engine& engine,
                      const support::ConfigTree& config,
                      std::uint32_t modeled_sm_count,
                      support::Status* status);
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

class TwoLevelMemory : public MemoryModel {
 public:
  TwoLevelMemory(std::shared_ptr<TwoLevelMemoryState> state, std::uint32_t sm_id);

  const char* name() const override;
  MemoryIssue issue(engine::Cycle now, const MemoryRequest& request,
                    const LatencyRow& row, engine::Cycle completion_delay,
                    MemoryLineCompletionSink* sink,
                    std::uint32_t cookie) override;
  bool port_would_block(engine::Cycle now) const override;
  engine::Cycle port_ready_cycle(engine::Cycle now) const override;
  void invalidate_l1(engine::Cycle now) override;
  void emit(engine::StatisticsSink& sink) const override;

 private:
  std::shared_ptr<TwoLevelMemoryState> state_;
  std::uint32_t sm_id_;
};

class FixedLatencyMemoryFactory : public MemoryModelFactory {
 public:
  MemoryModelHandle create(const support::ConfigTree& config) override;
};

class NullMemoryFactory : public MemoryModelFactory {
 public:
  MemoryModelHandle create(const support::ConfigTree& config) override;
};

}  // namespace model
}  // namespace nvarchsim

#endif  // NVARCHSIM_MODEL_MEMORY_FIDELITY_H
