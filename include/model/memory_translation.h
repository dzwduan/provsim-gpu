#ifndef NVARCHSIM_MODEL_MEMORY_TRANSLATION_H
#define NVARCHSIM_MODEL_MEMORY_TRANSLATION_H

#include <cstdint>
#include <vector>

#include "engine/statistics.h"
#include "support/config_tree.h"
#include "support/status.h"
#include "trace/trace_seam.h"

namespace nvarchsim {
namespace model {

enum class TranslationKind : std::uint8_t {
  Ideal = 0,
  UtLb2MiB = 1,
};

enum class TranslationLookup : std::uint8_t {
  IdealBypass = 0,
  UnknownPageBypass,
  Hit,
  Miss,
};

struct TranslationParams {
  TranslationKind kind;
  std::uint32_t page_bytes;
  std::uint32_t entries;
};

support::Status load_translation_params(const support::ConfigTree& config,
                                        TranslationParams* out);

// One device-scope owner containing one independent LTP uTLB view per modeled
// SM. A miss fills immediately because downstream translation timing is still
// ideal; this primitive models page identity, reach, replacement and counters,
// not page-walk latency.
class TranslationState {
 public:
  TranslationState(const TranslationParams& params, std::uint32_t sm_count);

  support::Status configure_allocations(const trace::StaticTables& tables);
  support::Status validate(std::uint32_t sm_id, std::uint32_t allocation_id,
                           std::uint64_t offset) const;
  support::Status reference(std::uint32_t sm_id,
                            std::uint32_t allocation_id,
                            std::uint64_t offset,
                            TranslationLookup* out);
  void emit(engine::StatisticsSink& sink) const;
  const char* kind_name() const;
  std::uint32_t sm_count() const { return static_cast<std::uint32_t>(per_sm_.size()); }

 private:
  struct Allocation {
    trace::AllocationPageClass page_class;
    std::uint64_t logical_base;
    std::uint64_t length;
  };

  struct Entry {
    std::uint64_t page;
    std::uint64_t last_use;
  };

  TranslationParams params_;
  std::vector<Allocation> allocations_;
  std::vector<std::vector<Entry> > per_sm_;
  std::uint64_t use_sequence_;

  engine::Counter ideal_bypasses_;
  engine::Counter unknown_page_bypasses_;
  engine::Counter lookups_;
  engine::Counter hits_;
  engine::Counter misses_;
  engine::Counter fills_;
  engine::Counter evictions_;
  bool configured_;
};

}  // namespace model
}  // namespace nvarchsim

#endif  // NVARCHSIM_MODEL_MEMORY_TRANSLATION_H
