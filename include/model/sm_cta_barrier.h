#ifndef NVARCHSIM_MODEL_SM_CTA_BARRIER_H
#define NVARCHSIM_MODEL_SM_CTA_BARRIER_H

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "model/sm_stats.h"
#include "model/sm_warp_slot.h"
#include "trace/trace_seam.h"

namespace nvarchsim {
namespace model {

class CtaBarrierUnit {
 public:
  CtaBarrierUnit();

  void bind_stats(SmStats* stats);
  void bind_supply_generation(std::uint64_t* generation);
  void register_cta(std::uint32_t slot, const std::vector<trace::WarpHandle>& warps);
  void register_cta(std::uint32_t slot, trace::WarpHandle warp_first,
                    std::size_t warp_count);
  void unregister_cta(std::uint32_t slot);
  bool arrive(engine::Cycle now, WarpSlot* warp, std::uint8_t barrier_id);
  bool arrive_deferred(engine::Cycle now, WarpSlot* warp,
                       std::uint8_t barrier_id);
  bool retire_warp(engine::Cycle now, trace::WarpHandle warp);
  std::string pending_detail() const;

 private:
  struct Barrier {
    std::vector<trace::WarpHandle> handles;
    std::vector<WarpSlot*> slots;
  };
  struct Cta {
    std::uint32_t slot;
    std::vector<trace::WarpHandle> warps;
    std::map<std::uint8_t, Barrier> barriers;
  };

  std::vector<Cta> ctas_;
  std::map<trace::WarpHandle, std::size_t> cta_of_;
  SmStats* stats_;
  std::uint64_t* supply_generation_;

  void release_if_complete(engine::Cycle now, Cta& cta, Barrier& barrier);
  bool arrive_impl(engine::Cycle now, WarpSlot* warp, std::uint8_t barrier_id,
                   bool blocks_warp);
};

}  // namespace model
}  // namespace nvarchsim

#endif  // NVARCHSIM_MODEL_SM_CTA_BARRIER_H
