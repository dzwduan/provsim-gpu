#include <cstdint>
#include <string>
#include <vector>

#include "check.h"
#include "engine/statistics.h"
#include "model/memory_translation.h"
#include "support/config_tree.h"
#include "support/diagnostic.h"
#include "trace/trace_seam.h"

namespace {

using nvarchsim::engine::StatisticsReport;
using nvarchsim::model::TranslationKind;
using nvarchsim::model::TranslationLookup;
using nvarchsim::model::TranslationParams;
using nvarchsim::model::TranslationState;
using nvarchsim::test::Failures;
using nvarchsim::trace::AllocationMappingKind;
using nvarchsim::trace::AllocationPageClass;
using nvarchsim::trace::AllocationRow;
using nvarchsim::trace::MemorySpace;
using nvarchsim::trace::StaticTables;

std::uint64_t counter(const TranslationState& state, const char* statistic) {
  StatisticsReport report;
  state.emit(report);
  for (const StatisticsReport::CounterRow& row : report.counter_rows()) {
    if (row.component == "memory.translation" && row.statistic == statistic) {
      return row.value;
    }
  }
  return 0;
}

StaticTables tables_for(const std::vector<AllocationRow>& allocations) {
  StaticTables tables = {};
  tables.allocations = allocations.data();
  tables.allocation_count = allocations.size();
  return tables;
}

TranslationLookup reference(Failures& failures, TranslationState* state,
                            std::uint32_t sm_id, std::uint32_t allocation_id,
                            std::uint64_t offset) {
  TranslationLookup lookup = TranslationLookup::IdealBypass;
  const nvarchsim::support::Status status =
      state->reference(sm_id, allocation_id, offset, &lookup);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  return lookup;
}

}  // namespace

int main(int argc, char** argv) {
  Failures failures;
  NVARCHSIM_CHECK_MSG(failures, argc == 3,
                      "expected A800 translation and RTX 4090 configurations");
  if (argc != 3) return failures.report("model-memory-translation");

  nvarchsim::support::ConfigTree a800_config;
  nvarchsim::support::Status status = nvarchsim::support::load_config(
      {argv[1]}, &a800_config);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  TranslationParams shipped = {};
  if (status.is_ok()) {
    status = nvarchsim::model::load_translation_params(a800_config, &shipped);
    NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
    NVARCHSIM_CHECK(failures, shipped.kind == TranslationKind::UtLb2MiB);
    NVARCHSIM_CHECK(failures, shipped.entries == 16);
    NVARCHSIM_CHECK(failures, shipped.page_bytes == 2u * 1024u * 1024u);
  }
  nvarchsim::support::ConfigTree rtx4090_config;
  status = nvarchsim::support::load_config({argv[2]}, &rtx4090_config);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  if (status.is_ok()) {
    status = nvarchsim::model::load_translation_params(rtx4090_config, &shipped);
    NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
    NVARCHSIM_CHECK(failures, shipped.kind == TranslationKind::Ideal);
  }

  const std::uint64_t page_bytes = 2ull * 1024ull * 1024ull;
  const TranslationParams params = {TranslationKind::UtLb2MiB,
                                    static_cast<std::uint32_t>(page_bytes), 16};
  std::vector<AllocationRow> allocations(2);
  allocations[0] = AllocationRow{0, MemorySpace::Global, 0,
                                 64 * page_bytes,
                                 AllocationMappingKind::Device,
                                 AllocationPageClass::Page2MiB};
  allocations[1] = AllocationRow{1, MemorySpace::Global, 64 * page_bytes,
                                 page_bytes,
                                 AllocationMappingKind::Device,
                                 AllocationPageClass::Unknown};
  TranslationState state(params, 2);
  status = state.configure_allocations(tables_for(allocations));
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  if (status.is_ok()) {
    for (std::uint64_t page = 0; page < 16; ++page) {
      NVARCHSIM_CHECK(failures,
                      reference(failures, &state, 0, 0, page * page_bytes) ==
                          TranslationLookup::Miss);
    }
    NVARCHSIM_CHECK(failures,
                    reference(failures, &state, 0, 0, 0) ==
                        TranslationLookup::Hit);
    NVARCHSIM_CHECK(failures,
                    reference(failures, &state, 0, 0, 16 * page_bytes) ==
                        TranslationLookup::Miss);
    NVARCHSIM_CHECK(failures,
                    reference(failures, &state, 0, 0, 0) ==
                        TranslationLookup::Hit);
    NVARCHSIM_CHECK(failures,
                    reference(failures, &state, 0, 0, page_bytes) ==
                        TranslationLookup::Miss);
    NVARCHSIM_CHECK(failures,
                    reference(failures, &state, 1, 0, 0) ==
                        TranslationLookup::Miss);
    NVARCHSIM_CHECK(failures,
                    reference(failures, &state, 0, 1, 0) ==
                        TranslationLookup::UnknownPageBypass);
    NVARCHSIM_CHECK(failures,
                    counter(state, "translation-utlb-lookups") == 21);
    NVARCHSIM_CHECK(failures,
                    counter(state, "translation-utlb-hits") == 2);
    NVARCHSIM_CHECK(failures,
                    counter(state, "translation-utlb-misses") == 19);
    NVARCHSIM_CHECK(failures,
                    counter(state, "translation-utlb-evictions") == 2);
    NVARCHSIM_CHECK(failures,
                    counter(state, "translation-unknown-page-bypasses") == 1);
  }

  allocations[0].page_class = AllocationPageClass::Page64KiB;
  TranslationState unsupported(params, 1);
  status = unsupported.configure_allocations(tables_for(allocations));
  NVARCHSIM_CHECK(failures, !status.is_ok());
  NVARCHSIM_CHECK(failures,
                  std::string(status.identifier()) ==
                      nvarchsim::support::diagnostic_id::kFidelityUnavailable);

  const TranslationParams ideal_params = {TranslationKind::Ideal, 0, 0};
  TranslationState ideal(ideal_params, 1);
  status = ideal.configure_allocations(tables_for(allocations));
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  if (status.is_ok()) {
    NVARCHSIM_CHECK(failures,
                    reference(failures, &ideal, 0, 0, 0) ==
                        TranslationLookup::IdealBypass);
    NVARCHSIM_CHECK(failures,
                    counter(ideal, "translation-ideal-bypasses") == 1);
  }

  TranslationState unbound(params, 1);
  TranslationLookup invalid = TranslationLookup::Hit;
  status = unbound.reference(0, 0, 0, &invalid);
  NVARCHSIM_CHECK(failures, !status.is_ok());
  status = state.reference(2, 0, 0, &invalid);
  NVARCHSIM_CHECK(failures, !status.is_ok());
  status = state.reference(0, 2, 0, &invalid);
  NVARCHSIM_CHECK(failures, !status.is_ok());
  status = state.reference(0, 0, 64 * page_bytes, &invalid);
  NVARCHSIM_CHECK(failures, !status.is_ok());

  std::vector<AllocationRow> shared_page(2);
  shared_page[0] = AllocationRow{0, MemorySpace::Global, 0, page_bytes,
                                 AllocationMappingKind::Device,
                                 AllocationPageClass::Page2MiB};
  shared_page[1] = AllocationRow{1, MemorySpace::Global, page_bytes, page_bytes,
                                 AllocationMappingKind::Device,
                                 AllocationPageClass::Page2MiB};
  TranslationState logical_pages(params, 1);
  status = logical_pages.configure_allocations(tables_for(shared_page));
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  if (status.is_ok()) {
    NVARCHSIM_CHECK(failures,
                    reference(failures, &logical_pages, 0, 0, 0) ==
                        TranslationLookup::Miss);
    NVARCHSIM_CHECK(failures,
                    reference(failures, &logical_pages, 0, 1, 0) ==
                        TranslationLookup::Miss);
  }

  return failures.report("model-memory-translation");
}
