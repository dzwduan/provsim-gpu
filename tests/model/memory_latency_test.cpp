// The shipped section 4 table, read as the model reads it.
//
// Two things are checked and they fail for different reasons. The shipped file
// is checked against the four structural facts spec-05 section 4 derives from
// it, because those facts are rules in the model and an edit that breaks one is
// an edit that has changed the model without changing any code. The loader is
// checked against the tags it must refuse, because a row with no provenance, or
// with a provenance outside spec-07 section 3's set, is the exact failure
// spec-05 section 14 exists to prevent and it is invisible at every other point
// in the system. ada-measured is checked from the other side: it is in that set,
// so the loader must not refuse it.
//
// The literal cycle counts of all thirty rows are deliberately not restated
// here. That would be a copy of the configuration file agreeing with itself.

#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "check.h"
#include "model/memory_latency.h"
#include "support/config_tree.h"
#include "support/diagnostic.h"

namespace {

using nvarchsim::model::AddressRegisterKind;
using nvarchsim::model::LatencyRow;
using nvarchsim::model::LatencyTable;
using nvarchsim::support::ConfigTree;
using nvarchsim::support::ProvenanceTag;
using nvarchsim::support::Status;
using nvarchsim::test::Failures;
using nvarchsim::trace::AccessKind;
using nvarchsim::trace::MemorySpace;

bool identifier_is(const Status& status, const char* expected) {
  return !status.is_ok() && std::string(status.identifier()) == std::string(expected);
}

// A row by its composed key, so a failing check names the row.
LatencyRow row_of(Failures& failures, const LatencyTable& table, const char* key) {
  LatencyRow row;
  row.war = 0;
  row.raw = 0;
  row.has_raw = false;
  row.provenance = ProvenanceTag::kAmpereMeasured;
  const Status status = table.row(key, &row);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), std::string("no row ") + key);
  return row;
}

void write_file(const std::string& path, const std::string& text) {
  std::ofstream out(path.c_str());
  out << text;
}

// Loads one scratch file alone. The shipped file is not composed with it,
// because load_config refuses a key defined twice rather than overriding, so a
// case that needs a different value for a shipped key needs its own tree.
Status load_alone(const std::string& path, LatencyTable* table) {
  ConfigTree tree;
  const Status composed = nvarchsim::support::load_config(std::vector<std::string>(1, path), &tree);
  if (!composed.is_ok()) {
    return composed;
  }
  return table->load(tree);
}

void check_shipped_table(Failures& failures, const std::string& shipped) {
  ConfigTree tree;
  const Status composed =
      nvarchsim::support::load_config(std::vector<std::string>(1, shipped), &tree);
  NVARCHSIM_CHECK_MSG(failures, composed.is_ok(), composed.detail());
  if (!composed.is_ok()) {
    return;
  }

  LatencyTable table;
  const Status loaded = table.load(tree);
  NVARCHSIM_CHECK_MSG(failures, loaded.is_ok(), loaded.detail());
  if (!loaded.is_ok()) {
    return;
  }

  // Thirty-one rows: the original thirty plus the now-observed immediate-address
  // 128-bit shared load. A row that disappears is a latency the model will
  // refuse to serve at run time, and a row that appears needs its own evidence.
  NVARCHSIM_CHECK(failures, table.size() == 34);

  // Fact 1. Address register type changes the latency, and the gap is 9 against
  // 11 for global loads. Asserted as the difference and as both endpoints,
  // because a table that moved both by the same amount would keep the
  // difference and would no longer be the measurement.
  const LatencyRow global_32_uniform = row_of(failures, table, "global.load.32.uniform");
  const LatencyRow global_32_regular = row_of(failures, table, "global.load.32.regular");
  NVARCHSIM_CHECK(failures, global_32_uniform.war == 9);
  NVARCHSIM_CHECK(failures, global_32_regular.war == 11);
  NVARCHSIM_CHECK(failures, global_32_regular.war - global_32_uniform.war == 2);

  // Fact 2, the load half. RAW grows with the transferred size at a measured
  // 512 bits per cycle, which over a 32-lane warp is 2 cycles for the step from
  // 32 to 64 bits and 6 for the step from 32 to 128. It holds for both register
  // kinds and it is a property of the return path, not of the address.
  const char* const global_load_widths[2][3] = {
      {"global.load.32.uniform", "global.load.64.uniform", "global.load.128.uniform"},
      {"global.load.32.regular", "global.load.64.regular", "global.load.128.regular"}};
  for (int kind = 0; kind < 2; ++kind) {
    const LatencyRow narrow = row_of(failures, table, global_load_widths[kind][0]);
    const LatencyRow wide = row_of(failures, table, global_load_widths[kind][1]);
    const LatencyRow widest = row_of(failures, table, global_load_widths[kind][2]);
    NVARCHSIM_CHECK(failures, narrow.has_raw && wide.has_raw && widest.has_raw);
    NVARCHSIM_CHECK(failures, wide.raw - narrow.raw == 2);
    NVARCHSIM_CHECK(failures, widest.raw - narrow.raw == 6);
  }

  // Fact 2, the store half. WAR grows with the written size because the value
  // is read from the register file: 64-bit adds 2 and 128-bit adds 6 over
  // 32-bit. No store row has a RAW column at all.
  const char* const global_store_widths[3] = {
      "global.store.32.regular", "global.store.64.regular", "global.store.128.regular"};
  const LatencyRow store_32 = row_of(failures, table, global_store_widths[0]);
  const LatencyRow store_64 = row_of(failures, table, global_store_widths[1]);
  const LatencyRow store_128 = row_of(failures, table, global_store_widths[2]);
  NVARCHSIM_CHECK(failures, !store_32.has_raw && !store_64.has_raw && !store_128.has_raw);
  NVARCHSIM_CHECK(failures, store_64.war - store_32.war == 2);
  NVARCHSIM_CHECK(failures, store_128.war - store_32.war == 6);

  // Fact 3. Shared memory releases WAR at 9 for both register types and all
  // three widths, unlike global. This is the table's evidence that shared
  // address calculation happens in the SM-shared structures, which is where
  // this hierarchy places it.
  const char* const shared_loads[6] = {"shared.load.32.uniform",  "shared.load.64.uniform",
                                       "shared.load.128.uniform", "shared.load.32.regular",
                                       "shared.load.64.regular",  "shared.load.128.regular"};
  for (int i = 0; i < 6; ++i) {
    const LatencyRow shared = row_of(failures, table, shared_loads[i]);
    NVARCHSIM_CHECK_MSG(failures, shared.war == 9, shared_loads[i]);
  }

  // Fact 4. LDGSTS releases WAR and RAW at the same pair for every granularity,
  // because neither release is a register file event. Only the 32-bit raw is
  // directly measured on Ada; the wider rows retain the same MVP value as an
  // explicit assumption.
  const char* const async_copies[3] = {"global.async_copy.32.regular",
                                       "global.async_copy.64.regular",
                                       "global.async_copy.128.regular"};
  for (int i = 0; i < 3; ++i) {
    const LatencyRow copy = row_of(failures, table, async_copies[i]);
    NVARCHSIM_CHECK_MSG(failures, copy.war == 13, async_copies[i]);
    NVARCHSIM_CHECK_MSG(failures, copy.has_raw && copy.raw == 53, async_copies[i]);
    const ProvenanceTag expected = i == 0 ? ProvenanceTag::kAdaMeasured
                                          : ProvenanceTag::kAssumed;
    NVARCHSIM_CHECK_MSG(failures, copy.provenance == expected, async_copies[i]);
  }
  const char* const uniform_async_copies[3] = {
      "global.async_copy.32.uniform", "global.async_copy.64.uniform",
      "global.async_copy.128.uniform"};
  for (const char* key : uniform_async_copies) {
    LatencyRow row;
    NVARCHSIM_CHECK_MSG(failures, table.row(key, &row).is_ok(), key);
    NVARCHSIM_CHECK(failures, row.war == 13 && row.raw == 53);
    NVARCHSIM_CHECK(
        failures,
        row.provenance == nvarchsim::support::ProvenanceTag::kAssumed);
  }

  // The four rows the paper could not measure carry paper-quoted and nothing
  // else does. spec-04 section 13 names them among the five inherited estimates
  // that plan-l4-validation must re-measure on 4090d, and this is what makes
  // that list checkable against the shipped file rather than against a memory of
  // it.
  const std::vector<std::string> keys = table.row_keys();
  std::vector<std::string> estimates;
  for (std::vector<std::string>::const_iterator it = keys.begin(); it != keys.end(); ++it) {
    LatencyRow row;
    if (table.row(*it, &row).is_ok() && row.provenance == ProvenanceTag::kPaperQuoted) {
      estimates.push_back(*it);
    }
  }
  NVARCHSIM_CHECK(failures, estimates.size() == 4);
  if (estimates.size() == 4) {
    NVARCHSIM_CHECK(failures, estimates[0] == "global.store.128.uniform");
    NVARCHSIM_CHECK(failures, estimates[1] == "global.store.64.uniform");
    NVARCHSIM_CHECK(failures, estimates[2] == "shared.store.128.uniform");
    NVARCHSIM_CHECK(failures, estimates[3] == "shared.store.64.uniform");
  }

  // The lookup mappings, which are decisions taken in the model rather than in
  // the table. Local and generic accesses read the global rows; a sub-word
  // access reads the 32-bit row; a space or a kind the table does not measure
  // is refused rather than served from a neighbouring row.
  LatencyRow through_lookup;
  const Status local = table.lookup(MemorySpace::Local, AccessKind::Load, 2,
                                    AddressRegisterKind::Regular, &through_lookup);
  NVARCHSIM_CHECK(failures, local.is_ok() && through_lookup.raw == global_32_regular.raw);
  const Status generic = table.lookup(MemorySpace::Generic, AccessKind::Load, 2,
                                      AddressRegisterKind::Regular, &through_lookup);
  NVARCHSIM_CHECK(failures, generic.is_ok() && through_lookup.raw == global_32_regular.raw);
  const Status byte = table.lookup(MemorySpace::Global, AccessKind::Load, 0,
                                   AddressRegisterKind::Regular, &through_lookup);
  NVARCHSIM_CHECK(failures, byte.is_ok() && through_lookup.raw == global_32_regular.raw);

  const Status atomic = table.lookup(MemorySpace::Global, AccessKind::Atomic, 2,
                                     AddressRegisterKind::Regular, &through_lookup);
  NVARCHSIM_CHECK(failures,
                  identifier_is(atomic, nvarchsim::support::diagnostic_id::kConfigKeyMissing));
  const Status texture = table.lookup(MemorySpace::Texture, AccessKind::Load, 2,
                                      AddressRegisterKind::Regular, &through_lookup);
  NVARCHSIM_CHECK(failures,
                  identifier_is(texture, nvarchsim::support::diagnostic_id::kConfigKeyMissing));
  const Status too_wide = table.lookup(MemorySpace::Global, AccessKind::Load, 5,
                                       AddressRegisterKind::Regular, &through_lookup);
  NVARCHSIM_CHECK(failures,
                  identifier_is(too_wide, nvarchsim::support::diagnostic_id::kConfigKeyMissing));
}

void check_loader_refusals(Failures& failures, const std::string& scratch) {
  const std::string no_tag = scratch + "/latency-no-provenance.txt";
  write_file(no_tag,
             "memory.latency.global.load.32.regular.war = 11\n"
             "memory.latency.global.load.32.regular.raw = 32\n");
  LatencyTable table;
  const Status missing = load_alone(no_tag, &table);
  NVARCHSIM_CHECK_MSG(failures,
                      identifier_is(missing, nvarchsim::support::diagnostic_id::kConfigKeyMissing),
                      missing.detail());

  // ada-measured loads and is carried. This loader refused it by name for as
  // long as spec-07's microbenchmark had not run; it has run, and
  // docs/validation/measurements-sm89.md is its output on the correlation
  // target, so a re-measured row is retagged in configuration rather than
  // argued with in code.
  const std::string ada = scratch + "/latency-ada-measured.txt";
  write_file(ada,
             "memory.latency.global.load.32.regular.war = 11\n"
             "memory.latency.global.load.32.regular.raw = 32\n"
             "memory.latency.global.load.32.regular.provenance = ada-measured\n");
  const Status claimed = load_alone(ada, &table);
  NVARCHSIM_CHECK_MSG(failures, claimed.is_ok(), claimed.detail());
  const LatencyRow claimed_row = row_of(failures, table, "global.load.32.regular");
  NVARCHSIM_CHECK(failures, claimed_row.provenance == ProvenanceTag::kAdaMeasured);

  // A tag outside the closed set, refused by the one thing that holds the set.
  const std::string invented = scratch + "/latency-invented-tag.txt";
  write_file(invented,
             "memory.latency.global.load.32.regular.war = 11\n"
             "memory.latency.global.load.32.regular.provenance = plausible\n");
  const Status unknown_tag = load_alone(invented, &table);
  NVARCHSIM_CHECK_MSG(
      failures,
      identifier_is(unknown_tag, nvarchsim::support::diagnostic_id::kProvenanceTagUnknown),
      unknown_tag.detail());

  const std::string misspelt = scratch + "/latency-misspelt-key.txt";
  write_file(misspelt,
             "memory.latency.globl.load.32.regular.war = 11\n"
             "memory.latency.globl.load.32.regular.provenance = ampere-measured\n");
  const Status bad_key = load_alone(misspelt, &table);
  NVARCHSIM_CHECK_MSG(
      failures, identifier_is(bad_key, nvarchsim::support::diagnostic_id::kConfigTypeMismatch),
      bad_key.detail());

  const std::string no_war = scratch + "/latency-no-war.txt";
  write_file(no_war,
             "memory.latency.global.load.32.regular.raw = 32\n"
             "memory.latency.global.load.32.regular.provenance = ampere-measured\n");
  const Status missing_war = load_alone(no_war, &table);
  NVARCHSIM_CHECK_MSG(
      failures, identifier_is(missing_war, nvarchsim::support::diagnostic_id::kConfigKeyMissing),
      missing_war.detail());

  const std::string target_overlay = scratch + "/latency-sm120-overlay.txt";
  write_file(target_overlay,
             "target.compute_capability = 120\n"
             "memory.latency.global.load.32.regular.war = 11\n"
             "memory.latency.global.load.32.regular.raw = 32\n"
             "memory.latency.global.load.32.regular.provenance = ada-measured\n"
             "memory.latency.sm120.global.load.32.regular.war = 17\n"
             "memory.latency.sm120.global.load.32.regular.raw = 41\n"
             "memory.latency.sm120.global.load.32.regular.provenance = assumed\n");
  const Status overlaid = load_alone(target_overlay, &table);
  NVARCHSIM_CHECK_MSG(failures, overlaid.is_ok(), overlaid.detail());
  if (overlaid.is_ok()) {
    const LatencyRow selected = row_of(failures, table, "global.load.32.regular");
    NVARCHSIM_CHECK(failures, selected.war == 17 && selected.raw == 41);
    NVARCHSIM_CHECK(failures, selected.provenance == ProvenanceTag::kAssumed);
  }

  const std::string malformed_unselected =
      scratch + "/latency-malformed-unselected.txt";
  write_file(malformed_unselected,
             "target.compute_capability = 120\n"
             "memory.latency.global.load.32.regular.war = 11\n"
             "memory.latency.global.load.32.regular.provenance = assumed\n"
             "memory.latency.sm89.global.load.99.regular.war = 17\n");
  const Status malformed_other = load_alone(malformed_unselected, &table);
  NVARCHSIM_CHECK_MSG(
      failures,
      identifier_is(malformed_other,
                    nvarchsim::support::diagnostic_id::kConfigTypeMismatch),
      malformed_other.detail());

  const std::string overlay_without_provenance =
      scratch + "/latency-overlay-without-provenance.txt";
  write_file(overlay_without_provenance,
             "target.compute_capability = 120\n"
             "memory.latency.global.load.32.regular.war = 11\n"
             "memory.latency.global.load.32.regular.provenance = ada-measured\n"
             "memory.latency.sm120.global.load.32.regular.war = 17\n");
  const Status missing_overlay_tag = load_alone(overlay_without_provenance, &table);
  NVARCHSIM_CHECK_MSG(
      failures,
      identifier_is(missing_overlay_tag,
                    nvarchsim::support::diagnostic_id::kConfigKeyMissing),
      missing_overlay_tag.detail());
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) {
    std::fprintf(stderr, "usage: %s <config/memory_latency.txt> <scratch-directory>\n", argv[0]);
    return 2;
  }

  Failures failures;
  check_shipped_table(failures, argv[1]);
  check_loader_refusals(failures, argv[2]);
  return failures.report("model-memory-latency");
}
