// Subject: spec-07 section 11's provenance-completeness row.
//
// "A parameter without a provenance tag fails at load, against the closed tag
// set of section 3." Two halves, and the second is what makes the first worth
// committing: a check that accepts any tag would pass a file that says
// `estimate`, and a reader who cannot place a tag in the strength order cannot
// act on it.
//
// The subject is the check, over parameter files this test writes into its
// scratch directory. They are written here rather than shipped because what is
// under test is the rule and not any particular file. The shipped files are not
// the subject yet for the other half of the same rule: the eleven keys that
// carried `estimate` now carry a tag inside the set, but config/sm_core.txt
// still tags a minority of its value keys, and a missing tag is a load error by
// the same section. Running this check over the shipped prefixes is what closes
// that, and it is the shape tests/trace already uses for
// config/trace_reader.txt.
//
// The strength order is checked as an order and not as five names, because the
// order is the part a report acts on: ada-measured over ampere-measured is the
// difference between a number measured on the correlation target and one carried
// across an architecture boundary, and a reader who has to consult a table
// elsewhere to learn that will not.

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "check.h"
#include "support/config_tree.h"
#include "support/diagnostic.h"
#include "support/parameter_provenance.h"

using nvarchsim::support::ConfigTree;
using nvarchsim::support::ProvenanceTag;
using nvarchsim::support::QuotedValue;
using nvarchsim::support::Status;
using nvarchsim::support::check_parameter_provenance;
using nvarchsim::support::load_config;
using nvarchsim::support::parse_provenance_tag;
using nvarchsim::support::provenance_key_suffix;
using nvarchsim::support::provenance_of;
using nvarchsim::support::provenance_tag_carries_bound;
using nvarchsim::support::provenance_tag_name;
using nvarchsim::support::provenance_tag_stronger;
using nvarchsim::support::provenance_tags;
using nvarchsim::test::Failures;

namespace {

bool write_file(const std::string& path, const std::string& text) {
  std::FILE* file = std::fopen(path.c_str(), "wb");
  if (file == nullptr) {
    return false;
  }
  const std::size_t written = std::fwrite(text.data(), 1, text.size(), file);
  std::fclose(file);
  return written == text.size();
}

bool has_identifier(const Status& status, const char* identifier) {
  return !status.is_ok() && std::strcmp(status.identifier(), identifier) == 0;
}

Status load_one(const std::string& path, ConfigTree* tree) {
  std::vector<std::string> paths;
  paths.push_back(path);
  return load_config(paths, tree);
}

}  // namespace

int main(int argc, char** argv) {
  Failures failures;
  if (argc != 2) {
    std::fprintf(stderr, "usage: %s <scratch-dir>\n", argv[0]);
    return 2;
  }
  const std::string scratch(argv[1]);
  const std::string complete = scratch + "/provenance-complete.txt";
  const std::string missing = scratch + "/provenance-missing.txt";
  const std::string unknown = scratch + "/provenance-unknown.txt";

  // Every value carries a tag beside it, at the value key with `.provenance`
  // after it. Two of the five tags, so the file is not one tag repeated.
  const bool wrote =
      write_file(complete,
                 "fixture.issue.interval = 8.05\n"
                 "fixture.issue.interval.provenance = ampere-measured\n"
                 "fixture.chain.cadence = 22\n"
                 "fixture.chain.cadence.provenance = sass-derived\n") &&
      // One value, no tag. This is the load error section 3 requires instead of
      // a default.
      write_file(missing, "gap.latency.global = 470\n") &&
      // The tag this repository carried in eleven places before those keys were
      // read against the closed set, and one the set has never held.
      write_file(unknown,
                 "outside.pipe.fma.latency = 4\n"
                 "outside.pipe.fma.latency.provenance = estimate\n");
  NVARCHSIM_CHECK(failures, wrote);
  if (!wrote) {
    return failures.report("support-parameter-provenance");
  }

  ConfigTree tree_complete;
  const Status loaded_complete = load_one(complete, &tree_complete);
  NVARCHSIM_CHECK_MSG(failures, loaded_complete.is_ok(), loaded_complete.detail());
  NVARCHSIM_CHECK_MSG(failures, check_parameter_provenance(tree_complete, "fixture.").is_ok(),
                      check_parameter_provenance(tree_complete, "fixture.").detail());

  // The tag reached through the value key, not through a key the caller spells
  // itself.
  ProvenanceTag tag = ProvenanceTag::kAssumed;
  const Status held = provenance_of(tree_complete, "fixture.issue.interval", &tag);
  NVARCHSIM_CHECK_MSG(failures, held.is_ok(), held.detail());
  NVARCHSIM_CHECK(failures, tag == ProvenanceTag::kAmpereMeasured);
  NVARCHSIM_CHECK(failures, std::string(provenance_key_suffix()) == "provenance");

  ConfigTree tree_missing;
  const Status loaded_missing = load_one(missing, &tree_missing);
  NVARCHSIM_CHECK_MSG(failures, loaded_missing.is_ok(), loaded_missing.detail());
  const Status gap = check_parameter_provenance(tree_missing, "gap.");
  NVARCHSIM_CHECK_MSG(
      failures, has_identifier(gap, nvarchsim::support::diagnostic_id::kProvenanceTagMissing),
      gap.detail());
  // The failure names the key and where the value is, so the tag can be added
  // without searching for it.
  NVARCHSIM_CHECK_MSG(failures, gap.detail().find("gap.latency.global") != std::string::npos,
                      gap.detail());
  NVARCHSIM_CHECK_MSG(failures, gap.detail().find("provenance-missing.txt") != std::string::npos,
                      gap.detail());

  ConfigTree tree_unknown;
  const Status loaded_unknown = load_one(unknown, &tree_unknown);
  NVARCHSIM_CHECK_MSG(failures, loaded_unknown.is_ok(), loaded_unknown.detail());
  const Status outside = check_parameter_provenance(tree_unknown, "outside.");
  NVARCHSIM_CHECK_MSG(
      failures, has_identifier(outside, nvarchsim::support::diagnostic_id::kProvenanceTagUnknown),
      outside.detail());
  NVARCHSIM_CHECK_MSG(failures, outside.detail().find("estimate") != std::string::npos,
                      outside.detail());
  // The whole set is listed, because the reader of this failure is choosing
  // which registered tag their value is.
  const std::vector<ProvenanceTag> all = provenance_tags();
  NVARCHSIM_CHECK(failures, all.size() == 6);
  for (std::size_t i = 0; i < all.size(); ++i) {
    NVARCHSIM_CHECK_MSG(failures,
                        outside.detail().find(provenance_tag_name(all[i])) != std::string::npos,
                        outside.detail());
  }

  // Both kinds at once: one Status, both listed, and the identifier is the
  // missing one because that is the first kind in the documented order.
  ConfigTree tree_both;
  std::vector<std::string> both_paths;
  both_paths.push_back(missing);
  both_paths.push_back(unknown);
  const Status loaded_both = load_config(both_paths, &tree_both);
  NVARCHSIM_CHECK_MSG(failures, loaded_both.is_ok(), loaded_both.detail());
  const Status gap_both = check_parameter_provenance(tree_both, "gap.");
  const Status outside_both = check_parameter_provenance(tree_both, "outside.");
  NVARCHSIM_CHECK(
      failures, has_identifier(gap_both, nvarchsim::support::diagnostic_id::kProvenanceTagMissing));
  NVARCHSIM_CHECK(failures, has_identifier(
                                outside_both,
                                nvarchsim::support::diagnostic_id::kProvenanceTagUnknown));

  // The set, its order, and its round trip. The order is total and strict, and
  // the enumerator values are the order, so this fails if a tag is inserted in
  // the middle without every comparison being revisited.
  for (std::size_t i = 0; i < all.size(); ++i) {
    ProvenanceTag parsed = ProvenanceTag::kAssumed;
    const Status round_trip = parse_provenance_tag(provenance_tag_name(all[i]), &parsed);
    NVARCHSIM_CHECK_MSG(failures, round_trip.is_ok(), round_trip.detail());
    NVARCHSIM_CHECK(failures, parsed == all[i]);
    NVARCHSIM_CHECK(failures, !provenance_tag_stronger(all[i], all[i]));
    for (std::size_t j = i + 1; j < all.size(); ++j) {
      NVARCHSIM_CHECK(failures, provenance_tag_stronger(all[i], all[j]));
      NVARCHSIM_CHECK(failures, !provenance_tag_stronger(all[j], all[i]));
    }
  }
  NVARCHSIM_CHECK(failures, all[0] == ProvenanceTag::kTargetMeasured);
  NVARCHSIM_CHECK(failures, all[5] == ProvenanceTag::kAssumed);

  // DR-0024: sass-derived is the one tag that carries no bound, and quoting a
  // value with both is a refusal rather than a dropped bound.
  for (std::size_t i = 0; i < all.size(); ++i) {
    const bool carries = provenance_tag_carries_bound(all[i]);
    NVARCHSIM_CHECK(failures, carries == (all[i] != ProvenanceTag::kSassDerived));
    QuotedValue quoted;
    const Status bounded =
        QuotedValue::make("fixture.value", "8.05", all[i], "spread 0.001", &quoted);
    if (carries) {
      NVARCHSIM_CHECK_MSG(failures, bounded.is_ok(), bounded.detail());
      NVARCHSIM_CHECK(failures, quoted.text().find("spread 0.001") != std::string::npos);
    } else {
      NVARCHSIM_CHECK_MSG(
          failures,
          has_identifier(bounded, nvarchsim::support::diagnostic_id::kProvenanceBoundConflict),
          bounded.detail());
    }
    // Without a bound every tag quotes, and the tag is in the text either way:
    // the type exists so that a report cannot reach the number without it.
    QuotedValue plain;
    const Status unbounded = QuotedValue::make("fixture.value", "8.05", all[i], "", &plain);
    NVARCHSIM_CHECK_MSG(failures, unbounded.is_ok(), unbounded.detail());
    NVARCHSIM_CHECK_MSG(failures,
                        plain.text().find(provenance_tag_name(all[i])) != std::string::npos,
                        plain.text());
    NVARCHSIM_CHECK_MSG(failures, plain.text().find("8.05") != std::string::npos, plain.text());
  }

  return failures.report("support-parameter-provenance");
}
