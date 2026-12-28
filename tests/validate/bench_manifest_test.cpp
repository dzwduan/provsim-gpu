// Subject: the row contract of include/validate/bench_manifest.h, and spec-07
// section 11's two residency rows.
//
// Two things are checked here and they are checked against different inputs.
//
// The contract, against the rows this project ships. microbench/rows is the
// directory the harness reads, so a row added there without the spec section
// that owns it, without a recorded region instruction count for an architecture
// it can run on, or with an expected value carrying no provenance tag fails
// here on the host that has no GPU, rather than on the GPU host after a build.
// The set of rows will grow -- the acceptance set of the validation plan is
// twenty-two and three exist -- so nothing below counts them; every one of them
// is checked instead.
//
// The residency rules, against manifests written here. spec-07 section 11
// commits both directions and they are not symmetrical:
//
//     residency.expect   observed 1   observed 2   why
//     ----------------   ----------   ----------   ------------------------
//     one-cta            ok           refused      DR-0006's ground-truth
//                                                  condition is one resident
//                                                  CTA, so a second one voids
//                                                  every number from the row
//     co-resident        refused      ok           a producer and a consumer
//                                                  that are not co-resident
//                                                  measure a different
//                                                  quantity than the row
//                                                  claims
//
// and the exception is a field a row writes down. A manifest that asks for
// co-residency without the sentence saying why does not load, which is what
// "declared, not silent" means: no row becomes the exception by leaving a field
// out.

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "check.h"
#include "support/diagnostic.h"
#include "support/parameter_provenance.h"
#include "validate/bench_manifest.h"

using nvarchsim::support::ProvenanceTag;
using nvarchsim::support::QuotedValue;
using nvarchsim::support::Status;
using nvarchsim::support::provenance_tag_name;
using nvarchsim::test::Failures;
using nvarchsim::validate::BenchManifest;
using nvarchsim::validate::BenchPointManifest;
using nvarchsim::validate::ExpectedValueKind;
using nvarchsim::validate::ResidencyExpectation;
using nvarchsim::validate::check_residency;
using nvarchsim::validate::load_bench_manifest;
using nvarchsim::validate::load_bench_manifests;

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

// A manifest with every required key, which the cases below then remove one key
// from or change one key of. Written as one string so that what a case alters is
// visible as the difference between it and this.
std::string complete_manifest(const std::string& residency_lines) {
  return std::string(
             "row.name = fixture row\n"
             "row.entry = fixture\n"
             "row.mechanism = a fixture, isolating nothing\n"
             "row.spec = spec-07 section 11\n"
             "row.unit = cycles per fixture\n"
             "row.expected.kind = declared\n"
             "row.expected.source = this test\n") +
         residency_lines +
         "launch.blocks_per_sm = 2\n"
         "launch.points = fixture_point\n"
         "launch.point.fixture_point.threads = 32\n"
         "launch.point.fixture_point.label = the only point\n"
         "launch.point.fixture_point.sm_89.instructions = 12\n"
         "launch.point.fixture_point.sm_89.expected = 4\n"
         "launch.point.fixture_point.sm_89.expected.provenance = ada-measured\n"
         "launch.point.fixture_point.sm_89.expected.bound = spread 0.01\n";
}

const char* kOneCta = "residency.reservation = exclusive\nresidency.expect = one-cta\n";
const char* kCoResident =
    "residency.reservation = none\nresidency.expect = co-resident\n"
    "residency.exception = the consumer needs a producer resident beside it\n";

// A manifest built in memory, for the residency table alone: check_residency
// reads the expectation, the exception sentence and the symbol, and nothing that
// a file would supply.
BenchManifest residency_manifest(ResidencyExpectation expectation) {
  BenchManifest manifest;
  manifest.path = "<built here>";
  manifest.name = "fixture row";
  manifest.residency = expectation;
  if (expectation == ResidencyExpectation::kCoResident) {
    manifest.residency_exception = "the consumer needs a producer resident beside it";
  }
  return manifest;
}

void check_shipped_row(Failures& failures, const BenchManifest& manifest) {
  const std::string where = manifest.path + ": ";
  NVARCHSIM_CHECK_MSG(failures, !manifest.name.empty(), where + "row.name");
  NVARCHSIM_CHECK_MSG(failures, !manifest.entry.empty(), where + "row.entry");
  NVARCHSIM_CHECK_MSG(failures, !manifest.mechanism.empty(), where + "row.mechanism");
  NVARCHSIM_CHECK_MSG(failures, !manifest.unit.empty(), where + "row.unit");
  NVARCHSIM_CHECK_MSG(failures, !manifest.expected_source.empty(), where + "row.expected.source");
  // A row whose mechanism no spec section owns is not a row of this set.
  NVARCHSIM_CHECK_MSG(failures, manifest.spec.find("spec-") != std::string::npos,
                      where + "row.spec is \"" + manifest.spec + "\"");
  NVARCHSIM_CHECK_MSG(failures, manifest.blocks_per_sm >= 2, where + "launch.blocks_per_sm");
  NVARCHSIM_CHECK_MSG(failures,
                      (manifest.residency == ResidencyExpectation::kCoResident) ==
                          !manifest.residency_exception.empty(),
                      where + "residency.exception is stated exactly when it is claimed");
  NVARCHSIM_CHECK_MSG(failures, !manifest.points.empty(), where + "launch.points");

  for (std::size_t i = 0; i < manifest.points.size(); ++i) {
    const BenchPointManifest& point = manifest.points[i];
    const std::string at = where + point.symbol + ": ";
    NVARCHSIM_CHECK_MSG(failures, !point.label.empty(), at + "label");
    NVARCHSIM_CHECK_MSG(failures, point.threads % 32u == 0 && point.threads > 0, at + "threads");
    NVARCHSIM_CHECK_MSG(failures, !point.architectures.empty(), at + "architectures");
    NVARCHSIM_CHECK_MSG(failures, manifest.point(point.symbol) == &point, at + "lookup by symbol");

    for (std::size_t a = 0; a < point.architectures.size(); ++a) {
      const std::string& architecture = point.architectures[a];
      std::size_t instructions = 0;
      const Status counted = point.region_instruction_count(architecture, &instructions);
      NVARCHSIM_CHECK_MSG(failures, counted.is_ok(), counted.detail());
      NVARCHSIM_CHECK_MSG(failures, instructions > 0, at + architecture + ": no instructions");

      QuotedValue quoted;
      const Status expected = point.expected_quoted(architecture, "expected", &quoted);
      if (manifest.expected_kind == ExpectedValueKind::kDeclared) {
        // The value cannot be reached without its tag: the accessor that yields
        // a printable line yields the tag with it.
        NVARCHSIM_CHECK_MSG(failures, expected.is_ok(), expected.detail());
        if (expected.is_ok()) {
          NVARCHSIM_CHECK_MSG(
              failures,
              quoted.text().find(provenance_tag_name(quoted.tag())) != std::string::npos,
              quoted.text());
        }
      } else {
        // A computed expected value is not also declared, so there is nothing
        // here to quote and asking for one fails rather than returning a zero.
        NVARCHSIM_CHECK_MSG(failures, !expected.is_ok(),
                            at + architecture + ": a region-sass-stall-counts row also quoted a "
                                                "declared expected value");
      }
    }

    // An architecture the row records nothing for is a refusal, not a default.
    std::size_t absent = 0;
    NVARCHSIM_CHECK(failures, !point.region_instruction_count("sm_50", &absent).is_ok());
    QuotedValue unused;
    NVARCHSIM_CHECK(failures, !point.expected_quoted("sm_50", "expected", &unused).is_ok());
  }
}

}  // namespace

int main(int argc, char** argv) {
  Failures failures;
  if (argc != 3) {
    std::fprintf(stderr, "usage: %s <microbench/rows> <scratch-dir>\n", argv[0]);
    return 2;
  }
  const std::string rows(argv[1]);
  const std::string scratch(argv[2]);

  // The rows this project ships, against the contract the header states.
  std::vector<BenchManifest> manifests;
  const Status loaded = load_bench_manifests(rows, &manifests);
  NVARCHSIM_CHECK_MSG(failures, loaded.is_ok(), loaded.detail());
  NVARCHSIM_CHECK_MSG(failures, !manifests.empty(),
                      rows + " holds no row manifests, so the harness has nothing to run");
  for (std::size_t i = 0; i < manifests.size(); ++i) {
    check_shipped_row(failures, manifests[i]);
  }

  // The residency table, both directions.
  const BenchManifest one_cta = residency_manifest(ResidencyExpectation::kOneCta);
  const BenchManifest co_resident = residency_manifest(ResidencyExpectation::kCoResident);
  NVARCHSIM_CHECK(failures, check_residency(one_cta, "point", 1).is_ok());
  NVARCHSIM_CHECK(failures, has_identifier(check_residency(one_cta, "point", 2),
                                           nvarchsim::support::diagnostic_id::kResidencyViolation));
  NVARCHSIM_CHECK(failures, has_identifier(check_residency(one_cta, "point", 0),
                                           nvarchsim::support::diagnostic_id::kResidencyViolation));
  NVARCHSIM_CHECK(failures, check_residency(co_resident, "point", 2).is_ok());
  NVARCHSIM_CHECK(failures, check_residency(co_resident, "point", 3).is_ok());
  const Status alone = check_residency(co_resident, "point", 1);
  NVARCHSIM_CHECK(
      failures, has_identifier(alone, nvarchsim::support::diagnostic_id::kResidencyViolation));
  // The failure quotes the row's own sentence, so the reader of a failed
  // co-resident row is told what the row claimed rather than the rule alone.
  NVARCHSIM_CHECK_MSG(failures, alone.detail().find("producer") != std::string::npos,
                      alone.detail());

  // The exception is declared, not silent. Same file twice, once with the
  // sentence and once without it.
  const std::string declared_path = scratch + "/declared.manifest";
  const std::string silent_path = scratch + "/silent.manifest";
  const std::string one_cta_path = scratch + "/one-cta.manifest";
  const bool wrote =
      write_file(declared_path, complete_manifest(kCoResident)) &&
      write_file(silent_path, complete_manifest("residency.reservation = none\n"
                                                "residency.expect = co-resident\n")) &&
      write_file(one_cta_path, complete_manifest(kOneCta));
  NVARCHSIM_CHECK(failures, wrote);
  if (!wrote) {
    return failures.report("validate-bench-manifest");
  }

  BenchManifest fixture;
  const Status declared = load_bench_manifest(declared_path, &fixture);
  NVARCHSIM_CHECK_MSG(failures, declared.is_ok(), declared.detail());
  NVARCHSIM_CHECK(failures, fixture.residency == ResidencyExpectation::kCoResident);
  NVARCHSIM_CHECK(failures, !fixture.residency_exception.empty());

  const Status silent = load_bench_manifest(silent_path, &fixture);
  NVARCHSIM_CHECK_MSG(failures, !silent.is_ok(),
                      "a row claimed the co-residency exception without declaring it");
  NVARCHSIM_CHECK_MSG(failures, silent.detail().find("residency.exception") != std::string::npos,
                      silent.detail());

  // A one-cta row carries no exception sentence, and the expected value it
  // declares comes back with its tag and its bound.
  const Status plain = load_bench_manifest(one_cta_path, &fixture);
  NVARCHSIM_CHECK_MSG(failures, plain.is_ok(), plain.detail());
  if (plain.is_ok()) {
    NVARCHSIM_CHECK(failures, fixture.residency == ResidencyExpectation::kOneCta);
    NVARCHSIM_CHECK(failures, fixture.residency_exception.empty());
    NVARCHSIM_CHECK(failures, fixture.point("fixture_point") != nullptr);
    NVARCHSIM_CHECK(failures, fixture.point("absent_point") == nullptr);
    QuotedValue quoted;
    const Status expected =
        fixture.point("fixture_point")->expected_quoted("sm_89", "fixture.expected", &quoted);
    NVARCHSIM_CHECK_MSG(failures, expected.is_ok(), expected.detail());
    NVARCHSIM_CHECK(failures, quoted.tag() == ProvenanceTag::kAdaMeasured);
    NVARCHSIM_CHECK_MSG(failures, quoted.text().find("ada-measured") != std::string::npos,
                        quoted.text());
    NVARCHSIM_CHECK_MSG(failures, quoted.text().find("spread 0.01") != std::string::npos,
                        quoted.text());
  }

  // No defaults. One required key removed from a complete manifest, one key put
  // outside its domain, and one launch that makes the residency assertion
  // vacuous. Each is a refusal to load rather than a row that runs with a value
  // nobody stated.
  struct Case {
    const char* what;
    std::string text;
    const char* identifier;
  };
  std::string without_spec = complete_manifest(kOneCta);
  const std::string::size_type spec_line = without_spec.find("row.spec = ");
  NVARCHSIM_CHECK(failures, spec_line != std::string::npos);
  without_spec.erase(spec_line, without_spec.find('\n', spec_line) + 1 - spec_line);

  std::string bad_kind = complete_manifest(kOneCta);
  bad_kind.replace(bad_kind.find("row.expected.kind = declared"),
                   std::strlen("row.expected.kind = declared"), "row.expected.kind = guessed");

  std::string one_block = complete_manifest(kOneCta);
  one_block.replace(one_block.find("launch.blocks_per_sm = 2"),
                    std::strlen("launch.blocks_per_sm = 2"), "launch.blocks_per_sm = 1");

  std::string untagged = complete_manifest(kOneCta);
  const std::string::size_type tag_line =
      untagged.find("launch.point.fixture_point.sm_89.expected.provenance");
  NVARCHSIM_CHECK(failures, tag_line != std::string::npos);
  untagged.erase(tag_line, untagged.find('\n', tag_line) + 1 - tag_line);

  const Case cases[] = {
      {"a required key removed", without_spec, nvarchsim::support::diagnostic_id::kConfigKeyMissing},
      {"a key outside its domain", bad_kind, nvarchsim::support::diagnostic_id::kParameterDomain},
      {"one CTA per SM", one_block, nvarchsim::support::diagnostic_id::kParameterDomain},
      {"an expected value with no tag", untagged,
       nvarchsim::support::diagnostic_id::kProvenanceTagMissing},
  };
  for (std::size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
    const std::string path = scratch + "/case-" + std::to_string(i) + ".manifest";
    if (!write_file(path, cases[i].text)) {
      NVARCHSIM_CHECK_MSG(failures, false, std::string("cannot write ") + path);
      continue;
    }
    BenchManifest rejected;
    const Status status = load_bench_manifest(path, &rejected);
    NVARCHSIM_CHECK_MSG(failures, has_identifier(status, cases[i].identifier),
                        std::string(cases[i].what) + ": " +
                            (status.is_ok() ? std::string("loaded") : status.detail()));
    // Every failure names the file it came from, because a row is fixed by
    // editing that file and the harness reads a directory of them.
    NVARCHSIM_CHECK_MSG(failures, status.is_ok() || status.detail().find(path) != std::string::npos,
                        status.detail());
  }

  return failures.report("validate-bench-manifest");
}
