#include "validate/bench_manifest.h"

#include <algorithm>
#include <filesystem>
#include <sstream>

#include "support/config_tree.h"
#include "support/diagnostic.h"

namespace nvarchsim {
namespace validate {
namespace {

std::string trim(const std::string& text) {
  std::string::size_type first = 0;
  while (first < text.size() && (text[first] == ' ' || text[first] == '\t')) {
    ++first;
  }
  std::string::size_type last = text.size();
  while (last > first && (text[last - 1] == ' ' || text[last - 1] == '\t')) {
    --last;
  }
  return text.substr(first, last - first);
}

std::vector<std::string> split_commas(const std::string& text) {
  std::vector<std::string> parts;
  std::string::size_type start = 0;
  while (start <= text.size()) {
    const std::string::size_type comma = text.find(',', start);
    const std::string piece =
        trim(text.substr(start, comma == std::string::npos ? std::string::npos : comma - start));
    if (!piece.empty()) {
      parts.push_back(piece);
    }
    if (comma == std::string::npos) {
      break;
    }
    start = comma + 1;
  }
  return parts;
}

support::Status located(const std::string& path, const std::string& key,
                        const support::Status& failure) {
  std::ostringstream detail;
  detail << path << ": " << key << ": " << failure.detail();
  return support::Status::error(failure.identifier(), detail.str());
}

support::Status domain(const std::string& path, const std::string& key, const std::string& value,
                       const std::string& allowed) {
  std::ostringstream detail;
  detail << path << ": " << key << " is \"" << value << "\", which is not one of " << allowed;
  return support::Status::error(support::diagnostic_id::kParameterDomain, detail.str());
}

support::Status read_string(const support::ConfigTree& tree, const std::string& path,
                            const std::string& key, std::string* out) {
  const support::Status read = tree.get_str(key, out);
  if (!read.is_ok()) {
    return located(path, key, read);
  }
  return support::Status::ok();
}

support::Status read_unsigned(const support::ConfigTree& tree, const std::string& path,
                              const std::string& key, unsigned* out) {
  std::uint64_t value = 0;
  const support::Status read = tree.get_u64(key, &value);
  if (!read.is_ok()) {
    return located(path, key, read);
  }
  *out = static_cast<unsigned>(value);
  return support::Status::ok();
}

// The architecture component of "launch.point.<symbol>.<arch>.instructions".
// Returns false for every other key under the point.
bool architecture_of_instruction_key(const std::string& key, const std::string& point_prefix,
                                     std::string* architecture) {
  const std::string suffix = ".instructions";
  if (key.size() <= point_prefix.size() + suffix.size()) {
    return false;
  }
  if (key.compare(0, point_prefix.size(), point_prefix) != 0) {
    return false;
  }
  if (key.compare(key.size() - suffix.size(), suffix.size(), suffix) != 0) {
    return false;
  }
  const std::string middle =
      key.substr(point_prefix.size(), key.size() - point_prefix.size() - suffix.size());
  if (middle.empty() || middle.find('.') != std::string::npos) {
    return false;  // a deeper key, not an architecture
  }
  *architecture = middle;
  return true;
}

}  // namespace

support::Status BenchPointManifest::region_instruction_count(const std::string& architecture,
                                                             std::size_t* out) const {
  for (std::size_t i = 0; i < architectures.size(); ++i) {
    if (architectures[i] == architecture) {
      *out = region_instructions[i];
      return support::Status::ok();
    }
  }
  std::ostringstream detail;
  detail << symbol << " records no region instruction count for " << architecture
         << "; a row runs on an architecture it has recorded a region for and on no other";
  return support::Status::error(support::diagnostic_id::kConfigKeyMissing, detail.str());
}

support::Status BenchPointManifest::expected_quoted(const std::string& architecture,
                                                    const std::string& key,
                                                    support::QuotedValue* out) const {
  for (std::size_t i = 0; i < architectures.size() && i < expected.size(); ++i) {
    if (architectures[i] != architecture) {
      continue;
    }
    std::ostringstream value;
    value << expected[i];
    const std::string bound = expected_bound[i] == "none" ? std::string() : expected_bound[i];
    return support::QuotedValue::make(key, value.str(), expected_tag[i], bound, out);
  }
  std::ostringstream detail;
  detail << symbol << " declares no expected value for " << architecture;
  return support::Status::error(support::diagnostic_id::kConfigKeyMissing, detail.str());
}

const BenchPointManifest* BenchManifest::point(const std::string& symbol) const {
  for (std::size_t i = 0; i < points.size(); ++i) {
    if (points[i].symbol == symbol) {
      return &points[i];
    }
  }
  return nullptr;
}

support::Status load_bench_manifest(const std::string& path, BenchManifest* out) {
  support::ConfigTree tree;
  std::vector<std::string> paths;
  paths.push_back(path);
  const support::Status loaded = support::load_config(paths, &tree);
  if (!loaded.is_ok()) {
    return loaded;
  }

  BenchManifest manifest;
  manifest.path = path;

  support::Status step = read_string(tree, path, "row.name", &manifest.name);
  if (!step.is_ok()) {
    return step;
  }
  step = read_string(tree, path, "row.entry", &manifest.entry);
  if (!step.is_ok()) {
    return step;
  }
  step = read_string(tree, path, "row.mechanism", &manifest.mechanism);
  if (!step.is_ok()) {
    return step;
  }
  step = read_string(tree, path, "row.spec", &manifest.spec);
  if (!step.is_ok()) {
    return step;
  }
  step = read_string(tree, path, "row.unit", &manifest.unit);
  if (!step.is_ok()) {
    return step;
  }
  step = read_string(tree, path, "row.expected.source", &manifest.expected_source);
  if (!step.is_ok()) {
    return step;
  }

  std::string word;
  step = read_string(tree, path, "row.expected.kind", &word);
  if (!step.is_ok()) {
    return step;
  }
  if (word == "declared") {
    manifest.expected_kind = ExpectedValueKind::kDeclared;
  } else if (word == "region-sass-stall-counts") {
    manifest.expected_kind = ExpectedValueKind::kRegionSassStallCounts;
  } else {
    return domain(path, "row.expected.kind", word, "declared, region-sass-stall-counts");
  }

  step = read_string(tree, path, "residency.reservation", &word);
  if (!step.is_ok()) {
    return step;
  }
  if (word == "exclusive") {
    manifest.reservation = SharedMemoryReservation::kExclusive;
  } else if (word == "none") {
    manifest.reservation = SharedMemoryReservation::kNone;
  } else {
    return domain(path, "residency.reservation", word, "exclusive, none");
  }

  step = read_string(tree, path, "residency.expect", &word);
  if (!step.is_ok()) {
    return step;
  }
  if (word == "one-cta") {
    manifest.residency = ResidencyExpectation::kOneCta;
  } else if (word == "co-resident") {
    manifest.residency = ResidencyExpectation::kCoResident;
  } else {
    return domain(path, "residency.expect", word, "one-cta, co-resident");
  }
  if (manifest.residency == ResidencyExpectation::kCoResident) {
    // The key must be there and support::load_config already refuses a key with
    // no value, so requiring the key is requiring the sentence.
    step = read_string(tree, path, "residency.exception", &manifest.residency_exception);
    if (!step.is_ok()) {
      return step;
    }
  }

  step = read_unsigned(tree, path, "launch.blocks_per_sm", &manifest.blocks_per_sm);
  if (!step.is_ok()) {
    return step;
  }
  if (manifest.blocks_per_sm < 2) {
    // Zero launches nothing. One launches one CTA per SM, which makes the
    // residency assertion vacuous in both directions: an observed peak of one
    // then follows from the launch configuration rather than from the shared
    // memory reservation, and spec-07 section 11 commits that occupancy is
    // asserted at run time and never inferred from the launch parameters.
    std::ostringstream detail;
    detail << path << ": launch.blocks_per_sm is " << manifest.blocks_per_sm
           << "; at fewer than two CTAs per SM the residency the kernel observes is the one the "
              "launch imposed, and the reservation is never put to the test";
    return support::Status::error(support::diagnostic_id::kParameterDomain, detail.str());
  }

  std::string point_list;
  step = read_string(tree, path, "launch.points", &point_list);
  if (!step.is_ok()) {
    return step;
  }
  const std::vector<std::string> symbols = split_commas(point_list);
  if (symbols.empty()) {
    std::ostringstream detail;
    detail << path << ": launch.points names no kernel";
    return support::Status::error(support::diagnostic_id::kParameterDomain, detail.str());
  }

  for (std::size_t i = 0; i < symbols.size(); ++i) {
    BenchPointManifest point;
    point.symbol = symbols[i];
    const std::string base = "launch.point." + point.symbol;
    step = read_unsigned(tree, path, base + ".threads", &point.threads);
    if (!step.is_ok()) {
      return step;
    }
    if (point.threads == 0 || point.threads % 32u != 0) {
      std::ostringstream detail;
      detail << path << ": " << base << ".threads is " << point.threads
             << ", which is not a positive multiple of a warp";
      return support::Status::error(support::diagnostic_id::kParameterDomain, detail.str());
    }
    step = read_string(tree, path, base + ".label", &point.label);
    if (!step.is_ok()) {
      return step;
    }

    const std::string point_prefix = base + ".";
    const std::vector<std::string> keys = tree.keys_under(base);
    for (std::size_t k = 0; k < keys.size(); ++k) {
      std::string architecture;
      if (!architecture_of_instruction_key(keys[k], point_prefix, &architecture)) {
        continue;
      }
      std::uint64_t count = 0;
      const support::Status read = tree.get_u64(keys[k], &count);
      if (!read.is_ok()) {
        return located(path, keys[k], read);
      }
      point.architectures.push_back(architecture);
      point.region_instructions.push_back(static_cast<std::size_t>(count));
    }
    if (point.architectures.empty()) {
      std::ostringstream detail;
      detail << path << ": " << base
             << " records no <architecture>.instructions, so there is no architecture this point "
                "may run on";
      return support::Status::error(support::diagnostic_id::kConfigKeyMissing, detail.str());
    }

    if (manifest.expected_kind == ExpectedValueKind::kDeclared) {
      for (std::size_t a = 0; a < point.architectures.size(); ++a) {
        const std::string key = point_prefix + point.architectures[a] + ".expected";
        double value = 0.0;
        const support::Status read = tree.get_f64(key, &value);
        if (!read.is_ok()) {
          return located(path, key, read);
        }
        // The same rule as any other parameter: the tag lives at the value key
        // with `.provenance` after it, a missing tag is a load error, and a
        // sass-derived value quoted with a bound is refused here rather than at
        // the point the report is written.
        support::ProvenanceTag tag = support::ProvenanceTag::kAssumed;
        const support::Status tagged = support::provenance_of(tree, key, &tag);
        if (!tagged.is_ok()) {
          return located(path, key, tagged);
        }
        std::string bound;
        const support::Status bounded = read_string(tree, path, key + ".bound", &bound);
        if (!bounded.is_ok()) {
          return bounded;
        }
        support::QuotedValue quotable;
        const support::Status quoted = support::QuotedValue::make(
            key, "expected", tag, bound == "none" ? std::string() : bound, &quotable);
        if (!quoted.is_ok()) {
          return located(path, key + ".bound", quoted);
        }
        point.expected.push_back(value);
        point.expected_tag.push_back(tag);
        point.expected_bound.push_back(bound);
      }
    } else {
      // The other direction: a row whose expected value is computed must not
      // also carry one, because two expected values with no rule for choosing
      // between them is how a row starts reporting against whichever agrees.
      for (std::size_t a = 0; a < point.architectures.size(); ++a) {
        const std::string key = point_prefix + point.architectures[a] + ".expected";
        double value = 0.0;
        if (tree.get_f64(key, &value).is_ok()) {
          std::ostringstream detail;
          detail << path << ": row.expected.kind is region-sass-stall-counts and " << key
                 << " also states one";
          return support::Status::error(support::diagnostic_id::kParameterDomain, detail.str());
        }
      }
    }
    manifest.points.push_back(point);
  }

  *out = manifest;
  return support::Status::ok();
}

support::Status load_bench_manifests(const std::string& directory,
                                     std::vector<BenchManifest>* out) {
  std::error_code failure;
  if (!std::filesystem::is_directory(directory, failure)) {
    std::ostringstream detail;
    detail << directory << " is not a directory of row manifests";
    return support::Status::error(support::diagnostic_id::kFileUnreadable, detail.str());
  }
  std::vector<std::string> paths;
  for (const std::filesystem::directory_entry& entry :
       std::filesystem::directory_iterator(directory, failure)) {
    if (entry.path().extension() == ".manifest") {
      paths.push_back(entry.path().string());
    }
  }
  if (failure) {
    std::ostringstream detail;
    detail << directory << " could not be read: " << failure.message();
    return support::Status::error(support::diagnostic_id::kFileUnreadable, detail.str());
  }
  std::sort(paths.begin(), paths.end());

  std::vector<BenchManifest> manifests;
  for (std::size_t i = 0; i < paths.size(); ++i) {
    BenchManifest manifest;
    const support::Status loaded = load_bench_manifest(paths[i], &manifest);
    if (!loaded.is_ok()) {
      return loaded;
    }
    for (std::size_t j = 0; j < manifests.size(); ++j) {
      if (manifests[j].name == manifest.name) {
        std::ostringstream detail;
        detail << manifests[j].path << " and " << manifest.path << " both call themselves \""
               << manifest.name << "\"";
        return support::Status::error(support::diagnostic_id::kConfigDuplicateKey, detail.str());
      }
    }
    manifests.push_back(manifest);
  }
  *out = manifests;
  return support::Status::ok();
}

support::Status check_residency(const BenchManifest& manifest, const std::string& symbol,
                                unsigned observed) {
  if (manifest.residency == ResidencyExpectation::kOneCta) {
    if (observed == 1) {
      return support::Status::ok();
    }
    std::ostringstream detail;
    detail << symbol << " observed " << observed
           << " CTAs resident on one SM at once; the row requires exactly one, and DR-0006's "
              "ground-truth condition does not hold for any other count";
    return support::Status::error(support::diagnostic_id::kResidencyViolation, detail.str());
  }
  if (observed >= 2) {
    return support::Status::ok();
  }
  std::ostringstream detail;
  detail << symbol << " observed " << observed
         << " CTA resident on one SM; this row declares the co-residency exception (\""
         << manifest.residency_exception
         << "\") and measures nothing with a producer and a consumer that are not co-resident";
  return support::Status::error(support::diagnostic_id::kResidencyViolation, detail.str());
}

}  // namespace validate
}  // namespace nvarchsim
