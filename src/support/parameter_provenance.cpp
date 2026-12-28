#include "support/parameter_provenance.h"

#include <sstream>

#include "support/diagnostic.h"

namespace nvarchsim {
namespace support {
namespace {

// The set in one place, in strength order, so the enumeration, the parser and
// the printer cannot drift from one another.
struct TagSpelling {
  ProvenanceTag tag;
  const char* name;
};

constexpr TagSpelling kSpellings[] = {
    {ProvenanceTag::kTargetMeasured, "target-measured"},
    {ProvenanceTag::kAdaMeasured, "ada-measured"},
    {ProvenanceTag::kAmpereMeasured, "ampere-measured"},
    {ProvenanceTag::kSassDerived, "sass-derived"},
    {ProvenanceTag::kPaperQuoted, "paper-quoted"},
    {ProvenanceTag::kAssumed, "assumed"},
};

constexpr std::size_t kSpellingCount = sizeof(kSpellings) / sizeof(kSpellings[0]);

std::string closed_set_listing() {
  std::ostringstream out;
  for (std::size_t i = 0; i < kSpellingCount; ++i) {
    if (i != 0) {
      out << ", ";
    }
    out << kSpellings[i].name;
  }
  return out.str();
}

// The last dot-separated component of a key.
std::string last_component(const std::string& key) {
  const std::string::size_type dot = key.rfind('.');
  if (dot == std::string::npos) {
    return key;
  }
  return key.substr(dot + 1);
}

}  // namespace

const char* provenance_tag_name(ProvenanceTag tag) {
  for (std::size_t i = 0; i < kSpellingCount; ++i) {
    if (kSpellings[i].tag == tag) {
      return kSpellings[i].name;
    }
  }
  // Unreachable through the enumeration above, which is exhaustive over the
  // registered values. A cast from outside the set has no spelling.
  return "unregistered";
}

Status parse_provenance_tag(const std::string& text, ProvenanceTag* out) {
  for (std::size_t i = 0; i < kSpellingCount; ++i) {
    if (text == kSpellings[i].name) {
      *out = kSpellings[i].tag;
      return Status::ok();
    }
  }
  std::ostringstream detail;
  detail << "\"" << text << "\" is not one of " << closed_set_listing();
  return Status::error(diagnostic_id::kProvenanceTagUnknown, detail.str());
}

bool provenance_tag_stronger(ProvenanceTag first, ProvenanceTag second) {
  return static_cast<std::uint8_t>(first) < static_cast<std::uint8_t>(second);
}

bool provenance_tag_carries_bound(ProvenanceTag tag) { return tag != ProvenanceTag::kSassDerived; }

std::vector<ProvenanceTag> provenance_tags() {
  std::vector<ProvenanceTag> tags;
  tags.reserve(kSpellingCount);
  for (std::size_t i = 0; i < kSpellingCount; ++i) {
    tags.push_back(kSpellings[i].tag);
  }
  return tags;
}

const char* provenance_key_suffix() { return "provenance"; }

Status QuotedValue::make(const std::string& key, const std::string& value, ProvenanceTag tag,
                         const std::string& bound, QuotedValue* out) {
  if (!bound.empty() && !provenance_tag_carries_bound(tag)) {
    std::ostringstream detail;
    detail << key << " is " << provenance_tag_name(tag) << " and is quoted with bound \"" << bound
           << "\"; that tag records a schedule the compiler was built around, not one the "
              "hardware was observed to sustain, so it carries no bound at all";
    return Status::error(diagnostic_id::kProvenanceBoundConflict, detail.str());
  }
  out->key_ = key;
  out->value_ = value;
  out->bound_ = bound;
  out->tag_ = tag;
  return Status::ok();
}

const std::string& QuotedValue::key() const { return key_; }
const std::string& QuotedValue::value() const { return value_; }
ProvenanceTag QuotedValue::tag() const { return tag_; }
const std::string& QuotedValue::bound() const { return bound_; }

std::string QuotedValue::text() const {
  std::ostringstream out;
  out << key_ << " = " << value_;
  if (!bound_.empty()) {
    out << ", bound " << bound_;
  }
  out << " [" << provenance_tag_name(tag_) << "]";
  return out.str();
}

Status provenance_of(const ConfigTree& tree, const std::string& value_key, ProvenanceTag* out) {
  const std::string tag_key = value_key + "." + provenance_key_suffix();
  std::string text;
  const Status read = tree.get_str(tag_key, &text);
  if (!read.is_ok()) {
    std::ostringstream detail;
    detail << value_key << " has no " << tag_key;
    std::string path;
    std::size_t line = 0;
    if (tree.origin_of(value_key, &path, &line).is_ok()) {
      detail << "; the value is at " << path << ":" << line;
    }
    return Status::error(diagnostic_id::kProvenanceTagMissing, detail.str());
  }
  ProvenanceTag tag = ProvenanceTag::kAssumed;
  const Status parsed = parse_provenance_tag(text, &tag);
  if (!parsed.is_ok()) {
    std::ostringstream detail;
    detail << tag_key << ": " << parsed.detail();
    std::string path;
    std::size_t line = 0;
    if (tree.origin_of(tag_key, &path, &line).is_ok()) {
      detail << " (" << path << ":" << line << ")";
    }
    return Status::error(diagnostic_id::kProvenanceTagUnknown, detail.str());
  }
  *out = tag;
  return Status::ok();
}

namespace {

// The body both forms share. `subject` completes the sentence "N parameter(s)
// <subject> cannot be quoted with their provenance", so that the caller reading
// the failure knows which set was checked.
Status check_keys(const ConfigTree& tree, const std::vector<std::string>& keys,
                  const std::string& subject) {
  std::vector<std::string> missing;
  std::vector<std::string> unknown;
  for (std::size_t i = 0; i < keys.size(); ++i) {
    if (last_component(keys[i]) == provenance_key_suffix()) {
      continue;  // this key is a tag; it is checked as part of its value's key
    }
    ProvenanceTag tag = ProvenanceTag::kAssumed;
    const Status held = provenance_of(tree, keys[i], &tag);
    if (held.is_ok()) {
      continue;
    }
    if (held.identifier() == diagnostic_id::kProvenanceTagMissing) {
      missing.push_back(held.detail());
    } else {
      unknown.push_back(held.detail());
    }
  }
  if (missing.empty() && unknown.empty()) {
    return Status::ok();
  }
  std::ostringstream detail;
  detail << missing.size() + unknown.size() << " parameter(s) " << subject
         << " cannot be quoted with their provenance";
  for (std::size_t i = 0; i < missing.size(); ++i) {
    detail << "\n  no tag: " << missing[i];
  }
  for (std::size_t i = 0; i < unknown.size(); ++i) {
    detail << "\n  tag outside the closed set: " << unknown[i];
  }
  const char* identifier = missing.empty() ? diagnostic_id::kProvenanceTagUnknown
                                           : diagnostic_id::kProvenanceTagMissing;
  return Status::error(identifier, detail.str());
}

}  // namespace

Status check_parameter_provenance(const ConfigTree& tree, const std::string& prefix) {
  return check_keys(tree, tree.keys_under(prefix), "under \"" + prefix + "\"");
}

Status check_parameter_provenance(const ConfigTree& tree, const std::vector<std::string>& keys) {
  return check_keys(tree, keys, "read as figures about the hardware");
}

namespace {

// The keys that are not hardware parameters, each with the reason it holds no
// tag. A prefix entry, spelled with its trailing dot, covers a whole branch;
// the rest name one key. The list is closed for the same reason the tag set
// is: an exemption nobody states a reason for is a parameter nobody has to
// account for, and a reader of the census is weighing exactly that.
struct Exemption {
  const char* key;
  bool prefix;
  const char* reason;
};

constexpr Exemption kExemptions[] = {
    {"trace.reader.", true,
     "bounds on the trace reader's tables and the target id it accepts; capacity of this "
     "tool, not of the part"},
    {"replay.batch.", true,
     "how many events, addresses and operands the supply path decodes per batch; host "
     "pacing, not a hardware figure"},
    {"replay.supply.", true,
     "how far ahead of the issue cycle the supply path may run; pacing of the simulation, "
     "not a property of the part"},
    {"target.translation.downstream", false,
     "names the translation implementation chained after the uTLB; the same selection "
     "target.translation.kind makes, spelled for the two-stage path"},
    {"memory.a1.hash", false,
     "names the A1 hash implementation the run composes; config/memory_structure.txt "
     "leaves the choice to the run for that reason"},
    {"memory.release_map.max_entries", false,
     "how large the model's release-visibility table may grow before the run is failed; "
     "the part has no such number"},
    {"sm.spinloop.extra_iteration_bound", false,
     "how far past the traced count a simulated spin may run before the run is failed; a "
     "bound on the simulation, not a figure about the part"},
};

constexpr std::size_t kExemptionCount = sizeof(kExemptions) / sizeof(kExemptions[0]);

bool key_is_exempt(const std::string& key) {
  for (std::size_t i = 0; i < kExemptionCount; ++i) {
    if (kExemptions[i].prefix) {
      const std::string prefix(kExemptions[i].key);
      if (key.size() >= prefix.size() && key.compare(0, prefix.size(), prefix) == 0) {
        return true;
      }
    } else if (key == kExemptions[i].key) {
      return true;
    }
  }
  return false;
}

}  // namespace

std::size_t ProvenanceCensus::count(ProvenanceTag tag) const {
  std::size_t total = 0;
  for (std::size_t i = 0; i < hardware.size(); ++i) {
    if (hardware[i].has_tag && hardware[i].tag == tag) {
      ++total;
    }
  }
  return total;
}

ProvenanceCensus census_parameter_provenance(const ConfigTree& tree) {
  ProvenanceCensus census;
  census.mechanism_selectors = 0;
  census.exempt = 0;
  const std::vector<std::string> keys = tree.keys_under("");
  for (std::size_t i = 0; i < keys.size(); ++i) {
    const std::string& key = keys[i];
    const std::string field = last_component(key);
    if (field == provenance_key_suffix()) {
      continue;  // a tag; it is counted with the key it is the tag of
    }
    if (field == "kind") {
      ++census.mechanism_selectors;
      continue;
    }
    if (key_is_exempt(key)) {
      ++census.exempt;
      continue;
    }
    ProvenanceCensusRow row;
    row.key = key;
    row.has_tag = false;
    row.tag = ProvenanceTag::kAssumed;
    row.line = 0;
    tree.get_str(key, &row.value);
    tree.origin_of(key, &row.path, &row.line);
    // The tag of a value key, or of the nearest parent row above it. A tag
    // outside the closed set stops the walk the way a missing one cannot:
    // falling through it to a parent would quote the parameter under a tag
    // somebody wrote and then rejected.
    std::string subject = key;
    for (;;) {
      ProvenanceTag tag = ProvenanceTag::kAssumed;
      const Status held = provenance_of(tree, subject, &tag);
      if (held.is_ok()) {
        row.has_tag = true;
        row.tag = tag;
        break;
      }
      if (held.identifier() != diagnostic_id::kProvenanceTagMissing) {
        break;
      }
      const std::string::size_type dot = subject.rfind('.');
      if (dot == std::string::npos) {
        break;
      }
      subject.erase(dot);
    }
    census.hardware.push_back(row);
  }
  return census;
}

}  // namespace support
}  // namespace nvarchsim
