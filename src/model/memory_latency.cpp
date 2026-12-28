#include "model/memory_latency.h"

#include <algorithm>
#include <sstream>

#include "support/diagnostic.h"

namespace nvarchsim {
namespace model {

namespace {

const char* const kPrefix = "memory.latency";

// The closed sets. A component outside one of them is an error naming the key,
// so a misspelt row is a refusal at load rather than a row that never matches a
// lookup and never reports why.
bool is_space_component(const std::string& text) {
  return text == "global" || text == "shared" || text == "constant";
}

// "atomic" is a key component this project ships no row for. It is admitted
// here so that the escape hatch config/memory_latency.txt documents actually
// exists: that file states that a run may declare the rows it withholds, and
// until now the loader refused the key those rows would have to use, so the
// only way to replay a container holding an atomic was to edit the layer file
// and put an unmeasured number under a measured tag. Admitting the component
// does not create a row; a lookup with no row still fails naming it.
bool is_kind_component(const std::string& text) {
  return text == "load" || text == "store" || text == "async_copy" || text == "atomic";
}

bool is_width_component(const std::string& text) {
  return text == "32" || text == "64" || text == "128";
}

bool is_address_component(const std::string& text) {
  return text == "uniform" || text == "regular" || text == "immediate";
}

support::Status malformed_key(const std::string& key, const std::string& reason) {
  std::ostringstream detail;
  detail << "the latency row key " << key << " " << reason;
  return support::Status::error(support::diagnostic_id::kConfigTypeMismatch, detail.str());
}

// Splits a key into its dot-separated components. The config layer has already
// refused an empty component, so this cannot produce one.
std::vector<std::string> components_of(const std::string& key) {
  std::vector<std::string> parts;
  std::string::size_type start = 0;
  for (std::string::size_type i = 0; i <= key.size(); ++i) {
    if (i == key.size() || key[i] == '.') {
      parts.push_back(key.substr(start, i - start));
      start = i + 1;
    }
  }
  return parts;
}

// The space column of the section 4 table.
//
// Local and generic accesses read the global rows. Local memory is backed by
// the same path as global and the table has no local row; a generic access
// cannot be resolved to its real space below this seam, because MemoryAccess
// carries an allocation identifier and this layer holds no allocation table, so
// it takes the slower of the two candidate rows rather than the faster. Both
// are decisions spec-05 does not take for itself and both are recorded here
// rather than at the three call sites that would otherwise each take their own.
bool space_component(trace::MemorySpace space, std::string* out) {
  switch (space) {
    case trace::MemorySpace::Global:
    case trace::MemorySpace::Local:
    case trace::MemorySpace::Generic:
      *out = "global";
      return true;
    case trace::MemorySpace::Shared:
      *out = "shared";
      return true;
    case trace::MemorySpace::Constant:
      *out = "constant";
      return true;
    default:
      // None, Texture, Surface. spec-05 section 4 measures none of them and
      // spec-05 section 12 does not claim them, so there is no row and no
      // number to invent.
      return false;
  }
}

bool kind_component(trace::AccessKind kind, std::string* out) {
  switch (kind) {
    case trace::AccessKind::Load:
      *out = "load";
      return true;
    case trace::AccessKind::Store:
      *out = "store";
      return true;
    case trace::AccessKind::AsyncCopy:
      *out = "async_copy";
      return true;
    case trace::AccessKind::Reduction:
      // RED reads the store row. RED writes no register, so there is no
      // consumer for a borrowed RAW column to be wrong about, and the store
      // rows carry no RAW column at all. An atomic returns a value, which is
      // why the atomic case below still refuses and this one does not.
      *out = "store";
      return true;
    case trace::AccessKind::Atomic:
      // The atomic names its own column and this project ships no row under it.
      // It does not borrow the store row: an atomic returns a value and a store
      // does not, so the borrowed row would be wrong in the column that decides
      // when a consumer issues. A run whose trace contains an atomic and whose
      // composition declares no atomic row fails naming the key it wanted, which
      // is the same refusal as before; what changed is that the key is now
      // sayable, so a run that has a number can supply it and the report can say
      // who did. config/run_whole_kernel_atomic.txt supplies one such row; its
      // 11/32 values are a copy of the global 32-bit regular load row, tagged
      // assumed.
      *out = "atomic";
      return true;
    case trace::AccessKind::None:
      // A row with no access kind reaches this table only if something above it
      // submitted a memory access for an instruction that has no memory shape.
      return false;
  }
  return false;
}

// The width column, in bits.
//
// width_log2 is the access width in bytes as a power of two, so 32, 64 and
// 128 bits are 2, 3 and 4. A sub-word access -- LDG.U8, LDG.U16 -- reads the
// 32-bit row: the table's smallest measured granularity is 32 bits and the
// transfer is one word either way. A width above 128 bits has no row and no
// SASS form, and is refused.
bool width_component(std::uint8_t width_log2, std::string* out) {
  if (width_log2 <= 2) {
    *out = "32";
    return true;
  }
  if (width_log2 == 3) {
    *out = "64";
    return true;
  }
  if (width_log2 == 4) {
    *out = "128";
    return true;
  }
  return false;
}

bool address_component(AddressRegisterKind address_register, std::string* out) {
  switch (address_register) {
    case AddressRegisterKind::Uniform:
      *out = "uniform";
      return true;
    case AddressRegisterKind::Regular:
      *out = "regular";
      return true;
    case AddressRegisterKind::Immediate:
      *out = "immediate";
      return true;
  }
  return false;
}

bool entry_precedes(const std::string& key, const std::string& other) { return key < other; }

bool parse_target_component(const std::string& text, std::uint32_t* sm_version) {
  if (text.size() <= 2 || text[0] != 's' || text[1] != 'm') return false;
  std::uint32_t value = 0;
  for (std::size_t i = 2; i < text.size(); ++i) {
    if (text[i] < '0' || text[i] > '9') return false;
    value = value * 10u + static_cast<std::uint32_t>(text[i] - '0');
  }
  *sm_version = value;
  return true;
}

}  // namespace

LatencyTable::LatencyTable() : entries_() {}

bool LatencyTable::compose_key(trace::MemorySpace space, trace::AccessKind kind,
                               std::uint8_t width_log2, AddressRegisterKind address_register,
                               std::string* out) {
  std::string space_text;
  std::string kind_text;
  std::string width_text;
  std::string address_text;
  if (!space_component(space, &space_text) || !kind_component(kind, &kind_text) ||
      !width_component(width_log2, &width_text) ||
      !address_component(address_register, &address_text)) {
    return false;
  }
  *out = space_text + "." + kind_text + "." + width_text + "." + address_text;
  return true;
}

support::Status LatencyTable::load(const support::ConfigTree& config) {
  entries_.clear();

  const std::vector<std::string> keys = config.keys_under(kPrefix);
  std::uint64_t configured_sm = 0;
  const bool target_configured =
      config.get_u64("target.compute_capability", &configured_sm).is_ok();

  // One pass over the keys, which the config layer returns in lexicographic
  // order, so the four fields of one row are adjacent and the entries this
  // builds are already sorted. A row is created by its first field and
  // completed by the others.
  for (std::vector<std::string>::const_iterator it = keys.begin(); it != keys.end(); ++it) {
    const std::vector<std::string> parts = components_of(*it);
    // Generic: memory.latency.<row>.<field>. Target overlay:
    // memory.latency.sm120.<row>.<field>.
    std::size_t row_first = 2;
    std::string config_prefix = kPrefix;
    bool selected = true;
    if (parts.size() == 8) {
      std::uint32_t row_sm = 0;
      if (!parse_target_component(parts[2], &row_sm) ||
          trace::trace_target_by_sm_version(row_sm) == nullptr) {
        return malformed_key(*it, "names an unregistered target qualifier");
      }
      selected = target_configured && configured_sm == row_sm;
      row_first = 3;
      config_prefix += "." + parts[2];
    } else if (parts.size() != 7) {
      return malformed_key(*it,
                           "is not memory.latency.[sm<version>.]<space>.<kind>.<bits>."
                           "<address_register>.<field>");
    }
    if (!is_space_component(parts[row_first])) {
      return malformed_key(*it, "names a space that is not global, shared or constant");
    }
    if (!is_kind_component(parts[row_first + 1])) {
      return malformed_key(*it, "names a kind that is not load, store or async_copy");
    }
    if (!is_width_component(parts[row_first + 2])) {
      return malformed_key(*it, "names a width in bits that is not 32, 64 or 128");
    }
    if (!is_address_component(parts[row_first + 3])) {
      return malformed_key(*it,
                           "names an address register kind that is not uniform, regular or "
                           "immediate");
    }
    const std::string& field = parts[row_first + 4];
    if (field != "war" && field != "raw" && field != "provenance") {
      return malformed_key(*it, "names a field that is not war, raw or provenance");
    }
    if (!selected) continue;

    const std::string row_key = parts[row_first] + "." + parts[row_first + 1] + "." +
                                parts[row_first + 2] + "." + parts[row_first + 3];
    config_prefix += "." + row_key;
    std::vector<Entry>::iterator at =
        std::lower_bound(entries_.begin(), entries_.end(), row_key,
                         [](const Entry& entry, const std::string& name) {
                           return entry_precedes(entry.key, name);
                         });
    if (at == entries_.end() || at->key != row_key) {
      Entry created;
      created.key = row_key;
      created.config_prefix = config_prefix;
      created.row.war = 0;
      created.row.raw = 0;
      created.row.has_raw = false;
      created.row.provenance = support::ProvenanceTag::kAmpereMeasured;
      created.war_present = false;
      created.provenance_present = false;
      at = entries_.insert(at, created);
    }
    if (at->config_prefix != config_prefix) {
      // A target overlay may retain generic WAR/RAW fields, but once it changes
      // or retags the row its evidence source must be stated in that namespace.
      at->config_prefix = config_prefix;
      at->provenance_present = false;
    }

    if (field == "provenance") {
      std::string tag;
      const support::Status read = config.get_str(*it, &tag);
      if (!read.is_ok()) {
        return read;
      }
      // The closed set refuses an unregistered tag, and it is the only thing
      // that does. A list here would be a second closed set over the same
      // question, which is what this loader carried before: it named three
      // tags, two of which were not in spec-07 section 3 at all, so a row
      // tagged from the set the validation harness uses was refused and a row
      // tagged with a word only this file knew was accepted.
      const support::Status parsed = support::parse_provenance_tag(tag, &at->row.provenance);
      if (!parsed.is_ok()) {
        std::ostringstream detail;
        detail << *it << ": " << parsed.detail();
        return support::Status::error(parsed.identifier(), detail.str());
      }
      at->provenance_present = true;
      continue;
    }

    std::uint64_t cycles = 0;
    const support::Status read = config.get_u64(*it, &cycles);
    if (!read.is_ok()) {
      return read;
    }
    if (field == "war") {
      at->row.war = cycles;
      at->war_present = true;
    } else {
      at->row.raw = cycles;
      at->row.has_raw = true;
    }
  }

  // Completeness, per row. A row with no war has no first column and a row with
  // no provenance is the one thing spec-05 section 14 says must not happen, so
  // both are refused here rather than defaulted. A missing raw is not an error:
  // the section 4 table has no RAW/WAW entry for any store row, because a store
  // has no register destination for a consumer to wait on.
  // Presence is tracked while generic and target-qualified fields are merged;
  // a target-only row cannot rely on a key in a namespace that was not loaded.
  for (std::vector<Entry>::const_iterator it = entries_.begin(); it != entries_.end(); ++it) {
    if (!it->war_present) {
      return support::Status::error(support::diagnostic_id::kConfigKeyMissing,
                                    it->config_prefix + ".war");
    }
    if (!it->provenance_present) {
      return support::Status::error(support::diagnostic_id::kConfigKeyMissing,
                                    it->config_prefix + ".provenance");
    }
  }

  return support::Status::ok();
}

support::Status LatencyTable::lookup(trace::MemorySpace space, trace::AccessKind kind,
                                     std::uint8_t width_log2,
                                     AddressRegisterKind address_register,
                                     LatencyRow* out) const {
  std::string key;
  if (!compose_key(space, kind, width_log2, address_register, &key)) {
    std::ostringstream detail;
    detail << "the section 4 table has no row for space " << static_cast<int>(space) << ", kind "
           << static_cast<int>(kind) << ", width_log2 " << static_cast<int>(width_log2);
    return support::Status::error(support::diagnostic_id::kConfigKeyMissing, detail.str());
  }
  return row(key, out);
}

support::Status LatencyTable::row(const std::string& key, LatencyRow* out) const {
  std::vector<Entry>::const_iterator at =
      std::lower_bound(entries_.begin(), entries_.end(), key,
                       [](const Entry& entry, const std::string& name) {
                         return entry_precedes(entry.key, name);
                       });
  if (at == entries_.end() || at->key != key) {
    std::ostringstream detail;
    detail << kPrefix << "." << key << ".war";
    return support::Status::error(support::diagnostic_id::kConfigKeyMissing, detail.str());
  }
  *out = at->row;
  return support::Status::ok();
}

std::size_t LatencyTable::size() const { return entries_.size(); }

std::vector<std::string> LatencyTable::row_keys() const {
  std::vector<std::string> names;
  names.reserve(entries_.size());
  for (std::vector<Entry>::const_iterator it = entries_.begin(); it != entries_.end(); ++it) {
    names.push_back(it->key);
  }
  return names;
}

}  // namespace model
}  // namespace nvarchsim
