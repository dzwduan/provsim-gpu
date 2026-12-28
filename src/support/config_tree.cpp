#include "support/config_tree.h"

#include <algorithm>
#include <fstream>
#include <locale>
#include <sstream>

#include "support/diagnostic.h"

namespace nvarchsim {
namespace support {

namespace {

std::string trim(const std::string& text) {
  std::string::size_type first = 0;
  while (first < text.size() && (text[first] == ' ' || text[first] == '\t' || text[first] == '\r')) {
    ++first;
  }
  std::string::size_type last = text.size();
  while (last > first &&
         (text[last - 1] == ' ' || text[last - 1] == '\t' || text[last - 1] == '\r')) {
    --last;
  }
  return text.substr(first, last - first);
}

bool is_key_character(char c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' ||
         c == '-';
}

// A key is one or more dot-separated components. Empty components are rejected
// here rather than at lookup, because "a..b" and "a.b" would otherwise be two
// spellings of one prefix partition and the partition is what keeps two
// parameter files from shadowing each other.
bool is_valid_key(const std::string& key) {
  if (key.empty()) {
    return false;
  }
  std::string::size_type component_start = 0;
  for (std::string::size_type i = 0; i <= key.size(); ++i) {
    if (i == key.size() || key[i] == '.') {
      if (i == component_start) {
        return false;
      }
      component_start = i + 1;
      continue;
    }
    if (!is_key_character(key[i])) {
      return false;
    }
  }
  return true;
}

std::string line_reference(const std::string& path, std::size_t line) {
  std::ostringstream out;
  out << path << ":" << line;
  return out.str();
}

bool parse_u64(const std::string& text, std::uint64_t* out) {
  if (text.empty()) {
    return false;
  }
  std::uint64_t value = 0;
  for (std::string::size_type i = 0; i < text.size(); ++i) {
    const char c = text[i];
    if (c < '0' || c > '9') {
      return false;
    }
    const std::uint64_t digit = static_cast<std::uint64_t>(c - '0');
    // Overflow is a type mismatch and not a truncation: a bound that silently
    // wraps is worse than a bound that is refused.
    if (value > (0xFFFFFFFFFFFFFFFFull - digit) / 10ull) {
      return false;
    }
    value = value * 10ull + digit;
  }
  *out = value;
  return true;
}

bool parse_f64(const std::string& text, double* out) {
  std::istringstream in(text);
  in.imbue(std::locale::classic());
  double value = 0.0;
  in >> value;
  if (in.fail()) {
    return false;
  }
  in.peek();
  if (!in.eof()) {
    return false;
  }
  *out = value;
  return true;
}

// True when key lies under prefix on dot-separated components. The prefix is
// already stripped of a trailing dot by the caller.
bool key_is_under(const std::string& key, const std::string& prefix) {
  if (prefix.empty()) {
    return true;
  }
  if (key.size() < prefix.size()) {
    return false;
  }
  if (key.compare(0, prefix.size(), prefix) != 0) {
    return false;
  }
  return key.size() == prefix.size() || key[prefix.size()] == '.';
}

}  // namespace

const ConfigTree::Entry* ConfigTree::lookup(const std::string& key) const {
  std::vector<Entry>::const_iterator at = std::lower_bound(
      entries_.begin(), entries_.end(), key,
      [](const Entry& entry, const std::string& wanted) { return entry.key < wanted; });
  if (at == entries_.end() || at->key != key) {
    return nullptr;
  }
  return &*at;
}

Status ConfigTree::get_u64(const std::string& key, std::uint64_t* out) const {
  const Entry* entry = lookup(key);
  if (entry == nullptr) {
    return Status::error(diagnostic_id::kConfigKeyMissing, "no configuration key " + key);
  }
  std::uint64_t value = 0;
  if (!parse_u64(entry->value, &value)) {
    return Status::error(diagnostic_id::kConfigTypeMismatch,
                         key + " was read as an unsigned integer and holds \"" + entry->value +
                             "\", set at " + line_reference(entry->path, entry->line));
  }
  if (out != nullptr) {
    *out = value;
  }
  return Status::ok();
}

Status ConfigTree::get_f64(const std::string& key, double* out) const {
  const Entry* entry = lookup(key);
  if (entry == nullptr) {
    return Status::error(diagnostic_id::kConfigKeyMissing, "no configuration key " + key);
  }
  double value = 0.0;
  if (!parse_f64(entry->value, &value)) {
    return Status::error(diagnostic_id::kConfigTypeMismatch,
                         key + " was read as a real number and holds \"" + entry->value +
                             "\", set at " + line_reference(entry->path, entry->line));
  }
  if (out != nullptr) {
    *out = value;
  }
  return Status::ok();
}

Status ConfigTree::get_str(const std::string& key, std::string* out) const {
  const Entry* entry = lookup(key);
  if (entry == nullptr) {
    return Status::error(diagnostic_id::kConfigKeyMissing, "no configuration key " + key);
  }
  if (out != nullptr) {
    *out = entry->value;
  }
  return Status::ok();
}

std::vector<std::string> ConfigTree::keys_under(const std::string& prefix) const {
  std::string wanted = prefix;
  if (!wanted.empty() && wanted[wanted.size() - 1] == '.') {
    wanted.erase(wanted.size() - 1);
  }
  std::vector<std::string> result;
  for (std::vector<Entry>::const_iterator it = entries_.begin(); it != entries_.end(); ++it) {
    if (key_is_under(it->key, wanted)) {
      result.push_back(it->key);
    }
  }
  return result;  // entries_ is sorted by key, so this is lexicographic
}

Status ConfigTree::origin_of(const std::string& key, std::string* path, std::size_t* line) const {
  const Entry* entry = lookup(key);
  if (entry == nullptr) {
    return Status::error(diagnostic_id::kConfigKeyMissing, "no configuration key " + key);
  }
  if (path != nullptr) {
    *path = entry->path;
  }
  if (line != nullptr) {
    *line = entry->line;
  }
  return Status::ok();
}

std::size_t ConfigTree::size() const { return entries_.size(); }

Status load_config(const std::vector<std::string>& paths, ConfigTree* out) {
  if (out == nullptr) {
    return Status::error(diagnostic_id::kConfigSyntax, "load_config was given no destination");
  }

  // Composed into a local and moved into *out only on success, so a caller that
  // ignores the Status does not receive half of a rejected composition.
  ConfigTree composed;

  for (std::vector<std::string>::const_iterator path = paths.begin(); path != paths.end(); ++path) {
    std::ifstream file(path->c_str());
    if (!file.is_open()) {
      return Status::error(diagnostic_id::kFileUnreadable,
                           "cannot open configuration file " + *path);
    }

    std::string line;
    std::size_t line_number = 0;
    while (std::getline(file, line)) {
      ++line_number;
      const std::string::size_type comment = line.find('#');
      const std::string body =
          trim(comment == std::string::npos ? line : line.substr(0, comment));
      if (body.empty()) {
        continue;
      }

      const std::string::size_type equals = body.find('=');
      if (equals == std::string::npos) {
        return Status::error(diagnostic_id::kConfigSyntax,
                             line_reference(*path, line_number) +
                                 " is not a dotted key, an equals sign and a value: \"" + body +
                                 "\"");
      }
      const std::string key = trim(body.substr(0, equals));
      const std::string value = trim(body.substr(equals + 1));
      if (!is_valid_key(key)) {
        return Status::error(diagnostic_id::kConfigSyntax, line_reference(*path, line_number) +
                                                               " has no valid dotted key left of "
                                                               "the equals sign: \"" +
                                                               body + "\"");
      }
      if (value.empty()) {
        return Status::error(diagnostic_id::kConfigSyntax,
                             line_reference(*path, line_number) + " defines " + key +
                                 " with no value");
      }

      std::vector<ConfigTree::Entry>::iterator at =
          std::lower_bound(composed.entries_.begin(), composed.entries_.end(), key,
                           [](const ConfigTree::Entry& entry, const std::string& wanted) {
                             return entry.key < wanted;
                           });
      if (at != composed.entries_.end() && at->key == key) {
        return Status::error(diagnostic_id::kConfigDuplicateKey,
                             key + " is defined at " + line_reference(at->path, at->line) +
                                 " and again at " + line_reference(*path, line_number) +
                                 "; composition does not override, so the two files must "
                                 "partition the key space");
      }

      ConfigTree::Entry entry;
      entry.key = key;
      entry.value = value;
      entry.path = *path;
      entry.line = line_number;
      composed.entries_.insert(at, entry);
    }

    // A read that stopped short of the end is a truncated file rather than a
    // syntax error, and reporting it as a parse would name a line that is fine.
    if (file.bad()) {
      std::ostringstream detail;
      detail << "read of configuration file " << *path << " failed after line " << line_number;
      return Status::error(diagnostic_id::kFileUnreadable, detail.str());
    }
  }

  *out = composed;
  return Status::ok();
}

}  // namespace support
}  // namespace nvarchsim
