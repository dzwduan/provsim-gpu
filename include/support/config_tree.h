#ifndef NVARCHSIM_SUPPORT_CONFIG_TREE_H
#define NVARCHSIM_SUPPORT_CONFIG_TREE_H

#include <cstdint>
#include <string>
#include <vector>

#include "support/status.h"
#include "support/toolchain.h"

namespace nvarchsim {
namespace support {

// Typed lookup with no hidden defaults. A missing key is an error, never a
// silent fallback, so a parameter a reader cannot see in the composed
// configuration cannot take effect in the run.
//
// The file carries no type. get_u64 on a value that is not an unsigned integer
// is the same type-mismatch error as get_u64 on a word, so the type lives at
// the point of use and the file cannot disagree with the code about what a
// field means.
class ConfigTree {
 public:
  // Every getter leaves *out untouched unless it returns ok, so a caller that
  // ignores the Status reads whatever it initialised rather than a value the
  // tree does not have.
  Status get_u64(const std::string& key, std::uint64_t* out) const;
  Status get_f64(const std::string& key, double* out) const;
  Status get_str(const std::string& key, std::string* out) const;

  // Keys under a dotted prefix, lexicographic on the whole key. The prefix
  // matches on dot-separated components, so "sm" does not reach
  // "sm_environment.kind"; a trailing dot on the prefix is accepted and
  // ignored, because that is how the key-space partition is written down. An
  // empty prefix returns every key.
  std::vector<std::string> keys_under(const std::string& prefix) const;

  // The file a key came from and the line it was on. This is what lets a
  // duplicate be reported against both of its definitions, and what lets a
  // caller say where a value it disagrees with was set.
  Status origin_of(const std::string& key, std::string* path, std::size_t* line) const;

  std::size_t size() const;

 private:
  friend Status load_config(const std::vector<std::string>& paths, ConfigTree* out);

  struct Entry {
    std::string key;
    std::string value;
    std::string path;
    std::size_t line;
  };

  const Entry* lookup(const std::string& key) const;

  std::vector<Entry> entries_;  // sorted by key
};

// The only way to obtain a ConfigTree. The list is ordered because a run
// composes several files, one per layer that ships parameters plus the run's
// own selections.
//
// A key defined twice is an error naming the key and both files. It is
// deliberately not a last-one-wins override: an override is a silent fallback
// with one extra step. The consequence is that the parameter files partition
// the key space by prefix, which is what lets two worktrees that never see each
// other both write into config/ without either being able to shadow the other.
Status load_config(const std::vector<std::string>& paths, ConfigTree* out);

}  // namespace support
}  // namespace nvarchsim

#endif  // NVARCHSIM_SUPPORT_CONFIG_TREE_H
