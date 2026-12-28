#ifndef NVARCHSIM_MODEL_MEMORY_LATENCY_H
#define NVARCHSIM_MODEL_MEMORY_LATENCY_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "model/memory_types.h"
#include "support/config_tree.h"
#include "support/status.h"
#include "trace/trace_seam.h"

// The spec-05 section 4 latency table, as a table.
//
// Every latency this hierarchy applies comes from here by lookup and none is a
// literal in the request path. That is a requirement and not a preference: the
// fidelity-substitution check of spec-05 section 11 configures fixed_latency
// and two_level to matching latencies and compares cycle counts, and a model
// that computes any latency inline makes that configuration impossible.
//
// The table is a parameter set and not simulation state. It is loaded once from
// the composed configuration, it is immutable afterwards, and two objects that
// both need a latency hold their own copy rather than sharing one through a
// pointer nobody owns. That matters at this seam in particular: spec-04's WAR
// release happens in the SM at issue plus the row's first column and has no
// event on the seam, while the RAW release is the memory completion, so the two
// columns of one row are consumed by two layers. Both read the same rows from
// the same configuration.

namespace nvarchsim {
namespace model {

class LatencyTable {
 public:
  LatencyTable();

  // Reads every key under memory.latency. The row set is the file's and not the
  // code's: a row present in configuration and absent from any expectation here
  // still loads, and a key that does not parse as a row is an error naming the
  // key rather than a row that is silently ignored.
  //
  // Rejections, all of them naming the key: a component outside the closed set
  // of spaces, kinds, widths, address-register kinds or field names; a row with
  // no war; a row with no provenance; a provenance value outside spec-07
  // section 3's closed tag set, which is the one this loader refuses against
  // and the only one it knows.
  support::Status load(const support::ConfigTree& config);

  // The row for one access. space, kind and width come from the access; the
  // address-register kind comes from the static instruction and cannot be
  // inferred from the addresses.
  //
  // Three mappings happen here and each is a decision this spec does not make
  // for itself, so each is stated at the point it is taken in the .cpp:
  // local and generic accesses read the global rows, widths below 32 bits read
  // the 32-bit row, and an access whose space or kind has no row at all is
  // refused with the key that was missing rather than given an invented number.
  support::Status lookup(trace::MemorySpace space, trace::AccessKind kind,
                         std::uint8_t width_log2, AddressRegisterKind address_register,
                         LatencyRow* out) const;

  // The composed row key, exposed so that a caller reporting a refusal can name
  // the row it wanted. Returns false for a combination that has no key at all.
  static bool compose_key(trace::MemorySpace space, trace::AccessKind kind,
                          std::uint8_t width_log2, AddressRegisterKind address_register,
                          std::string* out);

  std::size_t size() const;

  // The row keys, lexicographic, so a caller comparing two configurations
  // compares two lists rather than two orders.
  std::vector<std::string> row_keys() const;

  // A row by its composed key, for a caller checking the table itself rather
  // than serving an access.
  support::Status row(const std::string& key, LatencyRow* out) const;

 private:
  struct Entry {
    std::string key;  // space.kind.bits.address_register
    std::string config_prefix;
    LatencyRow row;
    bool war_present;
    bool provenance_present;
  };

  std::vector<Entry> entries_;  // sorted by key
};

}  // namespace model
}  // namespace nvarchsim

#endif  // NVARCHSIM_MODEL_MEMORY_LATENCY_H
