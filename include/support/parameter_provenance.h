#ifndef NVARCHSIM_SUPPORT_PARAMETER_PROVENANCE_H
#define NVARCHSIM_SUPPORT_PARAMETER_PROVENANCE_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "support/config_tree.h"
#include "support/status.h"
#include "support/toolchain.h"

// spec-07 section 3, made mechanical.
//
// It lives in L0 because both the model and the validation harness state where
// a number came from, and this is the one layer both of them can reach. The
// model reading a validate/ header would be an upward dependency; a second
// vocabulary in the model was the alternative, and it is what this file
// replaced -- two closed sets over the same question, neither of which could
// weigh a tag from the other.
//
// support/provenance.h is a different subject with a similar name: that one
// records which machine and which compiler produced a build. This one records
// where a parameter's value came from. Two files, two names, one namespace.
//
// The tag set is closed and ordered by strength. It is closed because a tag
// nobody registered is a tag no reader can weigh, and it is ordered because the
// order is what a reader acts on: a report that quotes an Ampere latency for an
// Ada part has to say so at the point it quotes it, and "say so" is only useful
// if the reader can tell that ampere-measured is weaker than ada-measured
// without consulting a table elsewhere.
//
//     target-measured   measured on the configured correlation target
//     ada-measured      measured specifically on the Ada correlation lane
//     ampere-measured   measured on other silicon and carried across an
//                       architecture boundary
//     sass-derived      derived from a shipped binary's compiler-set control
//                       bits rather than from any execution, per DR-0024
//     paper-quoted      taken from a publication with no independent check
//     assumed           declared by us, with nothing behind it but reasoning
//
// Two rules of that section are refusals here rather than prose. A parameter
// with no tag is a load error and not a default, which is why the check below
// walks the key space rather than reading a tag when someone happens to ask for
// one. And sass-derived carries no bound at all: DR-0024 demoted it after four
// of nine derived tensor values moved by a factor of two against measurement, so
// a schedule the compiler was built around is not an upper bound on what the
// hardware sustains, and a bound quoted with that tag would be a bound nothing
// supports.

namespace nvarchsim {
namespace support {

// The closed set, strongest first. The enumerator values are the strength
// order, so a comparison of two tags is a comparison of two of these, and
// inserting a tag in the middle is a change every comparison sees.
enum class ProvenanceTag : std::uint8_t {
  kTargetMeasured = 0,
  kAdaMeasured = 1,
  kAmpereMeasured = 2,
  kSassDerived = 3,
  kPaperQuoted = 4,
  kAssumed = 5,
};

// The spelling used in parameter files and in every report. Round trips with
// parse_provenance_tag.
const char* provenance_tag_name(ProvenanceTag tag);

// A tag outside the set is NVSUP-E-PROVENANCE-TAG-UNKNOWN and the detail lists
// the whole set, because the caller reading the failure is deciding which of
// the six their value actually is.
Status parse_provenance_tag(const std::string& text, ProvenanceTag* out);

// True when `first` is strictly stronger evidence than `second`.
bool provenance_tag_stronger(ProvenanceTag first, ProvenanceTag second);

// False only for sass-derived. See the header note: this is the one tag whose
// value comes with no statement about what the hardware does.
bool provenance_tag_carries_bound(ProvenanceTag tag);

// The set itself, strongest first, for a caller enumerating it rather than
// naming its members one at a time.
std::vector<ProvenanceTag> provenance_tags();

// The suffix a parameter's tag is stored under. A value key `k` carries its tag
// at `k.provenance`, so the two travel together in one file and a parameter
// cannot be moved without its tag.
const char* provenance_key_suffix();

// A value together with where it came from. This type exists so that quoting a
// parameter without its provenance is not something a report can express: the
// only accessor that yields a printable line yields the tag with it.
//
// `bound` is the uncertainty the source states -- a dispersion for a
// measurement, a stated tolerance for a quoted number -- and is empty when the
// source states none. Constructing one with a non-empty bound and the
// sass-derived tag is NVSUP-E-PROVENANCE-BOUND-CONFLICT.
class QuotedValue {
 public:
  static Status make(const std::string& key, const std::string& value, ProvenanceTag tag,
                     const std::string& bound, QuotedValue* out);

  const std::string& key() const;
  const std::string& value() const;
  ProvenanceTag tag() const;
  const std::string& bound() const;

  // "key = value [tag]", with ", bound b" before the tag when there is one.
  std::string text() const;

 private:
  std::string key_;
  std::string value_;
  std::string bound_;
  ProvenanceTag tag_;
};

// Read one parameter's tag out of a loaded configuration. A value key with no
// sibling `.provenance` is NVSUP-E-PROVENANCE-TAG-MISSING naming the key and
// the file the value came from, so the caller is told where to add it.
Status provenance_of(const ConfigTree& tree, const std::string& value_key, ProvenanceTag* out);

// The load-time completeness check, over every key under `prefix`. A key whose
// last component is `provenance` is a tag and is checked as one; every other
// key is a value and must have a tag beside it.
//
// One Status for a check that can find many violations: the detail lists all of
// them, one per line, and the identifier names the first kind found in the
// order missing-then-unknown. A caller that fixes only what the identifier says
// still sees the rest of the list, and a caller that fixes the list is done in
// one pass rather than one recompile per key.
Status check_parameter_provenance(const ConfigTree& tree, const std::string& prefix);

// The same check over a key set the caller names, for a caller whose parameters
// are not separable by prefix. This is the form the model's loaders use, and
// the reason they cannot use the one above:
//
//   sm.pipe.fma.latency          a property of the part               tag
//   sm.arbiter.kind              an implementation the run selects    no tag
//   sm.rf.read_ports_per_bank    a point spec-04 section 11 sweeps    no tag
//   sm.spinloop.extra_iteration_bound   a bound on a simulated wait   no tag
//
// Four keys under "sm.", one of which a provenance tag belongs on. No prefix
// separates them, and no prefix ever will: the prefix names the layer that owns
// the key, which is what config/run_sm89_stage4.txt's header calls the
// partition of the key space, and the layer is not the role.
//
// The file separates them today, and a per-file rule is expressible because
// ConfigTree::origin_of names the file every key came from. It is not the shape
// here for two reasons. A loader is handed one composed tree, so the rule would
// have to name config/sm_core.txt in model code and would then be a statement
// about this repository's file layout rather than about the parameters. And it
// would pass any run that moved a hardware number into a fourth file, which is
// exactly the edit the check exists to catch.
//
// The reader is what knows. The code that reads a number as a latency, a rate,
// a capacity or a geometry is the only place in the system that knows it is
// one, so it names its key set and the check is over exactly that set. A
// parameter added to a loader's hardware table without a tag fails the load; a
// parameter added elsewhere is a parameter this reader does not read.
Status check_parameter_provenance(const ConfigTree& tree, const std::vector<std::string>& keys);

// The classification of every key in one composed tree, so a tool can state the
// provenance of the whole configuration it ran with rather than of the keys one
// loader happens to read. Each key is one of four things, and the census says
// which:
//
//   a tag                 `<key>.provenance`; counted with the key beside it
//   a mechanism selector  last component `kind`; the run names an
//                         implementation, and no hardware is claimed
//   exempt                run scope or a simulator bound rather than a property
//                         of the part; the closed list lives in the .cpp, each
//                         entry with its reason
//   a hardware parameter  everything else, which must resolve to a tag
//
// A hardware parameter's tag is its own `<key>.provenance`, or the nearest
// parent row's: a memory.latency row carries one tag for both its .war and .raw
// fields, and sm.latency.opcode_N.cycles carries the row's tag, which is how
// the loaders that read those keys resolve them. A tag outside the closed set
// resolves to nothing, so a row that holds one is reported untagged and the
// run that reads it fails rather than quoting the parameter.
struct ProvenanceCensusRow {
  std::string key;
  std::string value;
  ProvenanceTag tag;  // valid only when has_tag
  bool has_tag;
  std::string path;  // the file the key was set in; empty if the tree records none
  std::size_t line;
};

struct ProvenanceCensus {
  // Every hardware parameter, key-sorted. The untagged ones are the rows with
  // has_tag false; a caller that fails on them names them from this list.
  std::vector<ProvenanceCensusRow> hardware;
  std::size_t mechanism_selectors;
  std::size_t exempt;

  // How many hardware parameters resolved to `tag`. Zero for a tag no
  // parameter carries, so a report can state the whole closed set.
  std::size_t count(ProvenanceTag tag) const;
};

ProvenanceCensus census_parameter_provenance(const ConfigTree& tree);

}  // namespace support
}  // namespace nvarchsim

#endif  // NVARCHSIM_SUPPORT_PARAMETER_PROVENANCE_H
