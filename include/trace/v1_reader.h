#ifndef NVARCHSIM_TRACE_V1_READER_H
#define NVARCHSIM_TRACE_V1_READER_H

#include <cstdint>
#include <string>
#include <vector>

#include "support/config_tree.h"
#include "support/status.h"
#include "trace/sm89_control.h"
#include "trace/static_tables.h"
#include "trace/trace_seam.h"

// The v1 reader. It is the concrete type and not only the seam's factory
// because two callers need a v1 fact the seam deliberately does not carry:
// nvtrc-inspect reports the header and footer fields a container states about
// itself, and the round trip of spec-01 s.7.5 needs the raw words, which the
// schema has no member for.
//
// Everything the reader enforces comes from the ConfigTree it was constructed
// with and never from the file. DR-0011 refused to read the budget from the
// header on the ground that the file would then choose the limit that exists to
// constrain it, and spec-01 s.4.6 calls that the one place where a header field
// would have been convenient and is refused.

namespace nvarchsim {
namespace trace {

// The six bounds of spec-01 s.4.6, plus the target the reader accepts. The
// target is here for the same reason the six are: DR-0022 has the reader's
// trusted configuration decide which target it will read, and the container's
// target_id is a claim it checks rather than a setting it adopts.
struct V1ReaderLimits {
  std::uint64_t max_function_count;
  std::uint64_t max_allocation_count;
  std::uint64_t max_instruction_rows;
  std::uint64_t max_record_length;
  std::uint64_t max_addresses_per_record;
  std::uint64_t max_total_records;
  std::uint32_t accepted_target_id;
};

// Reads the seven keys under "trace.reader." A missing key is an error and not
// a default: a bound that does not appear in the composed configuration cannot
// take effect in the run, which is what makes the configuration the whole
// statement of what the reader will accept.
support::Status load_v1_reader_limits(const support::ConfigTree& config, V1ReaderLimits* out);

// Decodes the static section of spec-01 s.4.3 into reader-owned storage and runs
// validate_static_tables over the result. The five counts are read from the
// header at base and the rows from base + static_offset; both ranges must have
// been checked against the file's geometry, and the caller does that when it
// reads the header.
//
// The table geometry is shared by v1 and v2. v2 gives two bytes in the
// allocation row's v1-reserved tail a meaning; every other static byte is
// decoded identically. Keeping that one selection explicit preserves one
// decoder without letting a v1 reader accept v2 allocation metadata.
enum class StaticAllocationEncoding : std::uint8_t {
  V1Reserved = 0,
  V2MappingMetadata,
};

enum class StaticFunctionEncoding : std::uint8_t {
  ContainerTarget = 0,
  PerFunctionTarget,
};

support::Status decode_static_section(const std::uint8_t* base, std::uint64_t static_offset,
                                      StaticAllocationEncoding allocation_encoding,
                                      StaticFunctionEncoding function_encoding,
                                      StaticTableStorage* out,
                                      std::uint32_t target_id);

// How far an open got before it stopped. A container that fails still states
// things about itself, and an inspector that printed a zero for a field the
// reader never reached would report a value the file does not contain. The
// verification order of spec-01 s.4.5 is what makes "how far" answerable at
// all: each group of fields becomes readable exactly when the group before it
// has been checked, so one advancing value describes the whole progression.
enum class V1OpenStage : std::uint8_t {
  kNothing = 0,  // not the magic, not the version, not the target
  kIdentity,     // schema_version, target_id, producer_id, producer_version
  kGeometry,     // the two section offsets and lengths, and the file size
  kHeader,       // completion_state, the two record counts, the four table counts
  kStatics,      // the four tables are parsed and validated
  kDynamic,      // the record stream frames to the end; the container is fully read
};

// What a container states about itself. The inspector reports these; nothing
// above this layer sees them, because nothing above this layer may depend on
// which encoding a file used.
//
// These are claims and not conclusions. The four table counts here are what the
// header states, while statics() is what parsing produced; the reader checks
// that the two agree, and an inspector reporting a rejected container wants the
// claim rather than the parse.
struct V1ContainerFacts {
  V1OpenStage reached;
  std::uint32_t schema_version;
  std::uint32_t target_id;
  std::uint64_t producer_id;
  std::uint64_t producer_version;
  std::uint64_t static_offset;
  std::uint64_t static_length;
  std::uint64_t dynamic_offset;
  std::uint64_t dynamic_length;
  std::uint64_t file_bytes;
  std::uint32_t completion_state;
  std::uint64_t record_count;
  std::uint64_t instruction_record_count;
  std::uint64_t function_count;
  std::uint64_t allocation_count;
  std::uint64_t instruction_count;
  std::uint64_t spinloop_region_count;
  std::uint64_t name_blob_length;
};

class V1Reader final : public TraceReader {
 public:
  explicit V1Reader(const support::ConfigTree& config);

  support::Status open(const std::string& path) override;

  // Reads a container already in memory. open() is this plus a file read, and
  // the twelve fixtures are byte mutations held in memory, so the two callers
  // differ only in where the bytes came from.
  support::Status open_bytes(std::vector<std::uint8_t> bytes, const std::string& origin);

  const StaticTables& statics() const override;
  std::size_t warp_count() const override;
  WarpKey warp_key(WarpHandle handle) const override;

  support::Status next(EventBatch* batch) override;

  // False, and not because indexed access is unimplemented. A v1 container is a
  // stream and carries no index; a reader that answered true over one would
  // erase the distinction plan-l3-smcore AC-9 exists to test. spec-01 s.3.8.
  bool supports_warp_access() const override;
  support::Status seek_warp(WarpHandle handle, WarpCursor* out) override;
  support::Status next_in_warp(WarpCursor* cursor, EventBatch* batch) override;

  support::Status status() const override;

  const V1ContainerFacts& facts() const;

  // The tables in the form the writer takes them. statics() above is the view
  // the seam publishes and is what every consumer uses; this is here because
  // re-encoding what was read is one of the two things spec-01 s.7.5 asks for,
  // and a rewrite that rebuilt the tables from the view would be testing the
  // builder's sort rather than the container's contents.
  const StaticTableStorage& storage() const;

  // The v1 field the schema has no member for. spec-01 s.6.3 compares against
  // it and the rewrite of s.7.5 re-emits it.
  const std::vector<RawWord>& raw_words() const;

 private:
  support::Status read_header();
  support::Status read_static_section();
  support::Status scan_dynamic_section();
  support::Status decode_record_at(std::size_t at, std::size_t* next_at, std::uint8_t* type,
                                   std::size_t* payload_at, std::size_t* payload_length);
  support::Status lookup_warp(const WarpKey& key, WarpHandle* out) const;

  V1ReaderLimits limits_;
  support::Status limits_status_;
  support::Status status_;
  std::string origin_;
  std::vector<std::uint8_t> bytes_;
  V1ContainerFacts facts_;

  StaticTableStorage storage_;

  std::vector<WarpKey> warp_keys_;  // indexed by handle, in order of first appearance
  // The same keys sorted, so that resolving a ContextSelect record is a binary
  // search rather than a scan over every warp in the launch.
  std::vector<std::uint32_t> sorted_handles_;

  std::size_t position_;  // next record to decode, a file offset
  WarpHandle context_warp_;
};

}  // namespace trace
}  // namespace nvarchsim

#endif  // NVARCHSIM_TRACE_V1_READER_H
