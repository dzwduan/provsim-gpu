#ifndef NVARCHSIM_TRACE_V2_READER_H
#define NVARCHSIM_TRACE_V2_READER_H

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "support/config_tree.h"
#include "support/status.h"
#include "trace/static_tables.h"
#include "trace/trace_seam.h"
#include "trace/v1_reader.h"

// The v2-family reader, covering base schema 2, the schema 3 memcpy-offset
// extension, and schema 4's per-function targets. It is the only reader in this
// project that answers supports_warp_access() true, and that is what it is for:
// spec-03 section 9
// commits that the two access modes of spec-01 s.3.8 agree, and until an indexed
// container and a reader over it exist there is no true side to compare.
//
// It enforces the same seven bounds the v1 reader does, read from the same seven
// "trace.reader." keys through the same loader. The keys are named for the
// reader and not for an encoding, and a second set of names for the same seven
// numbers would let the two drift; DR-0011's requirement is that the bounds come
// from the reader's configuration and never from the file, which is a statement
// about where they come from and not about how many copies there are.
//
// The index adds no bound of its own. An index entry exists per warp, a warp has
// at least a ContextSelect record, and index_length is checked against the file
// geometry before an entry is read, so index_entry_count is already bounded by
// max_total_records from one side and by the file's own size from the other.

namespace nvarchsim {
namespace trace {

namespace v2 {
struct CompactDecodedFrame;
}

class V2Reader final : public TraceReader {
 public:
  explicit V2Reader(const support::ConfigTree& config);
  ~V2Reader() override;

  support::Status open(const std::string& path) override;

  // Reads a container already in memory, as V1Reader::open_bytes does and for
  // the same reason: the rejection fixtures are byte mutations held in memory.
  support::Status open_bytes(std::vector<std::uint8_t> bytes, const std::string& origin);

  const StaticTables& statics() const override;
  std::size_t warp_count() const override;
  WarpKey warp_key(WarpHandle handle) const override;

  support::Status next(EventBatch* batch) override;

  // True exactly when the container carries a block index. It is a property of
  // the file and not of the build: a v2 container written with the index stage
  // null is the false side of plan-l3-smcore AC-9's comparison, and a reader
  // that answered true over one would erase the distinction that check exists
  // to make.
  bool supports_warp_access() const override;
  support::Status seek_warp(WarpHandle handle, WarpCursor* out) override;
  support::Status next_in_warp(WarpCursor* cursor, EventBatch* batch) override;

  bool supports_global_event_access() const override;
  GlobalEventRange global_events() const override;
  TraceReaderStats performance_stats() const override;

  support::Status status() const override;

  std::uint32_t schema_version() const { return schema_version_; }

  // Where the index says a warp's records are: the block that holds them and the
  // canonical offset of the warp's leading ContextSelect record inside it.
  // Stored frames may be compressed and occupy different file offsets.
  // Published for
  // the reason V1Reader publishes facts() -- spec-01 section 8 commits that
  // index retrieval agrees with a linear scan, and a check of that has to be
  // able to ask the index what it answered.
  //
  // NVTRC-E-ACCESS-MODE-UNAVAILABLE when the container carries no index.
  support::Status warp_location(WarpHandle handle, std::uint64_t* block_offset,
                                std::uint64_t* stream_offset) const;

  std::size_t block_count() const;

 private:
  struct IndexEntry {
    WarpKey key;
    std::uint64_t block_offset;
    std::uint64_t stream_offset;
    std::uint32_t stream_bytes;
    std::size_t frame_index;
    std::size_t relative_offset;
    std::size_t compact_offset;
    std::size_t compact_bytes;
    std::size_t compact_address_first;
    std::size_t compact_address_count;
  };

  struct FrameEntry {
    std::size_t stored_offset;
    std::uint32_t stored_bytes;
    std::uint32_t record_count;
    std::size_t warp_first;
    std::size_t warp_count;
    std::uint64_t canonical_block_offset;
    std::size_t canonical_bytes;
    bool validated;
  };

  struct CachedFrame {
    std::size_t frame_index;
    std::uint64_t last_use;
    std::size_t users;
    std::unique_ptr<v2::CompactDecodedFrame> decoded;
  };

  struct MappedStorage;

  // A run of records with no block header in it. The prologue is one span and
  // each block's payload is one span, so sequential replay is a walk over spans
  // and never has to recognise a block header mid-stream.
  struct Span {
    std::size_t begin;
    std::size_t end;
  };

  // An event that belongs to no warp, and the file offset the sequential walk
  // must reach before next() delivers it. spec-01 s.7.2 stores every such event
  // ahead of the blocks, so a LaunchEnd is stored before the rows of the launch
  // it ends; the schema order of s.3.6 puts those rows between the launch's
  // LaunchBegin and its LaunchEnd. Which of the two next() delivers is decided
  // from the indexed canonical ranges or from the flat-stream scan.
  struct DeferredEvent {
    std::size_t release;     // the walk position at which this event is due
    std::size_t payload_at;  // its record's payload; every type here is fixed-length
    std::uint8_t type;
  };

  support::Status read_header();
  support::Status open_backing(const std::string& origin);
  support::Status read_static_section();
  support::Status scan_dynamic_section();
  support::Status scan_lazy_prologue();
  support::Status scan_frame_directory();
  support::Status read_lazy_index();
  support::Status read_index();
  support::Status validate_decoded_frame(std::size_t frame_index,
                                         v2::CompactDecodedFrame* decoded);
  support::Status load_cached_frame(std::size_t frame_index, bool acquire,
                                    CachedFrame** out);
  void release_cached_frame(std::size_t frame_index);
  void trim_frame_cache();
  support::Status next_lazy(EventBatch* batch);
  support::Status decode_record_at(std::size_t at, std::size_t section_end, std::size_t* next_at,
                                   std::uint8_t* type, std::size_t* payload_at,
                                   std::size_t* payload_length) const;
  support::Status decode_record_from(const std::uint8_t* base, std::size_t at,
                                     std::size_t section_end, std::size_t* next_at,
                                     std::uint8_t* type, std::size_t* payload_at,
                                     std::size_t* payload_length) const;
  support::Status decode_compact_record_from(const std::uint8_t* base, std::size_t at,
                                             std::size_t section_end, std::size_t* next_at,
                                             std::size_t* canonical_bytes, std::uint8_t* type,
                                             std::size_t* payload_at,
                                             std::size_t* payload_length) const;
  support::Status validate_record(std::size_t at, std::uint8_t type, const std::uint8_t* payload,
                                  bool* is_instruction,
                                  const v2::CompactDecodedFrame* compact = nullptr,
                                  std::size_t* compact_address = nullptr);
  support::Status emit_record(std::uint8_t type, const std::uint8_t* payload, WarpHandle warp,
                              EventBatch* batch, bool* placed,
                              const v2::CompactDecodedFrame* compact = nullptr,
                              std::size_t* compact_address = nullptr);
  support::Status lookup_warp(const WarpKey& key, WarpHandle* out) const;
  support::Status append_global_event(std::uint8_t type, const std::uint8_t* payload);
  const std::uint8_t* data() const;
  std::size_t image_size() const;
  void place_deferred(const std::vector<IndexEntry>& runs);
  support::Status release_deferred(std::size_t reached, EventBatch* batch, bool* full);

  V1ReaderLimits limits_;
  support::Status limits_status_;
  support::Status status_;
  std::string origin_;
  std::unique_ptr<MappedStorage> mapped_;
  std::vector<std::uint8_t> bytes_;

  std::uint64_t static_offset_;
  std::uint64_t static_length_;
  std::uint64_t dynamic_offset_;
  std::uint64_t dynamic_length_;
  std::uint64_t prologue_length_;
  std::uint64_t index_offset_;
  std::uint64_t index_length_;
  std::uint64_t record_count_;
  std::uint64_t instruction_record_count_;
  std::uint32_t schema_version_;
  std::uint32_t block_count_;
  std::uint32_t index_entry_count_;
  std::uint8_t stages_[4];

  StaticTableStorage storage_;

  // In ascending key order, which is index order, which is handle order. One
  // vector and no separate sort, unlike the v1 reader: v1 numbers handles by
  // first appearance and needs a second ordering to resolve a ContextSelect,
  // while a v2 index is already sorted and a handle is a subscript into it.
  std::vector<IndexEntry> index_;
  std::vector<FrameEntry> frames_;
  std::vector<CachedFrame> frame_cache_;
  std::uint64_t frame_cache_clock_;
  std::vector<TraceEvent> global_events_;
  std::map<std::uint32_t, TraceEvent::LaunchBegin> launch_by_seq_;
  TraceReaderStats performance_stats_;
  std::uint64_t validated_records_;
  std::uint64_t validated_instruction_records_;
  std::size_t validated_frames_;
  std::uint64_t canonical_dynamic_end_;
  bool lazy_frames_;
  std::size_t lazy_frame_;
  std::size_t lazy_position_;
  std::size_t lazy_canonical_position_;
  std::size_t lazy_address_position_;

  std::vector<Span> spans_;
  std::size_t span_;
  std::size_t position_;
  WarpHandle context_warp_;
  bool have_context_;

  // In stored order, with non-decreasing canonical release offsets.
  // deferred_next_ is the first entry next() has not delivered.
  std::vector<DeferredEvent> deferred_;
  std::size_t deferred_next_;
};

}  // namespace trace
}  // namespace nvarchsim

#endif  // NVARCHSIM_TRACE_V2_READER_H
