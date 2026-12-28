#include "trace/v2_reader.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <limits>
#include <map>
#include <string>
#include <utility>

#include "support/diagnostic.h"
#include "trace/semantic_validation.h"
#include "trace/v1_layout.h"
#include "trace/v2/stage.h"
#include "trace/v2_layout.h"

namespace nvarchsim {
namespace trace {

struct V2Reader::MappedStorage {
  MappedStorage(int descriptor, const std::uint8_t* mapped, std::size_t bytes)
      : fd(descriptor), data(mapped), size(bytes) {}

  ~MappedStorage() {
    if (data != nullptr) {
      ::munmap(const_cast<std::uint8_t*>(data), size);
    }
    if (fd >= 0) {
      ::close(fd);
    }
  }

  int fd;
  const std::uint8_t* data;
  std::size_t size;
};

namespace {

namespace ids = support::diagnostic_id;

support::Status integrity(const std::string& detail) {
  return support::Status::error(ids::kIntegrity, detail);
}

support::Status reserved(const std::string& detail) {
  return support::Status::error(ids::kReservedValue, detail);
}

support::Status exceeded(const std::string& what, std::uint64_t value, std::uint64_t bound) {
  return support::Status::error(ids::kLimitExceeded, what + " is " + std::to_string(value) +
                                                         ", the configured bound is " +
                                                         std::to_string(bound));
}

bool all_zero(const std::uint8_t* at, std::size_t count) {
  for (std::size_t i = 0; i < count; ++i) {
    if (at[i] != 0) {
      return false;
    }
  }
  return true;
}

// The four record types spec-01 s.4.4 gives no warp identity. They are what the
// v2 layout stores in the prologue and what next_in_warp never emits.
bool belongs_to_no_warp(std::uint8_t type) {
  return type == v1::kTypeLaunchBegin || type == v1::kTypeLaunchEnd ||
         type == v1::kTypeMemcpyHtoD || type == v1::kTypeMemcpyDtoH ||
         type == v2::kTypeMemcpyHtoDWithOffset ||
         type == v2::kTypeMemcpyDtoHWithOffset;
}

bool memcpy_is_to_device(std::uint8_t type) {
  return type == v1::kTypeMemcpyHtoD ||
         type == v2::kTypeMemcpyHtoDWithOffset;
}

bool memcpy_has_offset(std::uint8_t type) {
  return type == v2::kTypeMemcpyHtoDWithOffset ||
         type == v2::kTypeMemcpyDtoHWithOffset;
}

bool warp_key_less(const WarpKey& a, const WarpKey& b) {
  if (a.launch_seq != b.launch_seq) {
    return a.launch_seq < b.launch_seq;
  }
  for (std::size_t i = 0; i < 3; ++i) {
    if (a.cta[i] != b.cta[i]) {
      return a.cta[i] < b.cta[i];
    }
  }
  return a.warp_in_cta < b.warp_in_cta;
}

bool warp_key_same(const WarpKey& a, const WarpKey& b) {
  return a.launch_seq == b.launch_seq && a.cta[0] == b.cta[0] && a.cta[1] == b.cta[1] &&
         a.cta[2] == b.cta[2] && a.warp_in_cta == b.warp_in_cta;
}

WarpKey read_warp_key(const std::uint8_t* payload) {
  WarpKey key;
  key.launch_seq = v1::load_u32(payload + v1::kContextSelectLaunchSeq);
  for (std::size_t i = 0; i < 3; ++i) {
    key.cta[i] = v1::load_u32(payload + v1::kContextSelectCta + 4 * i);
  }
  key.warp_in_cta = v1::load_u16(payload + v1::kContextSelectWarpInCta);
  return key;
}

std::string record_reference(std::size_t at) {
  return "the record at file offset " + std::to_string(at);
}

std::string key_text(const WarpKey& key) {
  return std::to_string(key.launch_seq) + "/" + std::to_string(key.cta[0]) + "," +
         std::to_string(key.cta[1]) + "," + std::to_string(key.cta[2]) + "/" +
         std::to_string(key.warp_in_cta);
}

// The cursor's eight words, spec-01 s.3.8. The seam fixes the size and leaves
// the meaning of every word to the reader, so the layout is stated here, where
// it is written and read, and nowhere else.
//
//   word 0  the warp handle, which is an index into the block index
//   word 1  decoded-frame index plus one; zero is never a valid frame
//   word 2  compact byte offset one past the warp's last record
//   word 3  one while the cursor owns the frame, zero after it reaches the end
//   word 4  compact byte offset of the next record
//   word 5  address descriptor of the next record
//   word 6  address descriptor one past the warp's last record
//   word 7  reserved, zero
//
// Every word is checked against the block index on each call. A cursor that was
// never filled fails at word 1 because frame indices are stored plus one.
constexpr std::size_t kCursorWarp = 0;
constexpr std::size_t kCursorBlockOffset = 1;
constexpr std::size_t kCursorStreamEnd = 2;
constexpr std::size_t kCursorReserved = 3;
constexpr std::size_t kCursorSubstreamFirst = 4;
constexpr std::size_t kCursorAddressFirst = 5;
constexpr std::size_t kCursorAddressEnd = 6;
constexpr std::size_t kCursorUnused = 7;
constexpr std::size_t kCursorWords = 8;
constexpr std::size_t kDecodedFrameCacheTarget = 8;
constexpr std::uint64_t kDecodedFrameCacheTargetBytes = 128ull << 20;

class CompactAddressReader {
 public:
  CompactAddressReader()
      : compact_(nullptr), shape_(nullptr), values_(nullptr), array_first_(0),
        remaining_lanes_(0), index_(0) {}

  support::Status begin(const v2::CompactDecodedFrame* compact,
                        std::size_t descriptor, std::size_t count) {
    if (compact == nullptr || count == 0 ||
        compact->address_shapes.size() != compact->address_values.size() ||
        descriptor >= compact->address_shapes.size()) {
      return integrity("a compact decoded frame has no address descriptor for an instruction");
    }
    compact_ = compact;
    shape_ = &compact->address_shapes[descriptor];
    values_ = &compact->address_values[descriptor];
    if (shape_->representation == v2::kCompactAddressAffine ||
        shape_->representation == v2::kCompactAddressRelative32) {
      if (static_cast<std::size_t>(__builtin_popcount(shape_->lane_mask)) != count) {
        return integrity("a compact lane mask disagrees with its instruction count");
      }
      if (shape_->representation == v2::kCompactAddressRelative32) {
        const std::size_t size = compact->relative_offsets.size();
        if (values_->primary > size || count > size - values_->primary) {
          return integrity("a compact relative address descriptor runs past its storage");
        }
        array_first_ = static_cast<std::size_t>(values_->primary);
      }
      remaining_lanes_ = shape_->lane_mask;
      return support::Status::ok();
    }
    if (shape_->representation != v2::kCompactAddressExplicit) {
      return integrity("a compact decoded address descriptor has an unknown representation");
    }
    if (shape_->lane_mask != 0 || shape_->allocation_id != 0 ||
        values_->stride_or_base != 0 ||
        compact->explicit_lanes.size() != compact->explicit_reserved.size() ||
        compact->explicit_lanes.size() != compact->explicit_allocations.size() ||
        compact->explicit_lanes.size() != compact->explicit_offsets.size()) {
      return integrity("a compact explicit address descriptor has inconsistent storage");
    }
    array_first_ = static_cast<std::size_t>(values_->primary);
    if (array_first_ > compact->explicit_lanes.size() ||
        count > compact->explicit_lanes.size() - array_first_) {
      return integrity("a compact explicit address descriptor runs past its storage");
    }
    return support::Status::ok();
  }

  void next(LaneAddress* address, std::uint8_t* reserved_byte) {
    if (shape_->representation != v2::kCompactAddressExplicit) {
      // begin() verified exactly one set bit per address, including sparse masks.
      address->lane = static_cast<std::uint8_t>(__builtin_ctz(remaining_lanes_));
      remaining_lanes_ &= remaining_lanes_ - 1;
      address->allocation_id = shape_->allocation_id;
      if (shape_->representation == v2::kCompactAddressAffine) {
        address->offset = values_->primary + values_->stride_or_base * index_;
      } else {
        address->offset = values_->stride_or_base + compact_->relative_offsets[array_first_ + index_];
      }
      *reserved_byte = 0;
    } else {
      const std::size_t at = array_first_ + index_;
      address->lane = compact_->explicit_lanes[at];
      address->allocation_id = compact_->explicit_allocations[at];
      address->offset = compact_->explicit_offsets[at];
      *reserved_byte = compact_->explicit_reserved[at];
    }
    ++index_;
  }

 private:
  const v2::CompactDecodedFrame* compact_;
  const v2::CompactAddressShape* shape_;
  const v2::CompactAddressValues* values_;
  std::size_t array_first_;
  std::uint32_t remaining_lanes_;
  std::size_t index_;
};

}  // namespace

V2Reader::V2Reader(const support::ConfigTree& config)
    : limits_(),
      limits_status_(load_v1_reader_limits(config, &limits_)),
      status_(support::Status::ok()),
      origin_(),
      mapped_(),
      bytes_(),
      static_offset_(0),
      static_length_(0),
      dynamic_offset_(0),
      dynamic_length_(0),
      prologue_length_(0),
      index_offset_(0),
      index_length_(0),
      record_count_(0),
      instruction_record_count_(0),
      schema_version_(0),
      block_count_(0),
      index_entry_count_(0),
      stages_(),
      storage_(),
      index_(),
      frames_(),
      frame_cache_(),
      frame_cache_clock_(0),
      global_events_(),
      launch_by_seq_(),
      performance_stats_(),
      validated_records_(0),
      validated_instruction_records_(0),
      validated_frames_(0),
      canonical_dynamic_end_(0),
      lazy_frames_(false),
      lazy_frame_(0),
      lazy_position_(0),
      lazy_canonical_position_(0),
      lazy_address_position_(0),
      spans_(),
      span_(0),
      position_(0),
      context_warp_(0),
      have_context_(false),
      deferred_(),
      deferred_next_(0) {
  for (std::size_t s = 0; s < v2::kStageCount; ++s) {
    stages_[s] = v2::kStageNull;
  }
  // Held until open(), as in the v1 reader: a constructor cannot return a
  // status and this project has no exceptions.
  if (!limits_status_.is_ok()) {
    status_ = limits_status_;
  }
}

V2Reader::~V2Reader() = default;

const std::uint8_t* V2Reader::data() const {
  return mapped_ ? mapped_->data : bytes_.data();
}

std::size_t V2Reader::image_size() const {
  return mapped_ ? mapped_->size : bytes_.size();
}

support::Status V2Reader::open(const std::string& path) {
  if (!limits_status_.is_ok()) {
    status_ = limits_status_;
    return status_;
  }
  const int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) {
    status_ = support::Status::error(ids::kFileUnreadable, "cannot open " + path + " for reading");
    return status_;
  }
  struct stat facts;
  if (::fstat(fd, &facts) != 0 || facts.st_size < 0) {
    ::close(fd);
    status_ = support::Status::error(ids::kFileUnreadable,
                                     "cannot determine the size of " + path);
    return status_;
  }
  const std::size_t size = static_cast<std::size_t>(facts.st_size);
  const std::uint8_t* mapped = nullptr;
  if (size != 0) {
    void* address = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (address == MAP_FAILED) {
      ::close(fd);
      status_ = support::Status::error(ids::kFileUnreadable,
                                       "cannot map " + path + " for reading");
      return status_;
    }
    mapped = static_cast<const std::uint8_t*>(address);
  }
  bytes_.clear();
  mapped_.reset(new MappedStorage(fd, mapped, size));
  return open_backing(path);
}

support::Status V2Reader::open_bytes(std::vector<std::uint8_t> bytes, const std::string& origin) {
  if (!limits_status_.is_ok()) {
    status_ = limits_status_;
    return status_;
  }
  mapped_.reset();
  bytes_ = std::move(bytes);
  return open_backing(origin);
}

support::Status V2Reader::open_backing(const std::string& origin) {
  origin_ = origin;
  index_.clear();
  frames_.clear();
  frame_cache_.clear();
  frame_cache_clock_ = 0;
  global_events_.clear();
  launch_by_seq_.clear();
  performance_stats_ = TraceReaderStats();
  performance_stats_.stored_bytes = image_size();
  validated_records_ = 0;
  validated_instruction_records_ = 0;
  validated_frames_ = 0;
  canonical_dynamic_end_ = 0;
  lazy_frames_ = false;
  lazy_frame_ = 0;
  lazy_position_ = 0;
  lazy_canonical_position_ = 0;
  lazy_address_position_ = 0;
  spans_.clear();
  deferred_.clear();
  deferred_next_ = 0;
  span_ = 0;
  position_ = 0;
  context_warp_ = 0;
  have_context_ = false;
  schema_version_ = 0;

  status_ = read_header();
  if (!status_.is_ok()) {
    return status_;
  }
  if (stages_[3] != v2::kStageNull) {
    lazy_frames_ = true;
    status_ = read_static_section();
    if (!status_.is_ok()) {
      return status_;
    }
    status_ = scan_lazy_prologue();
    if (!status_.is_ok()) {
      return status_;
    }
    status_ = scan_frame_directory();
    if (!status_.is_ok()) {
      return status_;
    }
    status_ = read_lazy_index();
    if (!status_.is_ok()) {
      return status_;
    }
    place_deferred(index_);
    deferred_next_ = 0;
    return status_;
  }

  // An index-null container exposes only sequential access. Rebuild its
  // canonical stream once so the existing flat-stream scan and cursor state
  // remain the one implementation of that access mode. Indexed containers
  // returned above and decode their independently framed payloads on demand.
  V2StageSelection selected;
  selected.substream_decomposition = stages_[0];
  selected.substream_transformation = stages_[1];
  selected.generic_compressor = stages_[2];
  selected.block_index = stages_[3];
  if (v2::stages_change_bytes(selected)) {
    std::vector<std::uint8_t> canonical;
    if (mapped_) {
      std::vector<std::uint8_t> stored(data(), data() + image_size());
      status_ = v2::stage_inverse(stored, &canonical);
    } else {
      status_ = v2::stage_inverse(bytes_, &canonical);
    }
    if (!status_.is_ok()) {
      return status_;
    }
    mapped_.reset();
    bytes_.swap(canonical);
    performance_stats_.canonical_bytes_materialized = image_size();
    performance_stats_.peak_canonical_bytes_materialized = image_size();
    performance_stats_.frames_decoded = block_count_;
    // read_header runs again because the rebuilt image states its own geometry,
    // and this time it is the null-stage geometry.
    status_ = read_header();
    if (!status_.is_ok()) {
      return status_;
    }
  }
  status_ = read_static_section();
  if (!status_.is_ok()) {
    return status_;
  }
  status_ = scan_dynamic_section();
  if (!status_.is_ok()) {
    return status_;
  }
  // After the scan and not before it. The scan is the authority on where each
  // warp's records are, because it framed them; the index is a claim about the
  // same thing, and read_index checks the claim against what was framed. That is
  // what makes "indexed retrieval agrees with a linear scan" a property of the
  // reader rather than of whichever container a check happened to use.
  status_ = read_index();
  if (!status_.is_ok()) {
    return status_;
  }
  span_ = 0;
  position_ = spans_.empty() ? 0 : spans_[0].begin;
  context_warp_ = 0;
  have_context_ = false;
  deferred_next_ = 0;
  return status_;
}

support::Status V2Reader::read_header() {
  const std::size_t size = image_size();
  if (size < v1::kHeaderSize + v1::kFooterSize) {
    return integrity("the file is " + std::to_string(size) +
                     " bytes, shorter than a 128-byte header and a 128-byte footer");
  }
  const std::uint8_t* base = data();

  for (std::size_t i = 0; i < sizeof(v1::kMagic); ++i) {
    if (base[v1::kHeaderMagic + i] != static_cast<std::uint8_t>(v1::kMagic[i])) {
      return support::Status::error(ids::kBadMagic,
                                    origin_ + " does not begin with \"NVTRC\\0\\0\\0\"");
    }
  }

  const std::uint32_t schema_version = v1::load_u32(base + v1::kHeaderSchemaVersion);
  if (!v2::supported_schema_version(schema_version)) {
    // The mirror of what the v1 reader answers for a v2 container, and spec-01
    // s.7.5 requires that one. A reader that fell back to the other encoding
    // would make the version field decorative.
    return support::Status::error(ids::kUnsupportedVersion,
                                  "schema_version is " + std::to_string(schema_version) +
                                      ", this reader implements " +
                                      std::to_string(v2::kSchemaVersion) + " and " +
                                      std::to_string(v2::kMemcpyOffsetSchemaVersion) + " and " +
                                      std::to_string(v2::kFunctionTargetSchemaVersion));
  }
  schema_version_ = schema_version;

  const std::uint32_t target_id = v1::load_u32(base + v1::kHeaderTargetId);
  if (target_id != limits_.accepted_target_id) {
    return support::Status::error(ids::kTargetMismatch,
                                  "target_id is " + std::to_string(target_id) +
                                      ", the configured reader accepts " +
                                      std::to_string(limits_.accepted_target_id));
  }
  if (!has_control_decoder(target_id)) {
    return support::Status::error(ids::kDecoderUnavailable,
                                  "this build has no control extractor for target " +
                                      std::to_string(target_id) +
                                      ", so the raw-word comparison of spec-01 s.6.3 cannot run");
  }

  for (std::size_t s = 0; s < v2::kStageCount; ++s) {
    stages_[s] = base[v2::kHeaderStageFirst + s];
  }
  // A stage selection is an enumeration, so a value outside the set this build
  // implements is a reserved value and not a corrupt file. The same table
  // decides here and in the writer: a container the writer would refuse to
  // produce and a container this reader refuses to open have to be the same set,
  // or one of the two is describing a file the other cannot see.
  V2StageSelection selected;
  selected.substream_decomposition = stages_[0];
  selected.substream_transformation = stages_[1];
  selected.generic_compressor = stages_[2];
  selected.block_index = stages_[3];
  const support::Status admitted = v2::validate_stage_selection(selected);
  if (!admitted.is_ok()) {
    return admitted;
  }
  const bool indexed = stages_[3] != v2::kStageNull;
  if (!all_zero(base + v2::kHeaderReserved, v2::kHeaderReservedBytes)) {
    return reserved("the header's reserved bytes at offset 120 are not zero");
  }

  static_offset_ = v1::load_u64(base + v1::kHeaderStaticOffset);
  static_length_ = v1::load_u64(base + v1::kHeaderStaticLength);
  dynamic_offset_ = v1::load_u64(base + v1::kHeaderDynamicOffset);
  dynamic_length_ = v1::load_u64(base + v1::kHeaderDynamicLength);
  prologue_length_ = v1::load_u64(base + v2::kHeaderPrologueLength);
  block_count_ = v1::load_u32(base + v2::kHeaderBlockCount);
  index_entry_count_ = v1::load_u32(base + v2::kHeaderIndexEntryCount);
  index_offset_ = v1::load_u64(base + v2::kHeaderIndexOffset);
  index_length_ = v1::load_u64(base + v2::kHeaderIndexLength);

  const std::uint64_t footer_at = size - v1::kFooterSize;
  if (static_offset_ != v1::kHeaderSize) {
    return integrity("static_offset is " + std::to_string(static_offset_) +
                     ", the static section begins immediately after the 128-byte header");
  }
  if (static_length_ > footer_at - static_offset_) {
    return integrity("the static section runs past the footer");
  }
  if (dynamic_offset_ != static_offset_ + static_length_) {
    return integrity("dynamic_offset is " + std::to_string(dynamic_offset_) +
                     ", the dynamic section begins where the static section ends, at " +
                     std::to_string(static_offset_ + static_length_));
  }
  if (dynamic_length_ > footer_at - dynamic_offset_) {
    return integrity("the dynamic section runs past the footer");
  }
  const std::uint64_t dynamic_end = dynamic_offset_ + dynamic_length_;

  if (!indexed) {
    if (dynamic_end != footer_at) {
      return integrity("the dynamic section ends at " + std::to_string(dynamic_end) +
                       " and the footer begins at " + std::to_string(footer_at) +
                       ", with no index stage selected to occupy what is between them");
    }
    if (index_entry_count_ != 0 || index_offset_ != 0 || index_length_ != 0) {
      return integrity("the block index stage is null and the header still states an index");
    }
    // A prologue length and a block count belong to the index stage in the
    // null-stage image and are zero there. In a stored image they are not the
    // index's: they are where the first frame begins and how many follow, which
    // a byte-changing stage needs whether or not the index was selected, because
    // the frames it wrote are not self-delimiting from the dynamic section alone.
    if (!v2::stages_change_bytes(selected) && (prologue_length_ != 0 || block_count_ != 0)) {
      return integrity("the block index stage is null, no byte-changing stage is selected, and the "
                       "header still states a prologue length or a block count");
    }
    if (prologue_length_ > dynamic_length_) {
      return integrity("prologue_length is " + std::to_string(prologue_length_) +
                       ", longer than the dynamic section's " + std::to_string(dynamic_length_));
    }
  } else {
    if (index_offset_ != dynamic_end) {
      return integrity("index_offset is " + std::to_string(index_offset_) +
                       ", the index begins where the dynamic section ends, at " +
                       std::to_string(dynamic_end));
    }
    if (index_offset_ + index_length_ != footer_at) {
      return integrity("the index ends at " + std::to_string(index_offset_ + index_length_) +
                       ", the footer begins at " + std::to_string(footer_at));
    }
    const std::uint64_t stated_index_length =
        static_cast<std::uint64_t>(index_entry_count_) * v2::kIndexEntrySize;
    if (index_length_ != stated_index_length) {
      return integrity("index_length is " + std::to_string(index_length_) + " and " +
                       std::to_string(index_entry_count_) + " entries of " +
                       std::to_string(v2::kIndexEntrySize) + " bytes state " +
                       std::to_string(stated_index_length));
    }
    if (prologue_length_ > dynamic_length_) {
      return integrity("prologue_length is " + std::to_string(prologue_length_) +
                       ", longer than the dynamic section's " + std::to_string(dynamic_length_));
    }
  }

  const std::uint8_t* footer = base + footer_at;
  for (std::size_t i = 0; i < sizeof(v1::kFooterMagic); ++i) {
    if (footer[v1::kFooterMagicOffset + i] != static_cast<std::uint8_t>(v1::kFooterMagic[i])) {
      return integrity("the last 128 bytes do not begin with \"NVTRCEND\", so the file has no "
                       "terminal footer");
    }
  }
  const std::uint32_t completion_state = v1::load_u32(footer + v1::kFooterCompletionState);
  if (completion_state != v1::kCompletionComplete) {
    return integrity("completion_state is " + std::to_string(completion_state) +
                     ", which states an incomplete artefact");
  }
  if (!all_zero(footer + v1::kFooterReserved, 4)) {
    return reserved("the footer's reserved bytes at offset 12 are not zero");
  }
  record_count_ = v1::load_u64(footer + v1::kFooterRecordCount);
  instruction_record_count_ = v1::load_u64(footer + v1::kFooterInstructionRecordCount);

  const std::uint64_t functions = v1::load_u32(base + v1::kHeaderFunctionCount);
  const std::uint64_t allocations = v1::load_u32(base + v1::kHeaderAllocationCount);
  const std::uint64_t instructions = v1::load_u32(base + v1::kHeaderInstructionCount);
  const std::uint64_t regions = v1::load_u32(base + v1::kHeaderSpinloopRegionCount);
  const std::uint64_t name_blob = v1::load_u32(base + v1::kHeaderNameBlobLength);
  if (functions > limits_.max_function_count) {
    return exceeded("function_count", functions, limits_.max_function_count);
  }
  if (allocations > limits_.max_allocation_count) {
    return exceeded("allocation_count", allocations, limits_.max_allocation_count);
  }
  if (instructions > limits_.max_instruction_rows) {
    return exceeded("instruction_count", instructions, limits_.max_instruction_rows);
  }
  if (record_count_ > limits_.max_total_records) {
    return exceeded("record_count", record_count_, limits_.max_total_records);
  }
  // A warp has at least its ContextSelect record, so the entry count is bounded
  // by the same configured record bound and the index needs no key of its own.
  // DR-0011 asks that every allocation the reader makes from the file be bounded
  // by the reader's configuration, not that every field get a bound named after
  // it.
  if (index_entry_count_ > limits_.max_total_records) {
    return exceeded("index_entry_count", index_entry_count_, limits_.max_total_records);
  }
  if (block_count_ > limits_.max_total_records) {
    return exceeded("block_count", block_count_, limits_.max_total_records);
  }

  const std::uint64_t stated = functions * v1::kFunctionRowSize +
                               allocations * v1::kAllocationRowSize +
                               instructions * v1::kInstructionRowSize +
                               regions * v1::kSpinloopRegionRowSize + name_blob;
  if (stated != static_length_) {
    return integrity("static_length is " + std::to_string(static_length_) +
                     ", the four counts and the name blob length state " + std::to_string(stated));
  }
  return support::Status::ok();
}

support::Status V2Reader::read_static_section() {
  const std::uint32_t schema_version =
      v1::load_u32(data() + v1::kHeaderSchemaVersion);
  return decode_static_section(data(), static_offset_,
                               StaticAllocationEncoding::V2MappingMetadata,
                               v2::schema_has_function_targets(schema_version)
                                   ? StaticFunctionEncoding::PerFunctionTarget
                                   : StaticFunctionEncoding::ContainerTarget,
                               &storage_,
                               limits_.accepted_target_id);
}

support::Status V2Reader::decode_record_at(std::size_t at, std::size_t section_end,
                                           std::size_t* next_at, std::uint8_t* type,
                                           std::size_t* payload_at,
                                           std::size_t* payload_length) const {
  return decode_record_from(data(), at, section_end, next_at, type,
                            payload_at, payload_length);
}

support::Status V2Reader::decode_record_from(const std::uint8_t* base,
                                             std::size_t at,
                                             std::size_t section_end,
                                             std::size_t* next_at,
                                             std::uint8_t* type,
                                             std::size_t* payload_at,
                                             std::size_t* payload_length) const {
  if (at + v1::kRecordHeaderSize > section_end) {
    return integrity(record_reference(at) +
                     " has no room for its two-byte header before its section ends");
  }
  *type = base[at + v1::kRecordType];
  const std::uint8_t length_class = base[at + v1::kRecordLengthClass];

  std::uint8_t expected_class = 0;
  if (!v2::class_of_type(*type, &expected_class)) {
    return support::Status::error(ids::kUnknownRecord,
                                  record_reference(at) + " has record type " +
                                      std::to_string(*type) +
                                      ", which this reader does not implement");
  }
  if (length_class >= v1::kFirstReservedClass) {
    return reserved(record_reference(at) + " has length class " + std::to_string(length_class) +
                    ", and 7 and above are reserved");
  }
  if (length_class != expected_class) {
    return reserved(record_reference(at) + " pairs type " + std::to_string(*type) +
                    " with length class " + std::to_string(length_class) +
                    ", which is not a pair in the spec-01 s.4.4 table");
  }

  *payload_at = at + v1::kRecordPayload;
  if (length_class == v1::kClassVariable) {
    std::size_t fixed = 0;
    std::size_t element = 0;
    v1::variable_shape_of_type(*type, &fixed, &element);
    if (*payload_at + fixed > section_end) {
      return integrity(record_reference(at) +
                       " is framed past the end of its section by its fixed part");
    }
    const std::size_t count_at = *type == v1::kTypeInstruction ? v1::kInstructionRecordAddrCount
                                                               : v1::kSpinloopRecordOperandCount;
    const std::size_t count = v1::load_u16(base + *payload_at + count_at);
    *payload_length = fixed + count * element;
  } else if (!v1::fixed_payload_length(length_class, payload_length)) {
    return reserved(record_reference(at) + " has length class " + std::to_string(length_class) +
                    ", which names no payload length");
  }

  const std::uint64_t record_bytes = v1::kRecordHeaderSize + *payload_length;
  if (record_bytes > limits_.max_record_length) {
    return exceeded(record_reference(at) + " length", record_bytes, limits_.max_record_length);
  }
  // Against the section end and not against the file's, so a record cannot run
  // from one block into the next. That is what makes a block independently
  // decodable, which is the property Stage 5 compresses a block against.
  if (*payload_at + *payload_length > section_end) {
    return integrity(record_reference(at) + " is framed " +
                     std::to_string(*payload_at + *payload_length - section_end) +
                     " bytes past the end of its section");
  }
  *next_at = *payload_at + *payload_length;
  return support::Status::ok();
}

support::Status V2Reader::decode_compact_record_from(
    const std::uint8_t* base, std::size_t at, std::size_t section_end,
    std::size_t* next_at, std::size_t* canonical_bytes, std::uint8_t* type,
    std::size_t* payload_at, std::size_t* payload_length) const {
  if (at + v1::kRecordHeaderSize > section_end) {
    return integrity(record_reference(at) +
                     " has no room for its two-byte header before its compact frame ends");
  }
  *type = base[at + v1::kRecordType];
  const std::uint8_t length_class = base[at + v1::kRecordLengthClass];
  std::uint8_t expected_class = 0;
  if (!v2::class_of_type(*type, &expected_class)) {
    return support::Status::error(ids::kUnknownRecord,
                                  record_reference(at) + " has record type " +
                                      std::to_string(*type) +
                                      ", which this reader does not implement");
  }
  if (length_class >= v1::kFirstReservedClass) {
    return reserved(record_reference(at) + " has length class " +
                    std::to_string(length_class) + ", and 7 and above are reserved");
  }
  if (length_class != expected_class) {
    return reserved(record_reference(at) + " pairs type " + std::to_string(*type) +
                    " with length class " + std::to_string(length_class) +
                    ", which is not a pair in the spec-01 s.4.4 table");
  }

  *payload_at = at + v1::kRecordPayload;
  std::size_t canonical_payload_length = 0;
  if (length_class == v1::kClassVariable) {
    std::size_t fixed = 0;
    std::size_t element = 0;
    v1::variable_shape_of_type(*type, &fixed, &element);
    if (*payload_at + fixed > section_end) {
      return integrity(record_reference(at) +
                       " is framed past the end of its compact frame by its fixed part");
    }
    const std::size_t count_at =
        *type == v1::kTypeInstruction ? v1::kInstructionRecordAddrCount
                                      : v1::kSpinloopRecordOperandCount;
    const std::size_t count = v1::load_u16(base + *payload_at + count_at);
    canonical_payload_length = fixed + count * element;
    *payload_length =
        *type == v1::kTypeInstruction ? fixed : canonical_payload_length;
  } else if (!v1::fixed_payload_length(length_class,
                                        &canonical_payload_length)) {
    return reserved(record_reference(at) + " has length class " +
                    std::to_string(length_class) + ", which names no payload length");
  } else {
    *payload_length = canonical_payload_length;
  }

  *canonical_bytes = v1::kRecordHeaderSize + canonical_payload_length;
  if (*canonical_bytes > limits_.max_record_length) {
    return exceeded(record_reference(at) + " length", *canonical_bytes,
                    limits_.max_record_length);
  }
  if (*payload_at + *payload_length > section_end) {
    return integrity(record_reference(at) + " is framed " +
                     std::to_string(*payload_at + *payload_length - section_end) +
                     " bytes past the end of its compact frame");
  }
  *next_at = *payload_at + *payload_length;
  return support::Status::ok();
}

support::Status V2Reader::validate_record(std::size_t at, std::uint8_t type,
                                          const std::uint8_t* payload,
                                          bool* is_instruction,
                                          const v2::CompactDecodedFrame* compact,
                                          std::size_t* compact_address) {
  *is_instruction = false;
  const StaticTables& tables = storage_.tables();
  switch (type) {
    case v1::kTypeLaunchBegin: {
      if (!all_zero(payload + v1::kLaunchBeginReserved, v1::kLaunchBeginReservedBytes)) {
        return reserved(record_reference(at) +
                        " is a LaunchBegin whose reserved bytes at payload offset 44 are not zero");
      }
      const std::uint32_t function_id = v1::load_u32(payload + v1::kLaunchBeginFunctionId);
      if (function_id >= tables.function_count) {
        return integrity(record_reference(at) + " launches function " +
                         std::to_string(function_id) +
                         ", which is not a row of the function table");
      }
      TraceEvent::LaunchBegin launch;
      launch.function_id = function_id;
      launch.launch_seq = v1::load_u32(payload + v1::kLaunchBeginLaunchSeq);
      for (std::size_t dimension = 0; dimension < 3; ++dimension) {
        launch.grid[dimension] =
            v1::load_u32(payload + v1::kLaunchBeginGrid + 4 * dimension);
        launch.block[dimension] =
            v1::load_u32(payload + v1::kLaunchBeginBlock + 4 * dimension);
      }
      launch.shared_bytes =
          v1::load_u32(payload + v1::kLaunchBeginSharedBytes);
      launch.stream = v1::load_u64(payload + v1::kLaunchBeginStream);
      LaunchGeometry geometry;
      return validate_launch_geometry(launch, record_reference(at), &geometry);
    }
    case v1::kTypeLaunchEnd:
      return support::Status::ok();
    case v1::kTypeContextSelect:
      if (!all_zero(payload + v1::kContextSelectReserved16, 2) ||
          !all_zero(payload + v1::kContextSelectReserved, v1::kContextSelectReservedBytes)) {
        return reserved(record_reference(at) +
                        " is a ContextSelect whose reserved bytes are not zero");
      }
      return support::Status::ok();
    case v1::kTypeMemcpyHtoD:
    case v1::kTypeMemcpyDtoH:
    case v2::kTypeMemcpyHtoDWithOffset:
    case v2::kTypeMemcpyDtoHWithOffset: {
      const bool has_offset = memcpy_has_offset(type);
      const std::uint32_t schema_version =
          v1::load_u32(data() + v1::kHeaderSchemaVersion);
      if (has_offset && !v2::schema_supports_memcpy_offset(schema_version)) {
        return reserved(record_reference(at) +
                        " uses an extended Memcpy record in schema version " +
                        std::to_string(schema_version));
      }
      if ((!has_offset && !all_zero(payload + v1::kMemcpyReserved, 4)) ||
          (has_offset &&
           (!all_zero(payload + v2::kMemcpyWithOffsetReserved32, 4) ||
            !all_zero(payload + v2::kMemcpyWithOffsetReserved,
                      v2::kMemcpyWithOffsetReservedBytes)))) {
        return reserved(record_reference(at) +
                        " is a Memcpy whose reserved bytes are not zero");
      }
      TraceEvent::Memcpy copy;
      copy.allocation_id = v1::load_u32(
          payload + (has_offset ? v2::kMemcpyWithOffsetAllocationId
                                : v1::kMemcpyAllocationId));
      copy.offset = has_offset
                        ? v1::load_u64(payload + v2::kMemcpyWithOffsetOffset)
                        : 0;
      copy.length = v1::load_u64(
          payload + (has_offset ? v2::kMemcpyWithOffsetLength
                                : v1::kMemcpyLength));
      return validate_memcpy_semantics(tables, copy, record_reference(at));
    }
    case v1::kTypeInstruction: {
      if (!all_zero(payload + v1::kInstructionRecordReserved, 2)) {
        return reserved(record_reference(at) +
                        " is an Instruction whose reserved bytes at payload offset 26 are not "
                        "zero");
      }
      *is_instruction = true;
      const std::uint32_t static_id = v1::load_u32(payload + v1::kInstructionRecordStaticId);
      if (static_id >= tables.instruction_count) {
        return integrity(record_reference(at) + " names instruction row " +
                         std::to_string(static_id) +
                         ", which is not a row of the instruction table");
      }
      const std::uint64_t active = v1::load_u64(payload + v1::kInstructionRecordActiveMask);
      const std::uint64_t predicated = v1::load_u64(payload + v1::kInstructionRecordPredicateMask);
      if ((active >> 32) != 0 || (predicated >> 32) != 0) {
        return support::Status::error(
            ids::kRangeLane, record_reference(at) + " carries a lane mask with a bit above lane 31");
      }
      const std::size_t addr_count = v1::load_u16(payload + v1::kInstructionRecordAddrCount);
      if (addr_count > limits_.max_addresses_per_record) {
        return exceeded(record_reference(at) + " address count", addr_count,
                        limits_.max_addresses_per_record);
      }
      CompactAddressReader compact_reader;
      if (compact != nullptr && addr_count != 0) {
        if (compact_address == nullptr) {
          return integrity("compact frame validation has no address position");
        }
        const support::Status begun =
            compact_reader.begin(compact, *compact_address, addr_count);
        if (!begun.is_ok()) {
          return begun;
        }
      }
      std::uint8_t previous_lane = 0;
      for (std::size_t a = 0; a < addr_count; ++a) {
        LaneAddress address;
        std::uint8_t address_reserved = 0;
        if (compact != nullptr) {
          compact_reader.next(&address, &address_reserved);
        } else {
          const std::uint8_t* element =
              payload + v1::kInstructionRecordFixed +
              a * v1::kAddressElementSize;
          address.lane = element[v1::kAddressLane];
          address_reserved = element[v1::kAddressReserved];
          address.allocation_id =
              v1::load_u16(element + v1::kAddressAllocationId);
          address.offset = v1::load_u64(element + v1::kAddressOffset);
        }
        if (address_reserved != 0) {
          return reserved(record_reference(at) + " address " + std::to_string(a) +
                          " has a non-zero reserved byte");
        }
        const std::uint8_t lane = address.lane;
        if (lane > 31) {
          return support::Status::error(ids::kRangeLane, record_reference(at) + " address " +
                                                             std::to_string(a) + " is at lane " +
                                                             std::to_string(lane));
        }
        if (a > 0 && lane <= previous_lane) {
          return support::Status::error(ids::kRangeLane,
                                        record_reference(at) +
                                            " addresses do not strictly ascend by lane at " +
                                            std::to_string(a));
        }
        previous_lane = lane;
        const std::size_t allocation = address.allocation_id;
        if (allocation >= tables.allocation_count) {
          return integrity(record_reference(at) + " address " + std::to_string(a) +
                           " names allocation " + std::to_string(allocation) +
                           ", which is not a row of the allocation table");
        }
      }
      if (compact != nullptr && addr_count != 0) {
        ++*compact_address;
      }
      return support::Status::ok();
    }
    case v1::kTypeSpinloopOperand: {
      // The record the v1 reader refuses. DR-0016 permits a captured operand
      // value only where the static declaration says one may appear, and the
      // declaration is the same in both encodings; what v2 adds is a record that
      // can carry the value, so this is where the rule finally has something to
      // check.
      if (!all_zero(payload + v1::kSpinloopRecordReserved, 2)) {
        return reserved(record_reference(at) +
                        " is a SpinloopOperand whose reserved bytes at payload offset 6 are not "
                        "zero");
      }
      const std::uint32_t static_id = v1::load_u32(payload + v1::kSpinloopRecordStaticId);
      if (static_id >= tables.instruction_count) {
        return integrity(record_reference(at) + " names instruction row " +
                         std::to_string(static_id) +
                         ", which is not a row of the instruction table");
      }
      std::uint64_t slot_bound = 0;
      std::string why_not;
      if (!v2::operand_bound_of_row(tables, tables.instructions[static_id], &slot_bound,
                                    &why_not)) {
        return integrity(record_reference(at) + " carries operand values for instruction row " +
                         std::to_string(static_id) + ", which " + why_not);
      }
      const std::size_t operand_count = v1::load_u16(payload + v1::kSpinloopRecordOperandCount);
      if (operand_count > v2::operand_record_bound(slot_bound)) {
        return reserved(record_reference(at) + " carries " + std::to_string(operand_count) +
                        " operand values and its role allows " + std::to_string(slot_bound) +
                        " per lane over " + std::to_string(v2::kOperandLanes) + " lanes");
      }
      std::uint8_t previous_lane = 0;
      std::uint8_t previous_slot = 0;
      for (std::size_t o = 0; o < operand_count; ++o) {
        const std::uint8_t* element =
            payload + v1::kSpinloopRecordFixed + o * v1::kOperandElementSize;
        const std::uint8_t lane = element[v1::kOperandElementLane];
        const std::uint8_t slot = element[v1::kOperandElementSlot];
        if (lane > 31) {
          return support::Status::error(ids::kRangeLane, record_reference(at) + " operand " +
                                                             std::to_string(o) + " is at lane " +
                                                             std::to_string(lane));
        }
        if (slot >= slot_bound) {
          return reserved(record_reference(at) + " operand " + std::to_string(o) + " is at slot " +
                          std::to_string(slot) + " and its role allows slots below " +
                          std::to_string(slot_bound));
        }
        if (o > 0 && !(lane > previous_lane || (lane == previous_lane && slot > previous_slot))) {
          return support::Status::error(ids::kRangeLane,
                                        record_reference(at) +
                                            " operands do not strictly ascend by lane and slot at " +
                                            std::to_string(o));
        }
        previous_lane = lane;
        previous_slot = slot;
      }
      return support::Status::ok();
    }
    default:
      return support::Status::error(ids::kUnknownRecord,
                                    record_reference(at) + " has record type " +
                                        std::to_string(type) +
                                        ", which this reader does not implement");
  }
}

support::Status V2Reader::append_global_event(std::uint8_t type,
                                              const std::uint8_t* payload) {
  TraceEvent event = {};
  EventBatch batch = {};
  batch.events = &event;
  batch.event_capacity = 1;
  bool placed = false;
  const support::Status emitted = emit_record(type, payload, 0, &batch, &placed);
  if (!emitted.is_ok()) {
    return emitted;
  }
  if (!placed) {
    return integrity("a global trace event did not fit in a one-event batch");
  }
  if (event.kind == EventKind::LaunchBegin &&
      !launch_by_seq_.insert(std::make_pair(event.launch_begin.launch_seq,
                                            event.launch_begin)).second) {
    return integrity("the prologue repeats LaunchBegin for launch " +
                     std::to_string(event.launch_begin.launch_seq));
  }
  global_events_.push_back(event);
  return support::Status::ok();
}

support::Status V2Reader::scan_lazy_prologue() {
  const std::size_t begin = static_cast<std::size_t>(dynamic_offset_);
  const std::size_t end = begin + static_cast<std::size_t>(prologue_length_);
  std::size_t at = begin;
  while (at < end) {
    std::uint8_t type = 0;
    std::size_t payload_at = 0;
    std::size_t payload_length = 0;
    std::size_t next_at = 0;
    const support::Status framed =
        decode_record_at(at, end, &next_at, &type, &payload_at,
                         &payload_length);
    if (!framed.is_ok()) {
      return framed;
    }
    if (!belongs_to_no_warp(type)) {
      return integrity(record_reference(at) +
                       " is stored in the global-event prologue and belongs to a warp");
    }
    bool is_instruction = false;
    const support::Status valid =
        validate_record(at, type, data() + payload_at, &is_instruction);
    if (!valid.is_ok()) {
      return valid;
    }
    const support::Status appended =
        append_global_event(type, data() + payload_at);
    if (!appended.is_ok()) {
      return appended;
    }
    if (type == v1::kTypeLaunchEnd) {
      const std::uint32_t launch_seq =
          v1::load_u32(data() + payload_at + v1::kLaunchEndLaunchSeq);
      if (launch_by_seq_.find(launch_seq) == launch_by_seq_.end()) {
        return integrity(record_reference(at) + " is a LaunchEnd with no LaunchBegin");
      }
    }
    DeferredEvent held;
    held.release = at;
    held.payload_at = payload_at;
    held.type = type;
    deferred_.push_back(held);
    ++validated_records_;
    at = next_at;
  }
  return support::Status::ok();
}

support::Status V2Reader::scan_frame_directory() {
  const std::size_t dynamic_end =
      static_cast<std::size_t>(dynamic_offset_ + dynamic_length_);
  std::size_t at = static_cast<std::size_t>(dynamic_offset_ + prologue_length_);
  std::size_t warp_first = 0;
  std::uint64_t records = validated_records_;
  const std::size_t expected_substreams =
      stages_[0] == v2::kStageNull ? 1u : v2::kSubstreamCount;

  frames_.reserve(block_count_);
  for (std::size_t f = 0; f < block_count_; ++f) {
    if (at + v2::kBlockHeaderSize > dynamic_end) {
      return integrity("frame " + std::to_string(f) +
                       " has no room for its header before the dynamic section ends");
    }
    const std::uint8_t* header = data() + at;
    const std::uint32_t stored_bytes =
        v1::load_u32(header + v2::kBlockBytes);
    if (stored_bytes < v2::kBlockHeaderSize || stored_bytes > dynamic_end - at) {
      return integrity("frame " + std::to_string(f) + " states " +
                       std::to_string(stored_bytes) +
                       " bytes outside the dynamic section");
    }
    if (!all_zero(header + v2::kBlockReserved, 2)) {
      return reserved("frame " + std::to_string(f) +
                      " has a non-zero reserved field in its header");
    }
    const std::uint16_t substreams =
        v1::load_u16(header + v2::kBlockSubstreamCount);
    if (substreams != expected_substreams) {
      return integrity("frame " + std::to_string(f) + " states " +
                       std::to_string(substreams) + " substreams and the selected "
                       "decomposition states " + std::to_string(expected_substreams));
    }
    std::size_t payload_bytes = 0;
    for (std::size_t s = 0; s < v2::kBlockSubstreamSlots; ++s) {
      const std::uint32_t length =
          v1::load_u32(header + v2::kBlockSubstreamLength + 4 * s);
      if (s >= substreams && length != 0) {
        return integrity("frame " + std::to_string(f) +
                         " states a length for an absent substream");
      }
      payload_bytes += length;
    }
    if (payload_bytes != stored_bytes - v2::kBlockHeaderSize) {
      return integrity("frame " + std::to_string(f) +
                       " substream lengths do not fill its payload");
    }

    FrameEntry frame;
    frame.stored_offset = at;
    frame.stored_bytes = stored_bytes;
    frame.record_count = v1::load_u32(header + v2::kBlockRecordCount);
    frame.warp_first = warp_first;
    frame.warp_count = v1::load_u32(header + v2::kBlockWarpCount);
    frame.canonical_block_offset = 0;
    frame.canonical_bytes = 0;
    frame.validated = false;
    if (frame.warp_count == 0 || frame.warp_count > frame.record_count) {
      return integrity("frame " + std::to_string(f) + " states " +
                       std::to_string(frame.warp_count) + " warp runs and " +
                       std::to_string(frame.record_count) + " records");
    }
    warp_first += frame.warp_count;
    records += frame.record_count;
    if (records > record_count_) {
      return integrity("frame record counts exceed the footer record count");
    }
    frames_.push_back(frame);
    at += stored_bytes;
  }
  if (at != dynamic_end) {
    return integrity("the frame directory ends at " + std::to_string(at) +
                     " and the dynamic section ends at " +
                     std::to_string(dynamic_end));
  }
  if (warp_first != index_entry_count_) {
    return integrity("frame headers state " + std::to_string(warp_first) +
                     " warp runs and the index states " +
                     std::to_string(index_entry_count_));
  }
  if (records != record_count_) {
    return integrity("frame headers and the prologue state " +
                     std::to_string(records) + " records and the footer states " +
                     std::to_string(record_count_));
  }
  return support::Status::ok();
}

support::Status V2Reader::read_lazy_index() {
  index_.reserve(index_entry_count_);
  const std::uint8_t* base = data();
  for (std::size_t i = 0; i < index_entry_count_; ++i) {
    const std::uint8_t* encoded =
        base + static_cast<std::size_t>(index_offset_) + i * v2::kIndexEntrySize;
    if (!all_zero(encoded + v2::kIndexReserved, 2)) {
      return reserved("index entry " + std::to_string(i) +
                      " has a non-zero reserved field");
    }
    IndexEntry entry;
    entry.key.launch_seq = v1::load_u32(encoded + v2::kIndexLaunchSeq);
    for (std::size_t d = 0; d < 3; ++d) {
      entry.key.cta[d] = v1::load_u32(encoded + v2::kIndexCta + 4 * d);
    }
    entry.key.warp_in_cta = v1::load_u16(encoded + v2::kIndexWarpInCta);
    entry.stream_bytes = v1::load_u32(encoded + v2::kIndexStreamBytes);
    entry.block_offset = v1::load_u64(encoded + v2::kIndexBlockOffset);
    entry.stream_offset = v1::load_u64(encoded + v2::kIndexStreamOffset);
    entry.frame_index = 0;
    entry.relative_offset = 0;
    entry.compact_offset = 0;
    entry.compact_bytes = 0;
    entry.compact_address_first = 0;
    entry.compact_address_count = 0;
    if (entry.stream_bytes == 0) {
      return integrity("index entry " + std::to_string(i) +
                       " states an empty warp run");
    }
    if (i > 0 && !warp_key_less(index_.back().key, entry.key)) {
      return integrity("index entries do not strictly ascend by warp key at entry " +
                       std::to_string(i));
    }
    if (launch_by_seq_.find(entry.key.launch_seq) == launch_by_seq_.end()) {
      return integrity("index entry " + std::to_string(i) +
                       " names a launch with no LaunchBegin");
    }
    index_.push_back(entry);
  }

  std::size_t handle = 0;
  std::uint64_t canonical_block = dynamic_offset_ + prologue_length_;
  for (std::size_t f = 0; f < frames_.size(); ++f) {
    FrameEntry& frame = frames_[f];
    frame.canonical_block_offset = canonical_block;
    std::uint64_t expected_stream = canonical_block + v2::kBlockHeaderSize;
    for (std::size_t w = 0; w < frame.warp_count; ++w, ++handle) {
      IndexEntry& entry = index_[handle];
      if (entry.block_offset != canonical_block ||
          entry.stream_offset != expected_stream) {
        return integrity("index entry " + std::to_string(handle) + " puts warp " +
                         key_text(entry.key) + " at block " +
                         std::to_string(entry.block_offset) + ", offset " +
                         std::to_string(entry.stream_offset) +
                         ", and its records are at block " +
                         std::to_string(canonical_block) + ", offset " +
                         std::to_string(expected_stream));
      }
      entry.frame_index = f;
      entry.relative_offset = static_cast<std::size_t>(
          entry.stream_offset - canonical_block - v2::kBlockHeaderSize);
      expected_stream += entry.stream_bytes;
    }
    frame.canonical_bytes = static_cast<std::size_t>(expected_stream - canonical_block);
    canonical_block = expected_stream;
  }
  if (handle != index_.size()) {
    return integrity("the frame directory did not consume every index entry");
  }
  canonical_dynamic_end_ = canonical_block;
  return support::Status::ok();
}

support::Status V2Reader::scan_dynamic_section() {
  const std::uint8_t* base = data();
  const bool indexed = stages_[3] != v2::kStageNull;
  const std::size_t dynamic_begin = static_cast<std::size_t>(dynamic_offset_);
  const std::size_t dynamic_end = static_cast<std::size_t>(dynamic_offset_ + dynamic_length_);

  // Every span is a run of records with no block header inside it, so the walk
  // below never has to recognise a block header mid-stream and a record can be
  // framed against its own span's end.
  std::vector<std::uint64_t> span_block;  // the block each span belongs to, 0 for the prologue
  std::vector<std::size_t> span_header;   // where that block's header is, 0 for the prologue
  if (!indexed) {
    spans_.push_back(Span{dynamic_begin, dynamic_end});
    span_block.push_back(0);
    span_header.push_back(0);
  } else {
    const std::size_t prologue_end = dynamic_begin + static_cast<std::size_t>(prologue_length_);
    spans_.push_back(Span{dynamic_begin, prologue_end});
    span_block.push_back(0);
    span_header.push_back(0);
    std::size_t at = prologue_end;
    for (std::uint32_t b = 0; b < block_count_; ++b) {
      if (at + v2::kBlockHeaderSize > dynamic_end) {
        return integrity("block " + std::to_string(b) + " at file offset " + std::to_string(at) +
                         " has no room for its 32-byte header before the dynamic section ends");
      }
      const std::uint8_t* header = base + at;
      const std::uint32_t block_bytes = v1::load_u32(header + v2::kBlockBytes);
      if (block_bytes < v2::kBlockHeaderSize ||
          static_cast<std::uint64_t>(at) + block_bytes > dynamic_end) {
        return integrity("block " + std::to_string(b) + " states " + std::to_string(block_bytes) +
                         " bytes at file offset " + std::to_string(at) +
                         ", which does not fit between its header and the end of the dynamic "
                         "section");
      }
      if (!all_zero(header + v2::kBlockReserved, 2)) {
        return reserved("block " + std::to_string(b) +
                        " has a non-zero reserved field in its header");
      }
      const std::uint16_t substreams = v1::load_u16(header + v2::kBlockSubstreamCount);
      if (substreams != 1) {
        return reserved("block " + std::to_string(b) + " states " + std::to_string(substreams) +
                        " substreams, and a null substream decomposition writes exactly one");
      }
      const std::uint32_t payload_bytes =
          block_bytes - static_cast<std::uint32_t>(v2::kBlockHeaderSize);
      if (v1::load_u32(header + v2::kBlockSubstreamLength) != payload_bytes) {
        return integrity("block " + std::to_string(b) + " states a first substream of " +
                         std::to_string(v1::load_u32(header + v2::kBlockSubstreamLength)) +
                         " bytes and its header and length state " +
                         std::to_string(payload_bytes));
      }
      for (std::size_t s = 1; s < v2::kBlockSubstreamSlots; ++s) {
        if (v1::load_u32(header + v2::kBlockSubstreamLength + 4 * s) != 0) {
          return reserved("block " + std::to_string(b) + " states a length for substream " +
                          std::to_string(s) + ", which a null substream decomposition does not "
                                              "write");
        }
      }
      spans_.push_back(Span{at + v2::kBlockHeaderSize, at + block_bytes});
      span_block.push_back(at);
      span_header.push_back(at);
      at += block_bytes;
    }
    if (at != dynamic_end) {
      return integrity("the " + std::to_string(block_count_) + " blocks end at " +
                       std::to_string(at) + " and the dynamic section ends at " +
                       std::to_string(dynamic_end));
    }
  }

  std::vector<IndexEntry> observed;  // one per warp run, in stream order
  std::uint64_t records = 0;
  std::uint64_t instruction_records = 0;
  std::map<std::uint32_t, TraceEvent::LaunchBegin> launches;

  for (std::size_t s = 0; s < spans_.size(); ++s) {
    // A run never crosses a block boundary, so the context is dropped at every
    // span start. That forces a block to begin with a ContextSelect record,
    // which is what lets a cursor start at a block and know whose records it is
    // reading.
    bool have_context = false;
    WarpKey context_key = {};
    std::size_t open_run = observed.size();  // == observed.size() means none is open
    std::uint32_t span_records = 0;
    std::uint32_t span_runs = 0;
    std::size_t at = spans_[s].begin;
    while (at < spans_[s].end) {
      std::uint8_t type = 0;
      std::size_t payload_at = 0;
      std::size_t payload_length = 0;
      std::size_t next_at = 0;
      const support::Status framed =
          decode_record_at(at, spans_[s].end, &next_at, &type, &payload_at, &payload_length);
      if (!framed.is_ok()) {
        return framed;
      }
      const std::uint8_t* payload = base + payload_at;
      ++records;
      ++span_records;
      if (records > limits_.max_total_records) {
        return exceeded("the record count", records, limits_.max_total_records);
      }

      if ((type == v1::kTypeInstruction || type == v1::kTypeSpinloopOperand) && !have_context) {
        return integrity(record_reference(at) +
                         " belongs to a warp and no ContextSelect record precedes it in its "
                         "block, so it names no warp");
      }
      bool is_instruction = false;
      const support::Status valid = validate_record(at, type, payload, &is_instruction);
      if (!valid.is_ok()) {
        return valid;
      }
      if (is_instruction) {
        ++instruction_records;
      }

      if (type == v1::kTypeLaunchBegin) {
        TraceEvent::LaunchBegin launch;
        launch.function_id =
            v1::load_u32(payload + v1::kLaunchBeginFunctionId);
        launch.launch_seq =
            v1::load_u32(payload + v1::kLaunchBeginLaunchSeq);
        for (std::size_t dimension = 0; dimension < 3; ++dimension) {
          launch.grid[dimension] =
              v1::load_u32(payload + v1::kLaunchBeginGrid + 4 * dimension);
          launch.block[dimension] =
              v1::load_u32(payload + v1::kLaunchBeginBlock + 4 * dimension);
        }
        launch.shared_bytes =
            v1::load_u32(payload + v1::kLaunchBeginSharedBytes);
        launch.stream = v1::load_u64(payload + v1::kLaunchBeginStream);
        if (!launches.insert(std::make_pair(launch.launch_seq, launch)).second) {
          return integrity(record_reference(at) +
                           " repeats LaunchBegin for launch " +
                           std::to_string(launch.launch_seq));
        }
      } else if (type == v1::kTypeContextSelect) {
        context_key = read_warp_key(payload);
      } else if (type == v1::kTypeInstruction ||
                 type == v1::kTypeSpinloopOperand) {
        const std::map<std::uint32_t, TraceEvent::LaunchBegin>::const_iterator launch =
            launches.find(context_key.launch_seq);
        if (launch == launches.end()) {
          return integrity(record_reference(at) +
                           " belongs to a warp whose launch has no LaunchBegin");
        }
        const std::uint32_t static_id = v1::load_u32(
            payload + (type == v1::kTypeInstruction
                           ? v1::kInstructionRecordStaticId
                           : v1::kSpinloopRecordStaticId));
        if (type == v1::kTypeSpinloopOperand) {
          const support::Status row = validate_static_row_launch(
              storage_.tables(), launch->second, static_id,
              record_reference(at));
          if (!row.is_ok()) {
            return row;
          }
        } else {
          TraceEvent::Instruction instruction;
          instruction.warp = 0;
          instruction.static_id = static_id;
          instruction.warp_ordinal =
              v1::load_u32(payload + v1::kInstructionRecordWarpOrdinal);
          instruction.active_mask = static_cast<std::uint32_t>(
              v1::load_u64(payload + v1::kInstructionRecordActiveMask));
          instruction.predicate_mask = static_cast<std::uint32_t>(
              v1::load_u64(payload + v1::kInstructionRecordPredicateMask));
          instruction.addr_first = 0;
          instruction.addr_count =
              v1::load_u16(payload + v1::kInstructionRecordAddrCount);
          const support::Status instruction_status =
              validate_instruction_semantics(storage_.tables(), launch->second,
                                             instruction, record_reference(at));
          if (!instruction_status.is_ok()) {
            return instruction_status;
          }
          for (std::size_t address_index = 0;
               address_index < instruction.addr_count; ++address_index) {
            const std::uint8_t* element =
                payload + v1::kInstructionRecordFixed +
                address_index * v1::kAddressElementSize;
            LaneAddress address;
            address.lane = element[v1::kAddressLane];
            address.allocation_id =
                v1::load_u16(element + v1::kAddressAllocationId);
            address.offset = v1::load_u64(element + v1::kAddressOffset);
            const support::Status address_status =
                validate_lane_address_semantics(
                    storage_.tables(), launch->second, instruction, address,
                    record_reference(at) + " address " +
                        std::to_string(address_index));
            if (!address_status.is_ok()) {
              return address_status;
            }
          }
        }
      }

      if (belongs_to_no_warp(type)) {
        // Collected in stored order and released by place_deferred below. The
        // release starts as the record's own position, which is where a memcpy
        // and a launch record with no warp run of its own stay.
        //
        // For every selection and not only for the ones without an index. next()
        // is sequential mode, which spec-01 s.3.8 requires of every reader, and
        // it delivers the whole stream: the block index changes where a record
        // is stored and which second access mode the container offers, and it
        // does not change what a sequential drain of it means.
        DeferredEvent held;
        held.release = at;
        held.payload_at = payload_at;
        held.type = type;
        deferred_.push_back(held);
        const support::Status appended = append_global_event(type, payload);
        if (!appended.is_ok()) {
          return appended;
        }
      }

      if (type == v1::kTypeContextSelect) {
        if (open_run != observed.size()) {
          observed[open_run].stream_bytes =
              static_cast<std::uint32_t>(at - observed[open_run].stream_offset);
        }
        IndexEntry entry;
        entry.key = read_warp_key(payload);
        entry.block_offset = span_block[s];
        entry.stream_offset = at;
        entry.stream_bytes = 0;
        entry.frame_index = 0;
        entry.relative_offset = 0;
        entry.compact_offset = 0;
        entry.compact_bytes = 0;
        entry.compact_address_first = 0;
        entry.compact_address_count = 0;
        open_run = observed.size();
        observed.push_back(entry);
        ++span_runs;
        have_context = true;
      }
      at = next_at;
    }
    if (open_run != observed.size()) {
      observed[open_run].stream_bytes =
          static_cast<std::uint32_t>(spans_[s].end - observed[open_run].stream_offset);
    }
    if (indexed && s > 0) {
      const std::uint8_t* header = base + span_header[s];
      const std::uint32_t stated_records = v1::load_u32(header + v2::kBlockRecordCount);
      const std::uint32_t stated_warps = v1::load_u32(header + v2::kBlockWarpCount);
      if (stated_records != span_records) {
        return integrity("the block at file offset " + std::to_string(span_header[s]) +
                         " states " + std::to_string(stated_records) + " records and holds " +
                         std::to_string(span_records));
      }
      if (stated_warps != span_runs) {
        return integrity("the block at file offset " + std::to_string(span_header[s]) +
                         " states " + std::to_string(stated_warps) + " warp runs and holds " +
                         std::to_string(span_runs));
      }
    }
  }

  if (records != record_count_) {
    return integrity("the footer states " + std::to_string(record_count_) +
                     " records and the dynamic section holds " + std::to_string(records));
  }
  if (instruction_records != instruction_record_count_) {
    return integrity("the footer states " + std::to_string(instruction_record_count_) +
                     " instruction records and the dynamic section holds " +
                     std::to_string(instruction_records));
  }

  // Before the sort, because a run's launch and its extent are read from the
  // stream order the scan just walked and a flat stream may hold more than one
  // run for a warp, which the deduplication below drops.
  place_deferred(observed);

  std::stable_sort(observed.begin(), observed.end(),
                   [](const IndexEntry& a, const IndexEntry& b) {
                     return warp_key_less(a.key, b.key);
                   });
  index_.clear();
  for (std::size_t i = 0; i < observed.size(); ++i) {
    if (i > 0 && warp_key_same(observed[i - 1].key, observed[i].key)) {
      if (indexed) {
        // One entry per warp is what makes a handle an entry index, so a second
        // run for a warp would leave one of the two unreachable through the
        // index while a linear scan still found both.
        return integrity("warp " + key_text(observed[i].key) +
                         " has more than one run in the dynamic section, and a block index names "
                         "one run per warp");
      }
      continue;  // a flat stream may return to a warp; the key set is what matters
    }
    index_.push_back(observed[i]);
  }
  return support::Status::ok();
}

support::Status V2Reader::validate_decoded_frame(
    std::size_t frame_index, v2::CompactDecodedFrame* decoded) {
  FrameEntry& frame = frames_[frame_index];
  if (frame.validated) {
    return support::Status::ok();
  }
  if (frame.canonical_bytes !=
      v2::kBlockHeaderSize + decoded->canonical_record_bytes) {
    return integrity("decoded frame " + std::to_string(frame_index) + " holds " +
                     std::to_string(decoded->canonical_record_bytes) +
                     " record bytes and its index range states " +
                     std::to_string(frame.canonical_bytes - v2::kBlockHeaderSize));
  }
  if (decoded->address_shapes.size() != decoded->address_values.size() ||
      decoded->explicit_lanes.size() != decoded->explicit_reserved.size() ||
      decoded->explicit_lanes.size() != decoded->explicit_allocations.size() ||
      decoded->explicit_lanes.size() != decoded->explicit_offsets.size()) {
    return integrity("decoded frame " + std::to_string(frame_index) +
                     " has inconsistent compact address arrays");
  }

  const std::vector<std::uint8_t>& records = decoded->records;
  std::size_t compact_at = 0;
  std::size_t canonical_at = 0;
  std::size_t address_at = 0;
  std::size_t explicit_used = 0;
  std::size_t relative_used = 0;
  std::size_t runs = 0;
  std::uint64_t record_count = 0;
  std::uint64_t instruction_count = 0;
  bool have_context = false;
  std::size_t open_handle = frame.warp_first;
  WarpKey context_key = {};
  // Record labels are diagnostic-only. Prefix one to the returned detail only
  // after the semantic check fails.
  const std::string no_context;
  while (compact_at < records.size()) {
    std::uint8_t type = 0;
    std::size_t payload_at = 0;
    std::size_t payload_length = 0;
    std::size_t next_at = 0;
    std::size_t canonical_record_bytes = 0;
    const support::Status framed = decode_compact_record_from(
        records.data(), compact_at, records.size(), &next_at,
        &canonical_record_bytes, &type, &payload_at, &payload_length);
    if (!framed.is_ok()) {
      return framed;
    }
    const std::size_t absolute_at = static_cast<std::size_t>(
        frame.canonical_block_offset + v2::kBlockHeaderSize + canonical_at);
    const std::uint8_t* payload = records.data() + payload_at;
    ++record_count;

    if (belongs_to_no_warp(type)) {
      return integrity("decoded frame " + std::to_string(frame_index) +
                       " contains a global event outside the prologue");
    }
    if ((type == v1::kTypeInstruction || type == v1::kTypeSpinloopOperand) &&
        !have_context) {
      return integrity(record_reference(absolute_at) +
                       " belongs to a warp and no ContextSelect precedes it in the frame");
    }
    const std::size_t record_address = address_at;
    bool is_instruction = false;
    const support::Status valid =
        validate_record(absolute_at, type, payload, &is_instruction, decoded,
                        &address_at);
    if (!valid.is_ok()) {
      return valid;
    }
    if (is_instruction) {
      ++instruction_count;
      const std::size_t addr_count =
          v1::load_u16(payload + v1::kInstructionRecordAddrCount);
      if (addr_count != 0) {
        const auto representation = decoded->address_shapes[record_address].representation;
        const auto first = decoded->address_values[record_address].primary;
        if (representation == v2::kCompactAddressExplicit) {
          if (first != explicit_used) {
            return integrity("a compact explicit address descriptor is out of record order");
          }
          explicit_used += addr_count;
        } else if (representation == v2::kCompactAddressRelative32) {
          if (first != relative_used) {
            return integrity("a compact relative address descriptor is out of record order");
          }
          relative_used += addr_count;
        }
      }
    }

    if (type == v1::kTypeContextSelect) {
      if (have_context) {
        IndexEntry& previous = index_[open_handle];
        const std::uint64_t bytes =
            frame.canonical_block_offset + v2::kBlockHeaderSize + canonical_at -
            previous.stream_offset;
        if (bytes != previous.stream_bytes) {
          return integrity("decoded warp " + key_text(previous.key) + " occupies " +
                           std::to_string(bytes) + " bytes and its index entry states " +
                           std::to_string(previous.stream_bytes));
        }
        previous.compact_bytes = compact_at - previous.compact_offset;
        previous.compact_address_count =
            address_at - previous.compact_address_first;
        ++open_handle;
      }
      if (runs >= frame.warp_count || open_handle >= index_.size()) {
        return integrity("decoded frame " + std::to_string(frame_index) +
                         " contains more warp runs than its header states");
      }
      IndexEntry& expected = index_[open_handle];
      context_key = read_warp_key(payload);
      if (!warp_key_same(context_key, expected.key) ||
          expected.relative_offset != canonical_at) {
        return integrity("decoded frame " + std::to_string(frame_index) +
                         " disagrees with index entry " +
                         std::to_string(open_handle));
      }
      expected.compact_offset = compact_at;
      expected.compact_address_first = address_at;
      have_context = true;
      ++runs;
    } else {
      const std::map<std::uint32_t, TraceEvent::LaunchBegin>::const_iterator launch =
          launch_by_seq_.find(context_key.launch_seq);
      if (launch == launch_by_seq_.end()) {
        return integrity(record_reference(absolute_at) +
                         " belongs to a warp whose launch has no LaunchBegin");
      }
      const std::uint32_t static_id = v1::load_u32(
          payload + (type == v1::kTypeInstruction
                         ? v1::kInstructionRecordStaticId
                         : v1::kSpinloopRecordStaticId));
      if (type == v1::kTypeSpinloopOperand) {
        const support::Status row = validate_static_row_launch(
            storage_.tables(), launch->second, static_id,
            record_reference(absolute_at));
        if (!row.is_ok()) {
          return row;
        }
      } else if (type == v1::kTypeInstruction) {
        TraceEvent::Instruction instruction;
        instruction.warp = static_cast<WarpHandle>(open_handle);
        instruction.static_id = static_id;
        instruction.warp_ordinal =
            v1::load_u32(payload + v1::kInstructionRecordWarpOrdinal);
        instruction.active_mask = static_cast<std::uint32_t>(
            v1::load_u64(payload + v1::kInstructionRecordActiveMask));
        instruction.predicate_mask = static_cast<std::uint32_t>(
            v1::load_u64(payload + v1::kInstructionRecordPredicateMask));
        instruction.addr_first = 0;
        instruction.addr_count =
            v1::load_u16(payload + v1::kInstructionRecordAddrCount);
        const support::Status instruction_status = validate_instruction_semantics(
            storage_.tables(), launch->second, instruction, no_context);
        if (!instruction_status.is_ok()) {
          return support::Status::error(
              instruction_status.identifier(),
              record_reference(absolute_at) + instruction_status.detail());
        }
        CompactAddressReader addresses;
        if (instruction.addr_count != 0) {
          const support::Status begun =
              addresses.begin(decoded, record_address,
                              instruction.addr_count);
          if (!begun.is_ok()) {
            return begun;
          }
        }
        for (std::size_t address_index = 0;
             address_index < instruction.addr_count; ++address_index) {
          LaneAddress address;
          std::uint8_t reserved_byte = 0;
          addresses.next(&address, &reserved_byte);
          const support::Status address_status = validate_lane_address_semantics(
              storage_.tables(), launch->second, instruction, address,
              no_context);
          if (!address_status.is_ok()) {
            return support::Status::error(
                address_status.identifier(),
                record_reference(absolute_at) + " address " +
                    std::to_string(address_index) + address_status.detail());
          }
        }
      }
    }
    compact_at = next_at;
    canonical_at += canonical_record_bytes;
  }

  if (have_context) {
    IndexEntry& last = index_[open_handle];
    const std::uint64_t bytes =
        frame.canonical_block_offset + v2::kBlockHeaderSize + canonical_at -
        last.stream_offset;
    if (bytes != last.stream_bytes) {
      return integrity("decoded warp " + key_text(last.key) + " occupies " +
                       std::to_string(bytes) + " bytes and its index entry states " +
                       std::to_string(last.stream_bytes));
    }
    last.compact_bytes = compact_at - last.compact_offset;
    last.compact_address_count = address_at - last.compact_address_first;
  }
  if (canonical_at != decoded->canonical_record_bytes ||
      address_at != decoded->address_shapes.size() ||
      relative_used != decoded->relative_offsets.size() ||
      explicit_used != decoded->explicit_lanes.size()) {
    return integrity("decoded frame " + std::to_string(frame_index) +
                     " has inconsistent compact and canonical extents");
  }
  if (runs != frame.warp_count || record_count != frame.record_count) {
    return integrity("decoded frame " + std::to_string(frame_index) + " holds " +
                     std::to_string(runs) + " warp runs and " +
                     std::to_string(record_count) + " records; its header states " +
                     std::to_string(frame.warp_count) + " and " +
                     std::to_string(frame.record_count));
  }

  frame.validated = true;
  ++validated_frames_;
  validated_records_ += record_count;
  validated_instruction_records_ += instruction_count;
  if (validated_frames_ == frames_.size()) {
    if (validated_records_ != record_count_) {
      return integrity("decoded frames and prologue hold " +
                       std::to_string(validated_records_) +
                       " records and the footer states " +
                       std::to_string(record_count_));
    }
    if (validated_instruction_records_ != instruction_record_count_) {
      return integrity("decoded frames hold " +
                       std::to_string(validated_instruction_records_) +
                       " instruction records and the footer states " +
                       std::to_string(instruction_record_count_));
    }
  }
  return support::Status::ok();
}

support::Status V2Reader::load_cached_frame(std::size_t frame_index, bool acquire,
                                            CachedFrame** out) {
  ++frame_cache_clock_;
  for (std::size_t i = 0; i < frame_cache_.size(); ++i) {
    if (frame_cache_[i].frame_index == frame_index) {
      frame_cache_[i].last_use = frame_cache_clock_;
      if (acquire) {
        ++frame_cache_[i].users;
      }
      ++performance_stats_.frame_cache_hits;
      *out = &frame_cache_[i];
      return support::Status::ok();
    }
  }

  std::unique_ptr<v2::CompactDecodedFrame> decoded(
      new v2::CompactDecodedFrame());
  const support::Status decoded_status = v2::stage_inverse_frame_compact(
      data(), image_size(), frames_[frame_index].stored_offset, decoded.get());
  if (!decoded_status.is_ok()) {
    return decoded_status;
  }
  const FrameEntry& directory = frames_[frame_index];
  if (decoded->stored_bytes != directory.stored_bytes ||
      decoded->warp_count != directory.warp_count ||
      decoded->record_count != directory.record_count) {
    return integrity("decoded frame metadata disagrees with its directory entry");
  }
  const support::Status valid = validate_decoded_frame(frame_index, decoded.get());
  if (!valid.is_ok()) {
    return valid;
  }

  const std::uint64_t decoded_bytes = decoded->decoded_bytes();
  performance_stats_.peak_canonical_bytes_materialized = std::max(
      performance_stats_.peak_canonical_bytes_materialized,
      performance_stats_.canonical_bytes_materialized +
          decoded->transient_canonical_bytes);
  performance_stats_.peak_compact_decoded_bytes = std::max(
      performance_stats_.peak_compact_decoded_bytes,
      performance_stats_.compact_decoded_bytes + decoded_bytes);
  performance_stats_.peak_decoded_frames = std::max<std::uint64_t>(
      performance_stats_.peak_decoded_frames, frame_cache_.size() + 1u);

  std::size_t slot = frame_cache_.size();
  if (frame_cache_.size() >= kDecodedFrameCacheTarget) {
    std::uint64_t oldest = std::numeric_limits<std::uint64_t>::max();
    for (std::size_t i = 0; i < frame_cache_.size(); ++i) {
      if (frame_cache_[i].users == 0 && frame_cache_[i].last_use < oldest) {
        oldest = frame_cache_[i].last_use;
        slot = i;
      }
    }
  }
  if (slot == frame_cache_.size()) {
    CachedFrame cached;
    cached.frame_index = frame_index;
    cached.last_use = frame_cache_clock_;
    cached.users = acquire ? 1u : 0u;
    cached.decoded = std::move(decoded);
    frame_cache_.push_back(std::move(cached));
    slot = frame_cache_.size() - 1;
  } else {
    performance_stats_.compact_decoded_bytes -=
        frame_cache_[slot].decoded->decoded_bytes();
    frame_cache_[slot].frame_index = frame_index;
    frame_cache_[slot].last_use = frame_cache_clock_;
    frame_cache_[slot].users = acquire ? 1u : 0u;
    frame_cache_[slot].decoded = std::move(decoded);
  }
  ++performance_stats_.frames_decoded;
  performance_stats_.compact_decoded_bytes +=
      frame_cache_[slot].decoded->decoded_bytes();
  trim_frame_cache();
  for (std::size_t i = 0; i < frame_cache_.size(); ++i) {
    if (frame_cache_[i].frame_index == frame_index) {
      *out = &frame_cache_[i];
      return support::Status::ok();
    }
  }
  return integrity("the decoded-frame cache evicted the frame being loaded");
}

void V2Reader::release_cached_frame(std::size_t frame_index) {
  for (std::size_t i = 0; i < frame_cache_.size(); ++i) {
    if (frame_cache_[i].frame_index == frame_index && frame_cache_[i].users > 0) {
      --frame_cache_[i].users;
      trim_frame_cache();
      return;
    }
  }
}

void V2Reader::trim_frame_cache() {
  while (frame_cache_.size() > kDecodedFrameCacheTarget ||
         (frame_cache_.size() > 1 &&
          performance_stats_.compact_decoded_bytes >
              kDecodedFrameCacheTargetBytes)) {
    std::size_t victim = frame_cache_.size();
    std::uint64_t oldest = std::numeric_limits<std::uint64_t>::max();
    for (std::size_t i = 0; i < frame_cache_.size(); ++i) {
      if (frame_cache_[i].users == 0 && frame_cache_[i].last_use < oldest) {
        oldest = frame_cache_[i].last_use;
        victim = i;
      }
    }
    if (victim == frame_cache_.size()) {
      return;
    }
    performance_stats_.compact_decoded_bytes -=
        frame_cache_[victim].decoded->decoded_bytes();
    frame_cache_.erase(frame_cache_.begin() +
                       static_cast<std::ptrdiff_t>(victim));
  }
}

// Where next() delivers each event that belongs to no warp.
//
// spec-01 s.7.2 stores them all ahead of the blocks, so the stored order of a
// two-launch container is
//
//   LB1 LE1 LB2 LE2 | run(1,0,0) run(1,0,1) run(1,1,0) | run(2,0,0)
//
// and a caller reading that stream as it is delivered would see LaunchEnd
// before every row of the launch it ends. The stored position is a layout
// choice s.7.2 is entitled to make; what the L1 seam delivers is the schema
// order of s.3.6, in which a launch's rows lie between its LaunchBegin and its
// LaunchEnd. The two are reconciled here, on the read side, so no byte of any
// selection moves.
//
//   LB1 | run(1,0,0) run(1,0,1) run(1,1,0) | LE1 LB2 | run(2,0,0) | LE2
//
// A LaunchBegin is released where the first run of its launch begins, a
// LaunchEnd where the last run of its launch ends, and a memcpy -- or a launch
// record for a launch with no run at all -- where it is stored. The releases are
// then taken as a running maximum in stored order. That is what keeps steps 3
// and 4 of the s.7.5 conformance procedure, which compare launches elementwise
// and memcpys elementwise, true of what is delivered and not only of what is
// stored: a record can be moved later but never past one stored after it.
//
// For every selection. An earlier form of this reader ran the placement only
// when no block index was selected, on the reading that with an index the two
// access modes divide the stream: next() carrying the envelope and next_in_warp
// carrying the rows. That reading is not what this reader implements and not
// what spec-01 s.3.8 permits -- next() is sequential mode over the whole stream,
// and it is how nvas-size measures a container and how the s.7.5 conformance
// procedure drains one. The consequence of the exemption was that an indexed
// container read sequentially delivered LaunchEnd before the first row of its
// launch, which model::ReplayDelivery counts as rows_before_launch: the Stage 5
// gemm_tile32 container replayed through the region filter, whose reader answers
// false to supports_warp_access and is therefore read sequentially, reported
// 89376 rows before the launch, no rows delivered, no warps launched and one
// cycle, with no fault. Two containers of one run, certified equal by s.7.5,
// have to reach a sequential caller as the same event stream; the index stage is
// not licensed to change that.
void V2Reader::place_deferred(const std::vector<IndexEntry>& runs) {
  if (deferred_.empty()) {
    return;
  }
  struct LaunchExtent {
    std::uint32_t launch_seq;
    std::size_t first_begin;
    std::size_t last_end;
  };
  // One per launch that has a run, and a launch count is bounded by the run
  // count, which the scan has already held under max_total_records.
  std::vector<LaunchExtent> extents;
  for (std::size_t r = 0; r < runs.size(); ++r) {
    const std::size_t begin = static_cast<std::size_t>(runs[r].stream_offset);
    const std::size_t end = begin + runs[r].stream_bytes;
    std::size_t slot = 0;
    while (slot < extents.size() && extents[slot].launch_seq != runs[r].key.launch_seq) {
      ++slot;
    }
    if (slot == extents.size()) {
      LaunchExtent added;
      added.launch_seq = runs[r].key.launch_seq;
      added.first_begin = begin;
      added.last_end = end;
      extents.push_back(added);
      continue;
    }
    if (begin < extents[slot].first_begin) {
      extents[slot].first_begin = begin;
    }
    if (end > extents[slot].last_end) {
      extents[slot].last_end = end;
    }
  }

  const std::uint8_t* base = data();
  std::size_t reached = 0;
  for (std::size_t i = 0; i < deferred_.size(); ++i) {
    DeferredEvent& held = deferred_[i];
    if (held.type == v1::kTypeLaunchBegin || held.type == v1::kTypeLaunchEnd) {
      const std::size_t field =
          held.type == v1::kTypeLaunchBegin ? v1::kLaunchBeginLaunchSeq : v1::kLaunchEndLaunchSeq;
      const std::uint32_t launch_seq = v1::load_u32(base + held.payload_at + field);
      for (std::size_t e = 0; e < extents.size(); ++e) {
        if (extents[e].launch_seq != launch_seq) {
          continue;
        }
        held.release = held.type == v1::kTypeLaunchBegin ? extents[e].first_begin
                                                         : extents[e].last_end;
        break;
      }
    }
    if (held.release < reached) {
      held.release = reached;
    }
    reached = held.release;
  }
}

support::Status V2Reader::release_deferred(std::size_t reached, EventBatch* batch, bool* full) {
  *full = false;
  const std::uint8_t* base = data();
  while (deferred_next_ < deferred_.size() && deferred_[deferred_next_].release <= reached) {
    bool placed = false;
    // Warp handle 0 is passed and not read: none of the four types carries one,
    // and none carries a side array either, so this cannot fail on capacity for
    // anything but the event itself.
    const support::Status emitted =
        emit_record(deferred_[deferred_next_].type, base + deferred_[deferred_next_].payload_at, 0,
                    batch, &placed);
    if (!emitted.is_ok()) {
      return emitted;
    }
    if (!placed) {
      *full = true;
      return support::Status::ok();
    }
    ++deferred_next_;
  }
  return support::Status::ok();
}

support::Status V2Reader::read_index() {
  if (stages_[3] == v2::kStageNull) {
    return support::Status::ok();
  }
  const std::uint8_t* base = data();
  if (index_entry_count_ != index_.size()) {
    return integrity("the index states " + std::to_string(index_entry_count_) +
                     " entries and the dynamic section holds " + std::to_string(index_.size()) +
                     " warp runs");
  }
  for (std::size_t i = 0; i < index_.size(); ++i) {
    const std::uint8_t* entry =
        base + static_cast<std::size_t>(index_offset_) + i * v2::kIndexEntrySize;
    if (!all_zero(entry + v2::kIndexReserved, 2)) {
      return reserved("index entry " + std::to_string(i) + " has a non-zero reserved field");
    }
    WarpKey key;
    key.launch_seq = v1::load_u32(entry + v2::kIndexLaunchSeq);
    for (std::size_t d = 0; d < 3; ++d) {
      key.cta[d] = v1::load_u32(entry + v2::kIndexCta + 4 * d);
    }
    key.warp_in_cta = v1::load_u16(entry + v2::kIndexWarpInCta);
    const IndexEntry& scanned = index_[i];
    // Entries are compared against the scan in ascending key order, so this also
    // decides that the file's entries ascend: an entry out of order names a warp
    // the scan put elsewhere in the order and fails here.
    if (!warp_key_same(key, scanned.key)) {
      return integrity("index entry " + std::to_string(i) + " names warp " + key_text(key) +
                       " and the dynamic section's warps in ascending key order put " +
                       key_text(scanned.key) + " there");
    }
    if (v1::load_u64(entry + v2::kIndexBlockOffset) != scanned.block_offset ||
        v1::load_u64(entry + v2::kIndexStreamOffset) != scanned.stream_offset ||
        v1::load_u32(entry + v2::kIndexStreamBytes) != scanned.stream_bytes) {
      return integrity("index entry " + std::to_string(i) + " puts warp " + key_text(key) +
                       " at block " + std::to_string(v1::load_u64(entry + v2::kIndexBlockOffset)) +
                       ", offset " + std::to_string(v1::load_u64(entry + v2::kIndexStreamOffset)) +
                       " for " + std::to_string(v1::load_u32(entry + v2::kIndexStreamBytes)) +
                       " bytes, and its records are at block " +
                       std::to_string(scanned.block_offset) + ", offset " +
                       std::to_string(scanned.stream_offset) + " for " +
                       std::to_string(scanned.stream_bytes) + " bytes");
    }
  }
  return support::Status::ok();
}

support::Status V2Reader::lookup_warp(const WarpKey& key, WarpHandle* out) const {
  const std::vector<IndexEntry>::const_iterator found =
      std::lower_bound(index_.begin(), index_.end(), key,
                       [](const IndexEntry& entry, const WarpKey& probe) {
                         return warp_key_less(entry.key, probe);
                       });
  if (found == index_.end() || !warp_key_same(found->key, key)) {
    return integrity("a ContextSelect record names a warp the open-time scan did not see");
  }
  *out = static_cast<WarpHandle>(found - index_.begin());
  return support::Status::ok();
}

const StaticTables& V2Reader::statics() const { return storage_.tables(); }

std::size_t V2Reader::warp_count() const { return index_.size(); }

WarpKey V2Reader::warp_key(WarpHandle handle) const {
  if (handle >= index_.size()) {
    WarpKey empty;
    empty.launch_seq = 0;
    empty.cta[0] = 0;
    empty.cta[1] = 0;
    empty.cta[2] = 0;
    empty.warp_in_cta = 0;
    return empty;
  }
  return index_[handle].key;
}

support::Status V2Reader::emit_record(std::uint8_t type, const std::uint8_t* payload,
                                      WarpHandle warp, EventBatch* batch, bool* placed,
                                      const v2::CompactDecodedFrame* compact,
                                      std::size_t* compact_address) {
  *placed = false;
  if (batch->event_count == batch->event_capacity) {
    return support::Status::ok();
  }
  std::size_t addrs_needed = 0;
  std::size_t operands_needed = 0;
  if (type == v1::kTypeInstruction) {
    addrs_needed = v1::load_u16(payload + v1::kInstructionRecordAddrCount);
  } else if (type == v1::kTypeSpinloopOperand) {
    operands_needed = v1::load_u16(payload + v1::kSpinloopRecordOperandCount);
  }
  if (batch->addr_count + addrs_needed > batch->addr_capacity) {
    if (batch->event_count != 0) {
      return support::Status::ok();
    }
    // An empty batch that still cannot hold one record's addresses would
    // otherwise be returned with no events, which a caller cannot tell from the
    // end of the stream. The bound the caller has to size against is the
    // configured maximum, so that is what the detail names.
    return exceeded("the caller's address capacity of " + std::to_string(batch->addr_capacity) +
                        " against one record's",
                    addrs_needed, limits_.max_addresses_per_record);
  }
  if (batch->operand_count + operands_needed > batch->operand_capacity) {
    if (batch->event_count != 0) {
      return support::Status::ok();
    }
    // The operand count has no configured bound and needs none: it is bounded by
    // the region's declared operand_count, which validate_static_tables holds at
    // six or fewer, so the number the caller must size against is stated in the
    // static tables it already has.
    return support::Status::error(
        ids::kLimitExceeded,
        "the caller's operand array holds " + std::to_string(batch->operand_capacity) +
            " operands and one record carries " + std::to_string(operands_needed));
  }

  CompactAddressReader compact_addresses;
  if (compact != nullptr && addrs_needed != 0) {
    if (compact_address == nullptr) {
      return integrity("compact record emission has no address position");
    }
    const support::Status begun =
        compact_addresses.begin(compact, *compact_address, addrs_needed);
    if (!begun.is_ok()) {
      return begun;
    }
  }

  TraceEvent& event = batch->events[batch->event_count];
  switch (type) {
    case v1::kTypeLaunchBegin:
      event.kind = EventKind::LaunchBegin;
      event.launch_begin.function_id = v1::load_u32(payload + v1::kLaunchBeginFunctionId);
      event.launch_begin.launch_seq = v1::load_u32(payload + v1::kLaunchBeginLaunchSeq);
      for (std::size_t d = 0; d < 3; ++d) {
        event.launch_begin.grid[d] = v1::load_u32(payload + v1::kLaunchBeginGrid + 4 * d);
        event.launch_begin.block[d] = v1::load_u32(payload + v1::kLaunchBeginBlock + 4 * d);
      }
      event.launch_begin.shared_bytes = v1::load_u32(payload + v1::kLaunchBeginSharedBytes);
      event.launch_begin.stream = v1::load_u64(payload + v1::kLaunchBeginStream);
      break;
    case v1::kTypeLaunchEnd:
      event.kind = EventKind::LaunchEnd;
      event.launch_end.launch_seq = v1::load_u32(payload + v1::kLaunchEndLaunchSeq);
      break;
    case v1::kTypeMemcpyHtoD:
    case v1::kTypeMemcpyDtoH:
    case v2::kTypeMemcpyHtoDWithOffset:
    case v2::kTypeMemcpyDtoHWithOffset: {
      const bool has_offset = memcpy_has_offset(type);
      event.kind = memcpy_is_to_device(type) ? EventKind::MemcpyHtoD
                                             : EventKind::MemcpyDtoH;
      event.memcpy.allocation_id = v1::load_u32(
          payload + (has_offset ? v2::kMemcpyWithOffsetAllocationId
                                : v1::kMemcpyAllocationId));
      event.memcpy.offset = has_offset
                                ? v1::load_u64(
                                      payload + v2::kMemcpyWithOffsetOffset)
                                : 0;
      event.memcpy.length = v1::load_u64(
          payload + (has_offset ? v2::kMemcpyWithOffsetLength
                                : v1::kMemcpyLength));
      break;
    }
    case v1::kTypeInstruction: {
      event.kind = EventKind::Instruction;
      event.instruction.warp = warp;
      event.instruction.static_id = v1::load_u32(payload + v1::kInstructionRecordStaticId);
      event.instruction.warp_ordinal = v1::load_u32(payload + v1::kInstructionRecordWarpOrdinal);
      event.instruction.active_mask =
          static_cast<std::uint32_t>(v1::load_u64(payload + v1::kInstructionRecordActiveMask));
      event.instruction.predicate_mask =
          static_cast<std::uint32_t>(v1::load_u64(payload + v1::kInstructionRecordPredicateMask));
      event.instruction.addr_first = static_cast<std::uint32_t>(batch->addr_count);
      event.instruction.addr_count = static_cast<std::uint16_t>(addrs_needed);
      for (std::size_t a = 0; a < addrs_needed; ++a) {
        LaneAddress& address = batch->addrs[batch->addr_count + a];
        if (compact != nullptr) {
          std::uint8_t reserved_byte = 0;
          compact_addresses.next(&address, &reserved_byte);
        } else {
          const std::uint8_t* element =
              payload + v1::kInstructionRecordFixed +
              a * v1::kAddressElementSize;
          address.lane = element[v1::kAddressLane];
          address.allocation_id =
              v1::load_u16(element + v1::kAddressAllocationId);
          address.offset = v1::load_u64(element + v1::kAddressOffset);
        }
      }
      batch->addr_count += addrs_needed;
      if (compact != nullptr && addrs_needed != 0) {
        ++*compact_address;
      }
      break;
    }
    case v1::kTypeSpinloopOperand: {
      event.kind = EventKind::SpinloopOperand;
      event.spinloop_operand.warp = warp;
      event.spinloop_operand.static_id = v1::load_u32(payload + v1::kSpinloopRecordStaticId);
      event.spinloop_operand.operand_first = static_cast<std::uint32_t>(batch->operand_count);
      event.spinloop_operand.operand_count = static_cast<std::uint16_t>(operands_needed);
      for (std::size_t o = 0; o < operands_needed; ++o) {
        const std::uint8_t* element =
            payload + v1::kSpinloopRecordFixed + o * v1::kOperandElementSize;
        LaneOperand& operand = batch->operands[batch->operand_count + o];
        operand.lane = element[v1::kOperandElementLane];
        operand.slot = element[v1::kOperandElementSlot];
        operand.value = v1::load_u64(element + v1::kOperandElementValue);
      }
      batch->operand_count += operands_needed;
      break;
    }
    default:
      return support::Status::error(ids::kUnknownRecord,
                                    "a record type the scan admitted reached the decode, which "
                                    "does not implement it");
  }
  ++batch->event_count;
  *placed = true;
  return support::Status::ok();
}

support::Status V2Reader::next_lazy(EventBatch* batch) {
  while (lazy_frame_ < frames_.size()) {
    CachedFrame* cached = nullptr;
    const support::Status loaded = load_cached_frame(lazy_frame_, false, &cached);
    if (!loaded.is_ok()) {
      return loaded;
    }
    const FrameEntry& frame = frames_[lazy_frame_];
    const v2::CompactDecodedFrame* decoded = cached->decoded.get();
    while (lazy_position_ < decoded->records.size()) {
      const std::size_t reached = static_cast<std::size_t>(
          frame.canonical_block_offset + v2::kBlockHeaderSize +
          lazy_canonical_position_);
      bool full = false;
      const support::Status due = release_deferred(reached, batch, &full);
      if (!due.is_ok() || full) {
        return due;
      }

      std::uint8_t type = 0;
      std::size_t payload_at = 0;
      std::size_t payload_length = 0;
      std::size_t next_at = 0;
      std::size_t canonical_record_bytes = 0;
      const support::Status framed = decode_compact_record_from(
          decoded->records.data(), lazy_position_, decoded->records.size(),
          &next_at, &canonical_record_bytes, &type, &payload_at,
          &payload_length);
      if (!framed.is_ok()) {
        return framed;
      }
      const std::uint8_t* payload = decoded->records.data() + payload_at;
      if (type == v1::kTypeContextSelect) {
        WarpHandle handle = 0;
        const support::Status found = lookup_warp(read_warp_key(payload), &handle);
        if (!found.is_ok()) {
          return found;
        }
        context_warp_ = handle;
        have_context_ = true;
        lazy_position_ = next_at;
        lazy_canonical_position_ += canonical_record_bytes;
        continue;
      }
      if (!have_context_) {
        return integrity("a decoded frame record has no active warp context");
      }
      bool placed = false;
      const support::Status emitted =
          emit_record(type, payload, context_warp_, batch, &placed, decoded,
                      &lazy_address_position_);
      if (!emitted.is_ok()) {
        return emitted;
      }
      if (!placed) {
        return support::Status::ok();
      }
      lazy_position_ = next_at;
      lazy_canonical_position_ += canonical_record_bytes;
    }
    if (lazy_canonical_position_ != decoded->canonical_record_bytes ||
        lazy_address_position_ != decoded->address_shapes.size()) {
      return integrity("a sequential compact-frame walk ended at inconsistent extents");
    }
    ++lazy_frame_;
    lazy_position_ = 0;
    lazy_canonical_position_ = 0;
    lazy_address_position_ = 0;
    have_context_ = false;
  }

  bool full = false;
  return release_deferred(static_cast<std::size_t>(canonical_dynamic_end_), batch, &full);
}

support::Status V2Reader::next(EventBatch* batch) {
  batch->event_count = 0;
  batch->addr_count = 0;
  batch->operand_count = 0;
  if (!status_.is_ok()) {
    return status_;
  }
  if (batch->event_capacity == 0) {
    return support::Status::error(ids::kLimitExceeded,
                                  "the caller's batch has capacity for no events at all");
  }
  if (lazy_frames_) {
    status_ = next_lazy(batch);
    return status_;
  }
  const std::uint8_t* base = data();
  // Every event deferred_ holds is one this walk must skip, or it would be
  // delivered twice. The list holds every record that belongs to no warp, for
  // every stage selection, which is what place_deferred states.

  while (span_ < spans_.size()) {
    if (position_ >= spans_[span_].end) {
      ++span_;
      if (span_ < spans_.size()) {
        position_ = spans_[span_].begin;
        have_context_ = false;
      }
      continue;
    }
    bool full = false;
    const support::Status due = release_deferred(position_, batch, &full);
    if (!due.is_ok()) {
      status_ = due;
      return status_;
    }
    if (full) {
      return support::Status::ok();
    }
    std::uint8_t type = 0;
    std::size_t payload_at = 0;
    std::size_t payload_length = 0;
    std::size_t next_at = 0;
    // The scan at open() already framed and validated every record, so this
    // cannot fail; it is called again rather than remembering every offset,
    // because a position per record is proportional to the stream and the whole
    // point of a reader is that the stream does not have to be held.
    const support::Status framed = decode_record_at(position_, spans_[span_].end, &next_at, &type,
                                                    &payload_at, &payload_length);
    if (!framed.is_ok()) {
      status_ = framed;
      return status_;
    }
    const std::uint8_t* payload = base + payload_at;

    if (type == v1::kTypeContextSelect) {
      WarpHandle handle = 0;
      const support::Status found = lookup_warp(read_warp_key(payload), &handle);
      if (!found.is_ok()) {
        status_ = found;
        return status_;
      }
      context_warp_ = handle;
      have_context_ = true;
      position_ = next_at;
      continue;
    }

    if (belongs_to_no_warp(type)) {
      position_ = next_at;
      continue;  // released at its own offset or later, above
    }

    bool placed = false;
    const support::Status emitted = emit_record(type, payload, context_warp_, batch, &placed);
    if (!emitted.is_ok()) {
      status_ = emitted;
      return status_;
    }
    if (!placed) {
      return support::Status::ok();
    }
    position_ = next_at;
  }

  // The walk is spent. Whatever is still held was released at the end of the
  // last run, which is where the dynamic section ends.
  bool full = false;
  const support::Status due =
      release_deferred(static_cast<std::size_t>(dynamic_offset_ + dynamic_length_), batch, &full);
  if (!due.is_ok()) {
    status_ = due;
    return status_;
  }
  return support::Status::ok();
}

bool V2Reader::supports_warp_access() const { return stages_[3] != v2::kStageNull; }

support::Status V2Reader::seek_warp(WarpHandle handle, WarpCursor* out) {
  if (!supports_warp_access()) {
    // The container and not the build. A v2 container written with the index
    // stage null is a stream, and answering anything else here would erase the
    // distinction the stage selection exists to make.
    return support::Status::error(ids::kAccessModeUnavailable,
                                  "this v2 container was written with the block index stage null, "
                                  "so a warp cannot be reached without draining");
  }
  if (!status_.is_ok()) {
    return status_;
  }
  if (handle >= index_.size()) {
    return support::Status::error(ids::kLimitExceeded,
                                  "the caller asked for warp handle " + std::to_string(handle) +
                                      " and this container holds " + std::to_string(index_.size()) +
                                      " warps");
  }
  const IndexEntry& entry = index_[handle];
  CachedFrame* cached = nullptr;
  status_ = load_cached_frame(entry.frame_index, true, &cached);
  if (!status_.is_ok()) {
    return status_;
  }
  for (std::size_t w = 0; w < kCursorWords; ++w) {
    out->reader_state[w] = 0;
  }
  out->reader_state[kCursorWarp] = handle;
  out->reader_state[kCursorBlockOffset] = entry.frame_index + 1u;
  out->reader_state[kCursorStreamEnd] =
      entry.compact_offset + entry.compact_bytes;
  out->reader_state[kCursorReserved] = 1;
  out->reader_state[kCursorSubstreamFirst] = entry.compact_offset;
  out->reader_state[kCursorAddressFirst] = entry.compact_address_first;
  out->reader_state[kCursorAddressEnd] =
      entry.compact_address_first + entry.compact_address_count;
  return support::Status::ok();
}

support::Status V2Reader::next_in_warp(WarpCursor* cursor, EventBatch* batch) {
  batch->event_count = 0;
  batch->addr_count = 0;
  batch->operand_count = 0;
  if (!supports_warp_access()) {
    return support::Status::error(ids::kAccessModeUnavailable,
                                  "this v2 container was written with the block index stage null, "
                                  "so per-warp replay is not available");
  }
  if (!status_.is_ok()) {
    return status_;
  }
  if (batch->event_capacity == 0) {
    return support::Status::error(ids::kLimitExceeded,
                                  "the caller's batch has capacity for no events at all");
  }

  const std::uint64_t handle_word = cursor->reader_state[kCursorWarp];
  if (handle_word >= index_.size()) {
    return integrity("the cursor names warp handle " + std::to_string(handle_word) +
                     " and this container holds " + std::to_string(index_.size()) + " warps");
  }
  const WarpHandle handle = static_cast<WarpHandle>(handle_word);
  const IndexEntry& entry = index_[handle];
  {
    const std::size_t expected_end = entry.compact_offset + entry.compact_bytes;
    const std::size_t expected_address_end =
        entry.compact_address_first + entry.compact_address_count;
    if (cursor->reader_state[kCursorBlockOffset] != entry.frame_index + 1u ||
        cursor->reader_state[kCursorStreamEnd] != expected_end ||
        cursor->reader_state[kCursorAddressEnd] != expected_address_end) {
      return integrity("the cursor does not match the indexed frame range for warp " +
                       key_text(entry.key));
    }
    if (cursor->reader_state[kCursorUnused] != 0) {
      return reserved("the cursor states an unused lazy-frame position");
    }
    std::size_t at =
        static_cast<std::size_t>(cursor->reader_state[kCursorSubstreamFirst]);
    std::size_t address_at =
        static_cast<std::size_t>(cursor->reader_state[kCursorAddressFirst]);
    if (at < entry.compact_offset || at > expected_end ||
        address_at < entry.compact_address_first ||
        address_at > expected_address_end) {
      return integrity("the cursor position is outside warp " + key_text(entry.key));
    }
    if (cursor->reader_state[kCursorReserved] == 0) {
      if (at != expected_end || address_at != expected_address_end) {
        return integrity("an inactive cursor has not reached the end of its warp");
      }
      return support::Status::ok();
    }
    if (cursor->reader_state[kCursorReserved] != 1) {
      return reserved("the cursor has an invalid lazy-frame ownership state");
    }

    CachedFrame* cached = nullptr;
    status_ = load_cached_frame(entry.frame_index, false, &cached);
    if (!status_.is_ok()) {
      return status_;
    }
    const v2::CompactDecodedFrame* decoded = cached->decoded.get();
    if (cached->users == 0 || expected_end > decoded->records.size() ||
        expected_address_end > decoded->address_shapes.size()) {
      status_ = integrity("an active cursor has no matching decoded frame");
      return status_;
    }
    while (at < expected_end) {
      std::uint8_t type = 0;
      std::size_t payload_at = 0;
      std::size_t payload_length = 0;
      std::size_t next_at = 0;
      std::size_t canonical_record_bytes = 0;
      const support::Status framed = decode_compact_record_from(
          decoded->records.data(), at, expected_end, &next_at,
          &canonical_record_bytes, &type, &payload_at, &payload_length);
      if (!framed.is_ok()) {
        status_ = framed;
        return status_;
      }
      const std::uint8_t* payload = decoded->records.data() + payload_at;
      if (type == v1::kTypeContextSelect) {
        if (!warp_key_same(read_warp_key(payload), entry.key)) {
          status_ = integrity("the cursor's ContextSelect disagrees with its index entry");
          return status_;
        }
        at = next_at;
        continue;
      }
      bool placed = false;
      const support::Status emitted = emit_record(
          type, payload, handle, batch, &placed, decoded, &address_at);
      if (!emitted.is_ok()) {
        status_ = emitted;
        return status_;
      }
      if (!placed) {
        break;
      }
      at = next_at;
    }
    cursor->reader_state[kCursorSubstreamFirst] = at;
    cursor->reader_state[kCursorAddressFirst] = address_at;
    if (at == expected_end) {
      if (address_at != expected_address_end) {
        status_ = integrity("a compact warp stream ended at the wrong address descriptor");
        return status_;
      }
      cursor->reader_state[kCursorReserved] = 0;
      release_cached_frame(entry.frame_index);
    }
    return support::Status::ok();
  }
}

support::Status V2Reader::status() const { return status_; }

bool V2Reader::supports_global_event_access() const {
  return supports_warp_access();
}

GlobalEventRange V2Reader::global_events() const {
  return GlobalEventRange{global_events_.empty() ? nullptr : global_events_.data(),
                          global_events_.size()};
}

TraceReaderStats V2Reader::performance_stats() const {
  return performance_stats_;
}

support::Status V2Reader::warp_location(WarpHandle handle, std::uint64_t* block_offset,
                                        std::uint64_t* stream_offset) const {
  if (!supports_warp_access()) {
    return support::Status::error(ids::kAccessModeUnavailable,
                                  "this v2 container was written with the block index stage null, "
                                  "so it states no location for a warp");
  }
  if (handle >= index_.size()) {
    return support::Status::error(ids::kLimitExceeded,
                                  "the caller asked for warp handle " + std::to_string(handle) +
                                      " and this container holds " + std::to_string(index_.size()) +
                                      " warps");
  }
  *block_offset = index_[handle].block_offset;
  *stream_offset = index_[handle].stream_offset;
  return support::Status::ok();
}

std::size_t V2Reader::block_count() const { return block_count_; }

std::unique_ptr<TraceReader> make_v2_reader(const support::ConfigTree& limits) {
  return std::unique_ptr<TraceReader>(new V2Reader(limits));
}

}  // namespace trace
}  // namespace nvarchsim
