#include "trace/v2/stage.h"

#include <lz4.h>
#include <zstd.h>

#include <algorithm>
#include <condition_variable>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

#include "support/diagnostic.h"
#include "trace/v1_layout.h"
#include "trace/v2_layout.h"

namespace nvarchsim {
namespace trace {
namespace v2 {

namespace {

namespace ids = support::diagnostic_id;

support::Status reserved(const std::string& detail) {
  return support::Status::error(ids::kReservedValue, detail);
}

support::Status integrity(const std::string& detail) {
  return support::Status::error(ids::kIntegrity, detail);
}

// A static identifier no row carries, so that "nothing predicted yet" is a
// value rather than a second flag beside every predictor field.
constexpr std::uint32_t kNoStatic = 0xFFFFFFFFu;

// The mask a warp with all thirty-two lanes active carries. spec-01 s.7.2 makes
// this the default S2 is encoded against.
constexpr std::uint64_t kAllLanesActive = 0xFFFFFFFFull;

// A paired RTX 4090 run put the address-heavy irregular trace at about 22 MiB
// of canonical dynamic data with no worker benefit, and the 62 MiB GEMM trace
// above the crossover. Keep the boundary between those measured points so a
// short or address-heavy trace does not pay fixed worker startup costs.
constexpr std::size_t kParallelEncodingMinimumBytes = 24u << 20;

// ---------------------------------------------------------------------------
// Byte primitives
// ---------------------------------------------------------------------------
//
// Unsigned LEB128, and a zigzag over unsigned arithmetic alone. The signed
// round trip is avoided deliberately: a difference between two u64 addresses
// does not fit std::int64_t in general, and converting an out-of-range unsigned
// to a signed type was implementation-defined before C++20. The encoder and the
// decoder must agree on every bit pattern, so nothing here is left to a
// conversion rule.

void put_varint(std::vector<std::uint8_t>* out, std::uint64_t value) {
  while (value >= 0x80u) {
    out->push_back(static_cast<std::uint8_t>((value & 0x7Fu) | 0x80u));
    value >>= 7;
  }
  out->push_back(static_cast<std::uint8_t>(value));
}

std::uint64_t zigzag(std::uint64_t difference) {
  return (difference << 1) ^ (0ull - (difference >> 63));
}

std::uint64_t unzigzag(std::uint64_t encoded) {
  return (encoded >> 1) ^ (0ull - (encoded & 1ull));
}

void put_svarint(std::vector<std::uint8_t>* out, std::uint64_t actual, std::uint64_t predicted) {
  put_varint(out, zigzag(actual - predicted));
}

// A cursor over one substream. Every read is bounds-checked and a read past the
// end sets the failure flag instead of returning a value the caller would use;
// the caller checks ok() once per record rather than once per field.
class ByteReader {
 public:
  ByteReader() : base_(nullptr), size_(0), at_(0), ok_(true) {}
  ByteReader(const std::uint8_t* base, std::size_t size)
      : base_(base), size_(size), at_(0), ok_(true) {}

  bool ok() const { return ok_; }
  std::size_t remaining() const { return ok_ ? size_ - at_ : 0; }

  std::uint8_t u8() {
    if (!ok_ || at_ + 1 > size_) {
      ok_ = false;
      return 0;
    }
    return base_[at_++];
  }

  std::uint16_t u16() {
    if (!ok_ || at_ + 2 > size_) {
      ok_ = false;
      return 0;
    }
    const std::uint16_t value = v1::load_u16(base_ + at_);
    at_ += 2;
    return value;
  }

  std::uint64_t varint() {
    std::uint64_t value = 0;
    unsigned shift = 0;
    for (;;) {
      if (!ok_ || at_ >= size_) {
        ok_ = false;
        return 0;
      }
      const std::uint8_t byte = base_[at_++];
      if (shift > 63) {
        ok_ = false;
        return 0;
      }
      value |= static_cast<std::uint64_t>(byte & 0x7Fu) << shift;
      if ((byte & 0x80u) == 0) {
        return value;
      }
      shift += 7;
    }
  }

  std::uint64_t svarint(std::uint64_t predicted) { return predicted + unzigzag(varint()); }

  const std::uint8_t* take(std::size_t count) {
    if (!ok_ || at_ + count > size_) {
      ok_ = false;
      return nullptr;
    }
    const std::uint8_t* at = base_ + at_;
    at_ += count;
    return at;
  }

 private:
  const std::uint8_t* base_;
  std::size_t size_;
  std::size_t at_;
  bool ok_;
};

// ---------------------------------------------------------------------------
// Records
// ---------------------------------------------------------------------------

struct RecordSpan {
  std::uint8_t type;
  std::size_t payload_at;
  std::size_t payload_length;
  std::size_t next;
};

support::Status parse_record(const std::uint8_t* base, std::size_t at, std::size_t end,
                             RecordSpan* out) {
  if (at + v1::kRecordHeaderSize > end) {
    return integrity("a record at offset " + std::to_string(at) +
                     " has no room for its two-byte header");
  }
  out->type = base[at + v1::kRecordType];
  const std::uint8_t length_class = base[at + v1::kRecordLengthClass];
  std::uint8_t expected = 0;
  if (!v2::class_of_type(out->type, &expected) || expected != length_class) {
    return reserved("the record at offset " + std::to_string(at) + " pairs type " +
                    std::to_string(out->type) + " with length class " +
                    std::to_string(length_class));
  }
  out->payload_at = at + v1::kRecordPayload;
  if (length_class == v1::kClassVariable) {
    std::size_t fixed = 0;
    std::size_t element = 0;
    v1::variable_shape_of_type(out->type, &fixed, &element);
    if (out->payload_at + fixed > end) {
      return integrity("the record at offset " + std::to_string(at) +
                       " is framed past the end of its block by its fixed part");
    }
    const std::size_t count_at = out->type == v1::kTypeInstruction
                                     ? v1::kInstructionRecordAddrCount
                                     : v1::kSpinloopRecordOperandCount;
    const std::size_t count = v1::load_u16(base + out->payload_at + count_at);
    out->payload_length = fixed + count * element;
  } else if (!v1::fixed_payload_length(length_class, &out->payload_length)) {
    return reserved("the record at offset " + std::to_string(at) + " has length class " +
                    std::to_string(length_class));
  }
  if (out->payload_at + out->payload_length > end) {
    return integrity("the record at offset " + std::to_string(at) +
                     " is framed past the end of its block");
  }
  out->next = out->payload_at + out->payload_length;
  return support::Status::ok();
}

bool all_zero(const std::uint8_t* at, std::size_t count) {
  for (std::size_t i = 0; i < count; ++i) {
    if (at[i] != 0) {
      return false;
    }
  }
  return true;
}

// The bytes no substream carries. They are zero in every container this
// project's writer produces and the reader refuses a container in which they
// are not, so dropping them is lossless -- but only if it is checked here,
// because a transformation that silently discarded a non-zero byte would be a
// lossy stage wearing the interface of a lossless one.
support::Status check_reserved(const std::uint8_t* base, const RecordSpan& record) {
  const std::uint8_t* payload = base + record.payload_at;
  switch (record.type) {
    case v1::kTypeContextSelect:
      if (!all_zero(payload + v1::kContextSelectReserved16, 2) ||
          !all_zero(payload + v1::kContextSelectReserved, v1::kContextSelectReservedBytes)) {
        return reserved("a ContextSelect record carries a non-zero reserved field");
      }
      return support::Status::ok();
    case v1::kTypeInstruction: {
      if (!all_zero(payload + v1::kInstructionRecordReserved, 2)) {
        return reserved("an Instruction record carries a non-zero reserved field");
      }
      const std::size_t count = v1::load_u16(payload + v1::kInstructionRecordAddrCount);
      for (std::size_t a = 0; a < count; ++a) {
        if (payload[v1::kInstructionRecordFixed + a * v1::kAddressElementSize +
                    v1::kAddressReserved] != 0) {
          return reserved("an address element carries a non-zero reserved byte");
        }
      }
      return support::Status::ok();
    }
    case v1::kTypeSpinloopOperand:
      if (!all_zero(payload + v1::kSpinloopRecordReserved, 2)) {
        return reserved("a SpinloopOperand record carries a non-zero reserved field");
      }
      return support::Status::ok();
    default:
      return reserved("record type " + std::to_string(record.type) +
                      " belongs to the prologue and cannot appear in a block");
  }
}

void emit_record_header(std::vector<std::uint8_t>* out, std::uint8_t type) {
  std::uint8_t length_class = 0;
  v2::class_of_type(type, &length_class);
  out->push_back(type);
  out->push_back(length_class);
}

std::size_t emit_payload(std::vector<std::uint8_t>* out, std::uint8_t type,
                         std::size_t payload_length) {
  emit_record_header(out, type);
  const std::size_t at = out->size();
  out->resize(at + payload_length, 0);
  return at;
}

// ---------------------------------------------------------------------------
// Predictor state
// ---------------------------------------------------------------------------
//
// One instance per encoding worker, reset at every frame. Only a u32 lookup is
// allocated per static identifier; the predictor state itself exists only for
// rows this frame touched. A frame holds a bounded number of warp runs while a
// program may hold up to a million rows, so materialising every row per worker
// would make parallel encoding spend more memory on empty state than on data.

struct AddressState {
  bool seen;
  std::uint32_t count;
  std::uint16_t allocation;
  std::uint64_t first_offset;
  std::uint64_t record_stride;
  std::uint64_t lane_stride;
  std::vector<std::uint8_t> lanes;

  AddressState()
      : seen(false),
        count(0),
        allocation(0),
        first_offset(0),
        record_stride(0),
        lane_stride(0),
        lanes() {}
};

struct OperandState {
  bool seen;
  std::vector<std::uint8_t> lanes;
  std::vector<std::uint8_t> slots;
  std::vector<std::uint64_t> values;

  OperandState() : seen(false), lanes(), slots(), values() {}
};

class Coder {
 public:
  explicit Coder(std::size_t instruction_count)
      : rows_(instruction_count), state_at_(instruction_count, 0), states_() {
    states_.reserve(std::min<std::size_t>(instruction_count, 1024u));
  }

  std::size_t rows() const { return rows_; }

  std::uint32_t successor(std::uint32_t id) const {
    const RowState* row = find(id);
    return row == nullptr ? kNoStatic : row->successor;
  }
  std::uint32_t segment_length(std::uint32_t id) const {
    const RowState* row = find(id);
    return row == nullptr ? 0 : row->segment_length;
  }
  AddressState& addresses(std::uint32_t id) { return state(id).addresses; }
  OperandState& operands(std::uint32_t id) { return state(id).operands; }

  void learn_successor(std::uint32_t from, std::uint32_t to) {
    state(from).successor = to;
  }
  void learn_segment(std::uint32_t start, std::uint32_t length) {
    state(start).segment_length = length;
  }
  void note(std::uint32_t id) { (void)state(id); }
  void note_operand(std::uint32_t id) { (void)state(id); }

  // Between frames. Every stream's coder state starts empty at each frame,
  // which is what keeps a frame independently decodable and therefore what
  // lets a future reader decompress one frame to reach one warp.
  void begin_frame() {
    for (std::size_t i = 0; i < states_.size(); ++i) {
      state_at_[states_[i].id] = 0;
    }
    states_.clear();
    ordinals.clear();
    ordinal_at = 0;
    last_static = kNoStatic;
    next_ordinal = 0;
    previous_launch = 0;
    previous_cta[0] = 0;
    previous_cta[1] = 0;
    previous_cta[2] = 0;
    previous_warp_in_cta = 0xFFFFu;
    has_pair = false;
    last_active = 0;
    last_predicate = 0;
  }

  // Per warp run, reset at every ContextSelect record.
  void begin_run() {
    last_static = kNoStatic;
    next_ordinal = 0;
  }

  std::uint32_t last_static;
  std::uint32_t next_ordinal;
  std::uint32_t previous_launch;
  std::uint32_t previous_cta[3];
  std::uint32_t previous_warp_in_cta;

  bool has_pair;
  std::uint64_t last_active;
  std::uint64_t last_predicate;

  // The ordinals of the segment being decoded, read from S1 in one place and
  // served to that segment's records one at a time.
  std::vector<std::uint32_t> ordinals;
  std::size_t ordinal_at;

 private:
  struct RowState {
    std::uint32_t id;
    std::uint32_t successor;
    std::uint32_t segment_length;
    AddressState addresses;
    OperandState operands;

    explicit RowState(std::uint32_t row)
        : id(row), successor(kNoStatic), segment_length(0), addresses(), operands() {}
  };

  RowState* find(std::uint32_t id) {
    const std::uint32_t at = state_at_[id];
    return at == 0 ? nullptr : &states_[at - 1u];
  }
  const RowState* find(std::uint32_t id) const {
    const std::uint32_t at = state_at_[id];
    return at == 0 ? nullptr : &states_[at - 1u];
  }
  RowState& state(std::uint32_t id) {
    RowState* row = find(id);
    if (row != nullptr) {
      return *row;
    }
    states_.push_back(RowState(id));
    state_at_[id] = static_cast<std::uint32_t>(states_.size());
    return states_.back();
  }

  std::size_t rows_;
  std::vector<std::uint32_t> state_at_;  // state index plus one; zero means untouched
  std::vector<RowState> states_;
};

// ---------------------------------------------------------------------------
// S1, control flow
// ---------------------------------------------------------------------------
//
// spec-01 s.7.2: one entry per basic block and not per instruction. An entry is
// a starting static identifier and a count, and the count expands to that many
// consecutive rows of the static instruction table -- which is the walk against
// the static table the section describes.
//
// Neither field is usually written. The start is predicted from a successor
// table keyed by the row a segment ended on, so a loop costs nothing after its
// first iteration, and the count is predicted from the length this start ran
// last time. The alternative, deriving block extents from the static table's
// branch targets, was not taken: a branch target is a program counter and the
// table is indexed by row, so both sides would need the same program-counter to
// row map before either could decode a byte, and the learned length costs one
// varint on a block's first execution and nothing after it.

constexpr std::uint8_t kS1KindMask = 0x3;
constexpr std::uint8_t kS1Context = 1;
constexpr std::uint8_t kS1Segment = 2;
constexpr std::uint8_t kS1Operand = 3;
constexpr std::uint8_t kS1FlagFirst = 0x04;

void encode_context(Coder* coder, const std::uint8_t* payload, bool transform,
                    std::vector<std::uint8_t>* out) {
  const std::uint32_t launch = v1::load_u32(payload + v1::kContextSelectLaunchSeq);
  std::uint32_t cta[3];
  for (std::size_t i = 0; i < 3; ++i) {
    cta[i] = v1::load_u32(payload + v1::kContextSelectCta + 4 * i);
  }
  const std::uint32_t warp_in_cta = v1::load_u16(payload + v1::kContextSelectWarpInCta);
  if (!transform) {
    out->push_back(v1::kTypeContextSelect);
    out->insert(out->end(), payload, payload + v1::kContextSelectReserved16);
    coder->begin_run();
    return;
  }
  const bool same_launch = launch == coder->previous_launch;
  const bool same_cta = cta[0] == coder->previous_cta[0] && cta[1] == coder->previous_cta[1] &&
                        cta[2] == coder->previous_cta[2];
  const bool next_warp = warp_in_cta == ((coder->previous_warp_in_cta + 1u) & 0xFFFFu);
  std::uint8_t op = kS1Context;
  op = static_cast<std::uint8_t>(op | (same_launch ? kS1FlagFirst : 0));
  op = static_cast<std::uint8_t>(op | (same_cta ? kS1FlagFirst << 1 : 0));
  op = static_cast<std::uint8_t>(op | (next_warp ? kS1FlagFirst << 2 : 0));
  out->push_back(op);
  if (!same_launch) {
    put_varint(out, launch);
  }
  if (!same_cta) {
    for (std::size_t i = 0; i < 3; ++i) {
      put_varint(out, cta[i]);
    }
  }
  if (!next_warp) {
    put_varint(out, warp_in_cta);
  }
  coder->previous_launch = launch;
  coder->previous_cta[0] = cta[0];
  coder->previous_cta[1] = cta[1];
  coder->previous_cta[2] = cta[2];
  coder->previous_warp_in_cta = warp_in_cta;
  coder->begin_run();
}

// ---------------------------------------------------------------------------
// S2, masks
// ---------------------------------------------------------------------------
//
// Run-length encoded against the all-lanes-active default. One op byte per
// distinct pair, and one op byte plus a varint for however many records repeat
// it, so a warp that never diverges costs two bytes for a whole frame. The
// literals are varints rather than fixed words because a mask with the low
// sixteen lanes set is three bytes that way and four the other, and because a
// varint carries a full u64 without a second op for the case a lane mask
// outside the low thirty-two bits would otherwise need.

constexpr std::uint8_t kS2Repeat = 0x00;
constexpr std::uint8_t kS2AllPredicateActive = 0x01;
constexpr std::uint8_t kS2AllPredicateNone = 0x02;
constexpr std::uint8_t kS2AllPredicateLiteral = 0x03;
constexpr std::uint8_t kS2LiteralPredicateActive = 0x04;
constexpr std::uint8_t kS2LiteralPredicateNone = 0x05;
constexpr std::uint8_t kS2LiteralPredicateLiteral = 0x06;

struct RunAccumulator {
  std::uint64_t pending;
  RunAccumulator() : pending(0) {}
};

void flush_mask_run(std::vector<std::uint8_t>* out, RunAccumulator* run) {
  if (run->pending == 0) {
    return;
  }
  out->push_back(kS2Repeat);
  put_varint(out, run->pending);
  run->pending = 0;
}

void encode_masks(Coder* coder, const std::uint8_t* payload, bool transform,
                  std::vector<std::uint8_t>* out, RunAccumulator* run) {
  if (!transform) {
    out->insert(out->end(), payload + v1::kInstructionRecordActiveMask,
                payload + v1::kInstructionRecordAddrCount);
    return;
  }
  const std::uint64_t active = v1::load_u64(payload + v1::kInstructionRecordActiveMask);
  const std::uint64_t predicate = v1::load_u64(payload + v1::kInstructionRecordPredicateMask);
  if (coder->has_pair && active == coder->last_active && predicate == coder->last_predicate) {
    ++run->pending;
    return;
  }
  flush_mask_run(out, run);
  const bool all_active = active == kAllLanesActive;
  if (predicate == active) {
    out->push_back(all_active ? kS2AllPredicateActive : kS2LiteralPredicateActive);
    if (!all_active) {
      put_varint(out, active);
    }
  } else if (predicate == 0) {
    out->push_back(all_active ? kS2AllPredicateNone : kS2LiteralPredicateNone);
    if (!all_active) {
      put_varint(out, active);
    }
  } else {
    out->push_back(all_active ? kS2AllPredicateLiteral : kS2LiteralPredicateLiteral);
    if (!all_active) {
      put_varint(out, active);
    }
    put_varint(out, predicate);
  }
  coder->has_pair = true;
  coder->last_active = active;
  coder->last_predicate = predicate;
}

support::Status decode_masks(Coder* coder, ByteReader* in, bool transform, std::uint64_t* active,
                             std::uint64_t* predicate, std::uint64_t* pending) {
  if (!transform) {
    const std::uint8_t* at = in->take(16);
    if (at == nullptr) {
      return integrity("the mask substream ends inside a record");
    }
    *active = v1::load_u64(at);
    *predicate = v1::load_u64(at + 8);
    return support::Status::ok();
  }
  if (*pending > 0) {
    --*pending;
    *active = coder->last_active;
    *predicate = coder->last_predicate;
    return support::Status::ok();
  }
  const std::uint8_t op = in->u8();
  if (op == kS2Repeat) {
    const std::uint64_t count = in->varint();
    if (!in->ok() || count == 0 || !coder->has_pair) {
      return integrity("the mask substream repeats a pair it has not stated");
    }
    *pending = count - 1;
    *active = coder->last_active;
    *predicate = coder->last_predicate;
    return support::Status::ok();
  }
  std::uint64_t held_active = kAllLanesActive;
  std::uint64_t held_predicate = 0;
  switch (op) {
    case kS2AllPredicateActive:
      held_predicate = held_active;
      break;
    case kS2AllPredicateNone:
      break;
    case kS2AllPredicateLiteral:
      held_predicate = in->varint();
      break;
    case kS2LiteralPredicateActive:
      held_active = in->varint();
      held_predicate = held_active;
      break;
    case kS2LiteralPredicateNone:
      held_active = in->varint();
      break;
    case kS2LiteralPredicateLiteral:
      held_active = in->varint();
      held_predicate = in->varint();
      break;
    default:
      return reserved("the mask substream states operation " + std::to_string(op));
  }
  if (!in->ok()) {
    return integrity("the mask substream ends inside a record");
  }
  coder->has_pair = true;
  coder->last_active = held_active;
  coder->last_predicate = held_predicate;
  *active = held_active;
  *predicate = held_predicate;
  return support::Status::ok();
}

// ---------------------------------------------------------------------------
// S3, addresses
// ---------------------------------------------------------------------------
//
// A stride predictor per static instruction, as spec-01 s.7.2 states. The
// prediction is the whole element list: the lane set and the allocation the row
// used last time, the first lane's offset advanced by the last inter-record
// stride, and every later lane advanced by the last inter-lane stride. A record
// the prediction reproduces exactly is a hit and consecutive hits collapse into
// one op and a varint.
//
// The address count is here and not in S1 because it is a property of the
// address list. That also keeps S1 free of anything per-instruction, which is
// what its budget line depends on.
//
// A hit costs a fraction of a byte after the run encoding rather than the one
// bit s.7.3's budget line assumes. The difference is real and it is not
// reconciled here: the budget is an estimate written before any measurement and
// the measurement belongs to plan-l4-validation.

constexpr std::uint8_t kS3Miss = 0x00;
constexpr std::uint8_t kS3Hit = 0x01;
constexpr std::uint8_t kS3HitRun = 0x02;
constexpr std::uint8_t kS3SameLanes = 0x01;
constexpr std::uint8_t kS3OneAllocation = 0x02;

void flush_hit_run(std::vector<std::uint8_t>* out, RunAccumulator* run, std::uint8_t single,
                   std::uint8_t many) {
  if (run->pending == 0) {
    return;
  }
  if (run->pending == 1) {
    out->push_back(single);
  } else {
    out->push_back(many);
    put_varint(out, run->pending);
  }
  run->pending = 0;
}

struct AddressElement {
  std::uint8_t lane;
  std::uint8_t reserved = 0;
  std::uint16_t allocation;
  std::uint64_t offset;
};

class FrameDecodeOutput {
 public:
  explicit FrameDecodeOutput(std::vector<std::uint8_t>& canonical)
      : canonical_(&canonical), compact_(nullptr) {}

  explicit FrameDecodeOutput(CompactDecodedFrame& compact)
      : canonical_(nullptr), compact_(&compact) {}

  bool is_canonical() const { return canonical_ != nullptr; }
  bool is_compact() const { return compact_ != nullptr; }

  std::vector<std::uint8_t>* records() const {
    return is_canonical() ? canonical_ : &compact_->records;
  }

  std::size_t emit(std::uint8_t type, std::size_t canonical_payload_bytes,
                   std::size_t compact_payload_bytes) {
    if (is_compact()) {
      compact_->canonical_record_bytes +=
          v1::kRecordHeaderSize + canonical_payload_bytes;
    }
    return emit_payload(records(), type,
                        is_compact() ? compact_payload_bytes
                                     : canonical_payload_bytes);
  }

  void append_addresses(const std::vector<AddressElement>& elements) {
    if (is_canonical() || elements.empty()) {
      return;
    }

    bool lanes_are_mask = elements.size() <= 32;
    bool reserved_bytes_are_zero = true;
    bool uniform_allocation = true;
    bool affine_offsets = true;
    std::uint32_t lane_mask = 0;
    const std::uint16_t allocation = elements[0].allocation;
    const std::uint64_t stride =
        elements.size() > 1 ? elements[1].offset - elements[0].offset : 0;
    std::uint8_t previous_lane = 0;
    for (std::size_t i = 0; i < elements.size(); ++i) {
      const AddressElement& element = elements[i];
      if (element.lane > 31 || (i > 0 && element.lane <= previous_lane)) {
        lanes_are_mask = false;
      } else {
        lane_mask |= std::uint32_t{1} << element.lane;
      }
      previous_lane = element.lane;
      reserved_bytes_are_zero =
          reserved_bytes_are_zero && element.reserved == 0;
      uniform_allocation =
          uniform_allocation && element.allocation == allocation;
      if (i > 1 && element.offset - elements[i - 1].offset != stride) {
        affine_offsets = false;
      }
    }

    CompactAddressShape shape = {};
    CompactAddressValues values = {};
    const bool masked = lanes_are_mask && reserved_bytes_are_zero && uniform_allocation;
    std::uint64_t base = 0;
    bool relative = false;
    if (masked && !affine_offsets) {
      const auto bounds = std::minmax_element(
          elements.begin(), elements.end(), [](const AddressElement& a, const AddressElement& b) {
            return a.offset < b.offset;
          });
      base = bounds.first->offset;
      relative = bounds.second->offset - base <= std::numeric_limits<std::uint32_t>::max();
    }
    if (masked && (affine_offsets || relative)) {
      shape.lane_mask = lane_mask;
      shape.allocation_id = allocation;
      if (affine_offsets) {
        shape.representation = kCompactAddressAffine;
        values.primary = elements[0].offset;
        values.stride_or_base = stride;
      } else {
        shape.representation = kCompactAddressRelative32;
        values.primary = compact_->relative_offsets.size();
        values.stride_or_base = base;
        for (const auto& element : elements) {
          compact_->relative_offsets.push_back(static_cast<std::uint32_t>(element.offset - base));
        }
      }
    } else {
      shape.representation = kCompactAddressExplicit;
      values.primary = compact_->explicit_lanes.size();
      for (std::size_t i = 0; i < elements.size(); ++i) {
        compact_->explicit_lanes.push_back(elements[i].lane);
        compact_->explicit_reserved.push_back(elements[i].reserved);
        compact_->explicit_allocations.push_back(elements[i].allocation);
        compact_->explicit_offsets.push_back(elements[i].offset);
      }
    }
    compact_->address_shapes.push_back(shape);
    compact_->address_values.push_back(values);
  }

 private:
  std::vector<std::uint8_t>* canonical_;
  CompactDecodedFrame* compact_;
};

void read_elements(const std::uint8_t* payload, std::size_t count,
                   std::vector<AddressElement>* out) {
  out->clear();
  for (std::size_t a = 0; a < count; ++a) {
    const std::uint8_t* element = payload + v1::kInstructionRecordFixed + a * v1::kAddressElementSize;
    AddressElement held;
    held.lane = element[v1::kAddressLane];
    held.reserved = element[v1::kAddressReserved];
    held.allocation = v1::load_u16(element + v1::kAddressAllocationId);
    held.offset = v1::load_u64(element + v1::kAddressOffset);
    out->push_back(held);
  }
}

bool address_prediction_holds(const AddressState& state,
                              const std::vector<AddressElement>& elements) {
  if (!state.seen || state.count != elements.size()) {
    return false;
  }
  std::uint64_t predicted = state.first_offset + state.record_stride;
  for (std::size_t a = 0; a < elements.size(); ++a) {
    if (elements[a].lane != state.lanes[a] || elements[a].allocation != state.allocation ||
        elements[a].offset != predicted) {
      return false;
    }
    predicted += state.lane_stride;
  }
  return true;
}

void learn_addresses(AddressState* state, const std::vector<AddressElement>& elements) {
  if (!elements.empty()) {
    state->record_stride = state->seen ? elements[0].offset - state->first_offset : 0;
    state->first_offset = elements[0].offset;
    if (elements.size() >= 2) {
      state->lane_stride = elements[1].offset - elements[0].offset;
    }
    state->allocation = elements[0].allocation;
    state->lanes.clear();
    for (std::size_t a = 0; a < elements.size(); ++a) {
      state->lanes.push_back(elements[a].lane);
    }
  }
  state->count = static_cast<std::uint32_t>(elements.size());
  state->seen = true;
}

void encode_address_miss(const AddressState& state, const std::vector<AddressElement>& elements,
                         std::vector<std::uint8_t>* out) {
  out->push_back(kS3Miss);
  put_varint(out, elements.size());
  if (elements.empty()) {
    return;
  }
  bool same_lanes = state.seen && state.count == elements.size();
  for (std::size_t a = 0; same_lanes && a < elements.size(); ++a) {
    same_lanes = elements[a].lane == state.lanes[a];
  }
  bool one_allocation = true;
  for (std::size_t a = 1; one_allocation && a < elements.size(); ++a) {
    one_allocation = elements[a].allocation == elements[0].allocation;
  }
  std::uint8_t flags = 0;
  flags = static_cast<std::uint8_t>(flags | (same_lanes ? kS3SameLanes : 0));
  flags = static_cast<std::uint8_t>(flags | (one_allocation ? kS3OneAllocation : 0));
  out->push_back(flags);
  if (!same_lanes) {
    for (std::size_t a = 0; a < elements.size(); ++a) {
      out->push_back(elements[a].lane);
    }
  }
  if (one_allocation) {
    put_varint(out, elements[0].allocation);
  } else {
    for (std::size_t a = 0; a < elements.size(); ++a) {
      put_varint(out, elements[a].allocation);
    }
  }
  std::uint64_t predicted = state.first_offset + state.record_stride;
  for (std::size_t a = 0; a < elements.size(); ++a) {
    put_svarint(out, elements[a].offset, predicted);
    predicted = elements[a].offset + state.lane_stride;
  }
}

support::Status decode_address_miss(const AddressState& state, ByteReader* in,
                                    std::vector<AddressElement>* elements) {
  elements->clear();
  const std::uint64_t count = in->varint();
  if (!in->ok()) {
    return integrity("the address substream ends inside a record");
  }
  if (count == 0) {
    return support::Status::ok();
  }
  // An element costs at least one byte of this substream, so a count past what
  // remains is a claim the file cannot back and is refused before it is used to
  // size anything.
  if (count > in->remaining()) {
    return integrity("an address record states " + std::to_string(count) +
                     " elements and its substream holds " + std::to_string(in->remaining()) +
                     " more bytes");
  }
  const std::uint8_t flags = in->u8();
  if (!in->ok()) {
    return integrity("the address substream ends inside a record");
  }
  const bool same_lanes = (flags & kS3SameLanes) != 0;
  const bool one_allocation = (flags & kS3OneAllocation) != 0;
  if (same_lanes && (!state.seen || state.count != count)) {
    return integrity("an address record reuses a lane set its static instruction has not stated");
  }
  elements->resize(static_cast<std::size_t>(count));
  for (std::size_t a = 0; a < elements->size(); ++a) {
    (*elements)[a].lane = same_lanes ? state.lanes[a] : in->u8();
  }
  const std::uint64_t shared = one_allocation ? in->varint() : 0;
  for (std::size_t a = 0; a < elements->size(); ++a) {
    const std::uint64_t allocation = one_allocation ? shared : in->varint();
    if (allocation > 0xFFFFull) {
      return integrity("an address element names allocation " + std::to_string(allocation) +
                       ", which does not fit the record's u16 field");
    }
    (*elements)[a].allocation = static_cast<std::uint16_t>(allocation);
  }
  std::uint64_t predicted = state.first_offset + state.record_stride;
  for (std::size_t a = 0; a < elements->size(); ++a) {
    (*elements)[a].offset = in->svarint(predicted);
    predicted = (*elements)[a].offset + state.lane_stride;
  }
  if (!in->ok()) {
    return integrity("the address substream ends inside a record");
  }
  return support::Status::ok();
}

// ---------------------------------------------------------------------------
// S4, operands
// ---------------------------------------------------------------------------
//
// Present only inside a declared spinloop region, per DR-0016, so this
// substream is empty in almost every frame. What it encodes is the shape of a
// poll: the same lanes reading the same slots, and a value that does not change
// until the flag it is waiting on does. A repeated poll is one op byte per
// record before the run encoding and nothing after it.

constexpr std::uint8_t kS4Miss = 0x00;
constexpr std::uint8_t kS4Hit = 0x01;
constexpr std::uint8_t kS4HitRun = 0x02;

struct OperandElement {
  std::uint8_t lane;
  std::uint8_t slot;
  std::uint64_t value;
};

void read_operands(const std::uint8_t* payload, std::size_t count,
                   std::vector<OperandElement>* out) {
  out->clear();
  for (std::size_t o = 0; o < count; ++o) {
    const std::uint8_t* element = payload + v1::kSpinloopRecordFixed + o * v1::kOperandElementSize;
    OperandElement held;
    held.lane = element[v1::kOperandElementLane];
    held.slot = element[v1::kOperandElementSlot];
    held.value = v1::load_u64(element + v1::kOperandElementValue);
    out->push_back(held);
  }
}

bool operand_prediction_holds(const OperandState& state,
                              const std::vector<OperandElement>& elements) {
  if (!state.seen || state.values.size() != elements.size()) {
    return false;
  }
  for (std::size_t o = 0; o < elements.size(); ++o) {
    if (elements[o].lane != state.lanes[o] || elements[o].slot != state.slots[o] ||
        elements[o].value != state.values[o]) {
      return false;
    }
  }
  return true;
}

void encode_operand_miss(const OperandState& state, const std::vector<OperandElement>& elements,
                         std::vector<std::uint8_t>* out) {
  out->push_back(kS4Miss);
  put_varint(out, elements.size());
  bool same_slots = state.seen && state.values.size() == elements.size();
  for (std::size_t o = 0; same_slots && o < elements.size(); ++o) {
    same_slots = elements[o].lane == state.lanes[o] && elements[o].slot == state.slots[o];
  }
  out->push_back(same_slots ? 1 : 0);
  if (!same_slots) {
    for (std::size_t o = 0; o < elements.size(); ++o) {
      out->push_back(elements[o].lane);
      out->push_back(elements[o].slot);
    }
  }
  for (std::size_t o = 0; o < elements.size(); ++o) {
    const std::uint64_t predicted = same_slots ? state.values[o] : 0;
    put_svarint(out, elements[o].value, predicted);
  }
}

support::Status decode_operand_miss(const OperandState& state, ByteReader* in,
                                    std::vector<OperandElement>* elements) {
  elements->clear();
  const std::uint64_t count = in->varint();
  if (!in->ok()) {
    return integrity("the operand substream ends inside a record");
  }
  if (count > in->remaining()) {
    return integrity("an operand record states " + std::to_string(count) +
                     " elements and its substream holds " + std::to_string(in->remaining()) +
                     " more bytes");
  }
  const std::uint8_t same_slots = in->u8();
  if (!in->ok() || same_slots > 1) {
    return integrity("the operand substream ends inside a record");
  }
  if (same_slots == 1 && (!state.seen || state.values.size() != count)) {
    return integrity("an operand record reuses a slot list its static instruction has not stated");
  }
  elements->resize(static_cast<std::size_t>(count));
  for (std::size_t o = 0; o < elements->size(); ++o) {
    if (same_slots == 1) {
      (*elements)[o].lane = state.lanes[o];
      (*elements)[o].slot = state.slots[o];
    } else {
      (*elements)[o].lane = in->u8();
      (*elements)[o].slot = in->u8();
    }
  }
  for (std::size_t o = 0; o < elements->size(); ++o) {
    const std::uint64_t predicted = same_slots == 1 ? state.values[o] : 0;
    (*elements)[o].value = in->svarint(predicted);
  }
  if (!in->ok()) {
    return integrity("the operand substream ends inside a record");
  }
  return support::Status::ok();
}

void learn_operands(OperandState* state, const std::vector<OperandElement>& elements) {
  state->lanes.clear();
  state->slots.clear();
  state->values.clear();
  for (std::size_t o = 0; o < elements.size(); ++o) {
    state->lanes.push_back(elements[o].lane);
    state->slots.push_back(elements[o].slot);
    state->values.push_back(elements[o].value);
  }
  state->seen = true;
}

// ---------------------------------------------------------------------------
// The generic compressor
// ---------------------------------------------------------------------------
//
// One method byte, one decompressed length, and the codec's own output. The
// method is stored per substream rather than taken from the header's selection
// so that a substream the codec did not shrink costs five bytes instead of a
// copy that grew; the length is stored because LZ4's block interface needs the
// destination size before it decodes.

constexpr std::size_t kCompressedPrefix = 5;
constexpr std::uint8_t kMethodStored = 0;

support::Status compress_substream(std::uint8_t selection, const std::vector<std::uint8_t>& raw,
                                   std::vector<std::uint8_t>* out) {
  out->clear();
  out->resize(kCompressedPrefix, 0);
  v1::store_u32(out->data() + 1, static_cast<std::uint32_t>(raw.size()));
  if (raw.empty()) {
    (*out)[0] = kMethodStored;
    return support::Status::ok();
  }
  if (raw.size() > 0x7E000000u) {
    return support::Status::error(ids::kLimitExceeded,
                                  "a substream of " + std::to_string(raw.size()) +
                                      " bytes is past what one compressor call accepts");
  }
  std::vector<std::uint8_t> coded;
  bool shrank = false;
  if (selection == kCompressorLz4) {
    const int bound = LZ4_compressBound(static_cast<int>(raw.size()));
    if (bound <= 0) {
      return integrity("LZ4 states no bound for a substream of " + std::to_string(raw.size()) +
                       " bytes");
    }
    coded.resize(static_cast<std::size_t>(bound));
    const int produced = LZ4_compress_default(reinterpret_cast<const char*>(raw.data()),
                                              reinterpret_cast<char*>(coded.data()),
                                              static_cast<int>(raw.size()), bound);
    if (produced <= 0) {
      return integrity("LZ4 refused a substream of " + std::to_string(raw.size()) + " bytes");
    }
    coded.resize(static_cast<std::size_t>(produced));
    shrank = coded.size() < raw.size();
  } else if (selection == kCompressorZstd) {
    const std::size_t bound = ZSTD_compressBound(raw.size());
    coded.resize(bound);
    const std::size_t produced = ZSTD_compress(coded.data(), bound, raw.data(), raw.size(), 1);
    if (ZSTD_isError(produced) != 0) {
      return integrity(std::string("zstd refused a substream: ") + ZSTD_getErrorName(produced));
    }
    coded.resize(produced);
    shrank = coded.size() < raw.size();
  } else {
    return reserved("compressor selection " + std::to_string(selection) +
                    " is outside the set this build implements");
  }
  if (shrank) {
    (*out)[0] = selection;
    out->insert(out->end(), coded.begin(), coded.end());
  } else {
    (*out)[0] = kMethodStored;
    out->insert(out->end(), raw.begin(), raw.end());
  }
  return support::Status::ok();
}

support::Status decompress_substream(const std::uint8_t* at, std::size_t length,
                                     std::vector<std::uint8_t>* out) {
  if (length < kCompressedPrefix) {
    return integrity("a compressed substream is shorter than its five-byte prefix");
  }
  const std::uint8_t method = at[0];
  const std::uint32_t raw_length = v1::load_u32(at + 1);
  const std::uint8_t* body = at + kCompressedPrefix;
  const std::size_t body_length = length - kCompressedPrefix;
  if (method == kMethodStored) {
    if (body_length != raw_length) {
      return integrity("a stored substream states " + std::to_string(raw_length) +
                       " bytes and holds " + std::to_string(body_length));
    }
    out->assign(body, body + body_length);
    return support::Status::ok();
  }
  out->clear();
  out->resize(raw_length, 0);
  if (method == kCompressorLz4) {
    const int produced = LZ4_decompress_safe(reinterpret_cast<const char*>(body),
                                             reinterpret_cast<char*>(out->data()),
                                             static_cast<int>(body_length),
                                             static_cast<int>(raw_length));
    if (produced < 0 || static_cast<std::uint32_t>(produced) != raw_length) {
      return integrity("an LZ4 substream did not decode to the " + std::to_string(raw_length) +
                       " bytes it states");
    }
    return support::Status::ok();
  }
  if (method == kCompressorZstd) {
    const std::size_t produced = ZSTD_decompress(out->data(), raw_length, body, body_length);
    if (ZSTD_isError(produced) != 0 || produced != raw_length) {
      return integrity("a zstd substream did not decode to the " + std::to_string(raw_length) +
                       " bytes it states");
    }
    return support::Status::ok();
  }
  return reserved("a substream states compression method " + std::to_string(method));
}

// ---------------------------------------------------------------------------
// Frames
// ---------------------------------------------------------------------------

struct FrameCut {
  std::size_t begin;
  std::size_t end;
  std::uint32_t warp_count;
  std::uint32_t record_count;
};

struct Pieces {
  std::vector<std::uint8_t> at[kSubstreamCount];
};

struct FrameWork {
  std::vector<std::uint8_t> raw[kSubstreamCount];
  std::uint16_t substream_count;

  FrameWork() : raw(), substream_count(0) {}
};

// One compressed frame is kept until the caller appends it in canonical frame
// order. Workers never write the final image, so they cannot race on output
// offsets.
struct FrameResult {
  std::vector<std::uint8_t> payload[kSubstreamCount];
  std::uint32_t lengths[kSubstreamCount];
  std::uint16_t substream_count;
  support::Status status;

  FrameResult() : payload(), lengths(), substream_count(0), status() {}
};

void append_payload(std::vector<std::uint8_t>* out,
                    const std::vector<std::uint8_t>& payload);

bool transforms(std::uint8_t mask, std::uint8_t bit) { return (mask & bit) != 0; }

support::Status encode_frame(const std::uint8_t* base, const FrameCut& frame, std::uint8_t mask,
                             Coder* coder, Pieces* out, StageStats* stats) {
  for (std::size_t s = 0; s < kSubstreamCount; ++s) {
    out->at[s].clear();
  }
  coder->begin_frame();

  std::vector<RecordSpan> records;
  records.reserve(frame.record_count);
  std::size_t at = frame.begin;
  while (at < frame.end) {
    RecordSpan record;
    const support::Status framed = parse_record(base, at, frame.end, &record);
    if (!framed.is_ok()) {
      return framed;
    }
    const support::Status admitted = check_reserved(base, record);
    if (!admitted.is_ok()) {
      return admitted;
    }
    records.push_back(record);
    at = record.next;
  }
  if (records.size() != frame.record_count) {
    return integrity("a block states " + std::to_string(frame.record_count) +
                     " records and holds " + std::to_string(records.size()));
  }

  const bool control = transforms(mask, kTransformControlFlow);
  const bool masks = transforms(mask, kTransformMasks);
  const bool addresses = transforms(mask, kTransformAddresses);
  const bool operands = transforms(mask, kTransformOperands);

  RunAccumulator mask_run;
  RunAccumulator address_run;
  RunAccumulator operand_run;
  std::vector<AddressElement> elements;
  elements.reserve(static_cast<std::size_t>(kOperandLanes));
  std::vector<OperandElement> lane_operands;
  lane_operands.reserve(static_cast<std::size_t>(kOperandLanes) * 6u);
  std::size_t segment_end = 0;

  for (std::size_t i = 0; i < records.size(); ++i) {
    const RecordSpan& record = records[i];
    const std::uint8_t* payload = base + record.payload_at;
    if (record.type == v1::kTypeContextSelect) {
      encode_context(coder, payload, control, &out->at[0]);
      segment_end = 0;
      continue;
    }
    if (record.type == v1::kTypeInstruction) {
      const std::uint32_t static_id = v1::load_u32(payload + v1::kInstructionRecordStaticId);
      if (static_id >= coder->rows()) {
        return integrity("an Instruction record names row " + std::to_string(static_id) +
                         ", which is not a row of the instruction table");
      }
      if (!control) {
        out->at[0].push_back(v1::kTypeInstruction);
        out->at[0].insert(out->at[0].end(), payload,
                          payload + v1::kInstructionRecordActiveMask);
      } else if (i >= segment_end) {
        // One entry per basic block: the segment runs while the next record is
        // an instruction whose row follows this one.
        std::size_t last = i;
        std::uint32_t expected = static_id;
        while (last + 1 < records.size() && records[last + 1].type == v1::kTypeInstruction &&
               v1::load_u32(base + records[last + 1].payload_at + v1::kInstructionRecordStaticId) ==
                   expected + 1) {
          ++last;
          ++expected;
        }
        const std::uint32_t count = static_cast<std::uint32_t>(last - i + 1);
        const std::uint32_t predicted_start =
            coder->last_static == kNoStatic
                ? kNoStatic
                : (coder->successor(coder->last_static) != kNoStatic
                       ? coder->successor(coder->last_static)
                       : coder->last_static + 1);
        const std::uint32_t predicted_length =
            coder->segment_length(static_id) != 0 ? coder->segment_length(static_id) : 1;
        bool contiguous = true;
        for (std::size_t k = i; contiguous && k <= last; ++k) {
          contiguous = v1::load_u32(base + records[k].payload_at + v1::kInstructionRecordWarpOrdinal) ==
                       coder->next_ordinal + static_cast<std::uint32_t>(k - i);
        }
        std::uint8_t op = kS1Segment;
        op = static_cast<std::uint8_t>(op | (static_id == predicted_start ? kS1FlagFirst : 0));
        op = static_cast<std::uint8_t>(op | (count == predicted_length ? kS1FlagFirst << 1 : 0));
        op = static_cast<std::uint8_t>(op | (contiguous ? kS1FlagFirst << 2 : 0));
        out->at[0].push_back(op);
        if (static_id != predicted_start) {
          put_svarint(&out->at[0], static_id, coder->last_static == kNoStatic
                                                  ? 0
                                                  : coder->last_static + 1);
        }
        if (count != predicted_length) {
          put_varint(&out->at[0], count);
        }
        if (!contiguous) {
          for (std::size_t k = i; k <= last; ++k) {
            put_svarint(&out->at[0],
                        v1::load_u32(base + records[k].payload_at + v1::kInstructionRecordWarpOrdinal),
                        coder->next_ordinal + static_cast<std::uint32_t>(k - i));
          }
        }
        if (coder->last_static != kNoStatic) {
          coder->learn_successor(coder->last_static, static_id);
        }
        coder->learn_segment(static_id, count);
        coder->last_static = static_id + count - 1;
        coder->next_ordinal += count;
        segment_end = last + 1;
      }
      encode_masks(coder, payload, masks, &out->at[1], &mask_run);

      const std::size_t count = v1::load_u16(payload + v1::kInstructionRecordAddrCount);
      read_elements(payload, count, &elements);
      if (!addresses) {
        out->at[2].push_back(static_cast<std::uint8_t>(count & 0xFFu));
        out->at[2].push_back(static_cast<std::uint8_t>((count >> 8) & 0xFFu));
        out->at[2].insert(out->at[2].end(), payload + v1::kInstructionRecordFixed,
                          payload + v1::kInstructionRecordFixed + count * v1::kAddressElementSize);
      } else {
        AddressState& state = coder->addresses(static_id);
        const bool hit = address_prediction_holds(state, elements);
        if (hit) {
          ++address_run.pending;
        } else {
          flush_hit_run(&out->at[2], &address_run, kS3Hit, kS3HitRun);
          encode_address_miss(state, elements, &out->at[2]);
        }
        coder->note(static_id);
        learn_addresses(&state, elements);
        if (stats != nullptr && count > 0) {
          ++stats->address_records;
          if (hit) {
            ++stats->address_hits;
          }
          if (stats->stride_rows.size() < coder->rows()) {
            stats->stride_rows.resize(coder->rows());
          }
          stats->stride_rows[static_id].static_id = static_id;
          ++stats->stride_rows[static_id].records;
          if (hit) {
            ++stats->stride_rows[static_id].hits;
          }
        }
      }
      if (stats != nullptr) {
        ++stats->instruction_records;
      }
      continue;
    }
    if (record.type != v1::kTypeSpinloopOperand) {
      return reserved("record type " + std::to_string(record.type) +
                      " belongs to the prologue and cannot appear in a block");
    }
    const std::uint32_t static_id = v1::load_u32(payload + v1::kSpinloopRecordStaticId);
    if (static_id >= coder->rows()) {
      return integrity("a SpinloopOperand record names row " + std::to_string(static_id) +
                       ", which is not a row of the instruction table");
    }
    if (!control) {
      out->at[0].push_back(v1::kTypeSpinloopOperand);
      out->at[0].insert(out->at[0].end(), payload, payload + v1::kSpinloopRecordOperandCount);
    } else {
      const bool predicted = coder->last_static != kNoStatic && static_id == coder->last_static;
      std::uint8_t op = kS1Operand;
      op = static_cast<std::uint8_t>(op | (predicted ? kS1FlagFirst : 0));
      out->at[0].push_back(op);
      if (!predicted) {
        put_svarint(&out->at[0], static_id,
                    coder->last_static == kNoStatic ? 0 : coder->last_static);
      }
    }
    const std::size_t count = v1::load_u16(payload + v1::kSpinloopRecordOperandCount);
    read_operands(payload, count, &lane_operands);
    if (!operands) {
      out->at[3].push_back(static_cast<std::uint8_t>(count & 0xFFu));
      out->at[3].push_back(static_cast<std::uint8_t>((count >> 8) & 0xFFu));
      out->at[3].insert(out->at[3].end(), payload + v1::kSpinloopRecordFixed,
                        payload + v1::kSpinloopRecordFixed + count * v1::kOperandElementSize);
    } else {
      OperandState& state = coder->operands(static_id);
      if (operand_prediction_holds(state, lane_operands)) {
        ++operand_run.pending;
      } else {
        flush_hit_run(&out->at[3], &operand_run, kS4Hit, kS4HitRun);
        encode_operand_miss(state, lane_operands, &out->at[3]);
      }
      coder->note_operand(static_id);
      learn_operands(&state, lane_operands);
    }
    if (stats != nullptr) {
      ++stats->operand_records;
    }
  }

  flush_mask_run(&out->at[1], &mask_run);
  flush_hit_run(&out->at[2], &address_run, kS3Hit, kS3HitRun);
  flush_hit_run(&out->at[3], &operand_run, kS4Hit, kS4HitRun);
  if (stats != nullptr) {
    stats->warp_runs += frame.warp_count;
  }
  return support::Status::ok();
}

support::Status prepare_frame(const std::vector<std::uint8_t>& image, const FrameCut& frame,
                              std::uint8_t mask, bool split, bool pieces_exist, Coder* coder,
                              Pieces* pieces, StageStats* stats, FrameWork* work) {
  if (pieces_exist) {
    const support::Status encoded = encode_frame(image.data(), frame, mask, coder, pieces, stats);
    if (!encoded.is_ok()) {
      return encoded;
    }
  } else if (stats != nullptr) {
    stats->warp_runs += frame.warp_count;
  }

  if (split) {
    work->substream_count = static_cast<std::uint16_t>(kSubstreamCount);
    for (std::size_t s = 0; s < kSubstreamCount; ++s) {
      if (stats != nullptr) {
        stats->substream_transformed_bytes[s] += pieces->at[s].size();
      }
      work->raw[s] = std::move(pieces->at[s]);
    }
    return support::Status::ok();
  }

  work->substream_count = 1;
  std::vector<std::uint8_t>& combined = work->raw[0];
  combined.clear();
  if (mask != kStageNull) {
    for (std::size_t s = 0; s < kSubstreamCount; ++s) {
      put_varint(&combined, pieces->at[s].size());
    }
    for (std::size_t s = 0; s < kSubstreamCount; ++s) {
      append_payload(&combined, pieces->at[s]);
      if (stats != nullptr) {
        stats->substream_transformed_bytes[s] += pieces->at[s].size();
      }
    }
  } else {
    combined.assign(image.begin() + static_cast<std::ptrdiff_t>(frame.begin),
                    image.begin() + static_cast<std::ptrdiff_t>(frame.end));
    if (stats != nullptr) {
      stats->substream_transformed_bytes[0] += combined.size();
    }
  }
  return support::Status::ok();
}

FrameResult compress_frame(FrameWork work, std::uint8_t compressor) {
  FrameResult result;
  result.substream_count = work.substream_count;
  for (std::size_t s = 0; s < work.substream_count; ++s) {
    if (compressor == kStageNull) {
      result.payload[s] = std::move(work.raw[s]);
    } else {
      result.status = compress_substream(compressor, work.raw[s], &result.payload[s]);
      if (!result.status.is_ok()) {
        return result;
      }
    }
    result.lengths[s] = static_cast<std::uint32_t>(result.payload[s].size());
  }
  return result;
}

// A fixed set of workers drains a bounded caller-side window. submit() never
// gets more than window frames ahead of take(), so the ring slots cannot be
// overwritten and memory stays proportional to the worker count rather than
// the trace length.
class FrameEncodingPool {
 public:
  FrameEncodingPool(const std::vector<std::uint8_t>& image, const std::vector<FrameCut>& frames,
                    std::uint8_t mask, bool split, bool pieces_exist, std::uint8_t compressor,
                    std::size_t instruction_count, std::size_t workers, std::size_t slots)
      : image_(image), frames_(frames), mask_(mask), split_(split), pieces_exist_(pieces_exist),
        compressor_(compressor), instruction_count_(instruction_count), stopping_(false), queue_(),
        results_(slots), result_index_(slots, 0), ready_(slots, 0), threads_() {
    threads_.reserve(workers);
    for (std::size_t i = 0; i < workers; ++i) {
      threads_.push_back(std::thread(&FrameEncodingPool::run, this));
    }
  }

  ~FrameEncodingPool() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stopping_ = true;
    }
    changed_.notify_all();
    for (std::size_t i = 0; i < threads_.size(); ++i) {
      threads_[i].join();
    }
  }

  FrameEncodingPool(const FrameEncodingPool&) = delete;
  FrameEncodingPool& operator=(const FrameEncodingPool&) = delete;

  void submit(std::size_t index) {
    Task task;
    task.index = index;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      queue_.push_back(std::move(task));
    }
    changed_.notify_one();
  }

  FrameResult take(std::size_t index) {
    const std::size_t slot = index % results_.size();
    std::unique_lock<std::mutex> lock(mutex_);
    changed_.wait(lock, [this, slot, index] {
      return ready_[slot] != 0 && result_index_[slot] == index;
    });
    FrameResult result = std::move(results_[slot]);
    ready_[slot] = 0;
    return result;
  }

 private:
  struct Task {
    std::size_t index;
  };

  void run() {
    Coder coder(instruction_count_);
    Pieces pieces;
    for (;;) {
      Task task;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        changed_.wait(lock, [this] { return stopping_ || !queue_.empty(); });
        if (stopping_) {
          return;
        }
        task = std::move(queue_.front());
        queue_.pop_front();
      }
      FrameWork work;
      FrameResult result;
      result.status = prepare_frame(image_, frames_[task.index], mask_, split_, pieces_exist_,
                                    &coder, &pieces, nullptr, &work);
      if (result.status.is_ok()) {
        result = compress_frame(std::move(work), compressor_);
      }
      {
        std::lock_guard<std::mutex> lock(mutex_);
        const std::size_t slot = task.index % results_.size();
        results_[slot] = std::move(result);
        result_index_[slot] = task.index;
        ready_[slot] = 1;
      }
      changed_.notify_all();
    }
  }

  const std::vector<std::uint8_t>& image_;
  const std::vector<FrameCut>& frames_;
  std::uint8_t mask_;
  bool split_;
  bool pieces_exist_;
  std::uint8_t compressor_;
  std::size_t instruction_count_;
  bool stopping_;
  std::mutex mutex_;
  std::condition_variable changed_;
  std::deque<Task> queue_;
  std::vector<FrameResult> results_;
  std::vector<std::size_t> result_index_;
  std::vector<std::uint8_t> ready_;
  std::vector<std::thread> threads_;
};

support::Status decode_frame(const Pieces& pieces, std::uint8_t mask,
                             std::uint32_t record_count, Coder* coder,
                             FrameDecodeOutput* output) {
  std::vector<std::uint8_t>* out = output->records();
  coder->begin_frame();
  ByteReader in[kSubstreamCount];
  for (std::size_t s = 0; s < kSubstreamCount; ++s) {
    in[s] = ByteReader(pieces.at[s].data(), pieces.at[s].size());
  }
  const bool control = transforms(mask, kTransformControlFlow);
  const bool masks = transforms(mask, kTransformMasks);
  const bool addresses = transforms(mask, kTransformAddresses);
  const bool operands = transforms(mask, kTransformOperands);

  std::uint64_t mask_pending = 0;
  std::uint64_t address_pending = 0;
  std::uint64_t operand_pending = 0;
  std::vector<AddressElement> elements;
  std::vector<OperandElement> lane_operands;

  std::uint32_t emitted = 0;
  std::uint32_t segment_left = 0;
  std::uint32_t segment_static = 0;
  std::uint8_t pending_kind = 0;

  while (emitted < record_count) {
    std::uint8_t kind = 0;
    std::uint32_t static_id = 0;
    if (segment_left > 0) {
      kind = v1::kTypeInstruction;
      static_id = segment_static;
    } else if (!control) {
      kind = in[0].u8();
      if (!in[0].ok()) {
        return integrity("the control substream ends before the block's records do");
      }
    } else {
      const std::uint8_t op = in[0].u8();
      if (!in[0].ok()) {
        return integrity("the control substream ends before the block's records do");
      }
      pending_kind = static_cast<std::uint8_t>(op & kS1KindMask);
      if (pending_kind == kS1Context) {
        kind = v1::kTypeContextSelect;
      } else if (pending_kind == kS1Segment) {
        kind = v1::kTypeInstruction;
      } else if (pending_kind == kS1Operand) {
        kind = v1::kTypeSpinloopOperand;
      } else {
        return reserved("the control substream states operation " + std::to_string(op));
      }
      if (pending_kind == kS1Segment) {
        const std::uint32_t predicted_start =
            coder->last_static == kNoStatic
                ? kNoStatic
                : (coder->successor(coder->last_static) != kNoStatic
                       ? coder->successor(coder->last_static)
                       : coder->last_static + 1);
        if ((op & kS1FlagFirst) != 0) {
          if (predicted_start == kNoStatic) {
            return integrity("a control entry predicts a row nothing before it stated");
          }
          static_id = predicted_start;
        } else {
          const std::uint64_t base_id =
              coder->last_static == kNoStatic ? 0 : coder->last_static + 1;
          static_id = static_cast<std::uint32_t>(in[0].svarint(base_id) & 0xFFFFFFFFull);
        }
        if (!in[0].ok() || static_id >= coder->rows()) {
          return integrity("a control entry names row " + std::to_string(static_id) +
                           ", which is not a row of the instruction table");
        }
        const std::uint32_t predicted_length =
            coder->segment_length(static_id) != 0 ? coder->segment_length(static_id) : 1;
        std::uint64_t count = predicted_length;
        if ((op & (kS1FlagFirst << 1)) == 0) {
          count = in[0].varint();
        }
        if (!in[0].ok() || count == 0 || count > record_count - emitted ||
            static_cast<std::uint64_t>(static_id) + count > coder->rows()) {
          return integrity("a control entry states a segment of " + std::to_string(count) +
                           " rows that its block cannot hold");
        }
        if ((op & (kS1FlagFirst << 2)) == 0) {
          // The ordinals are read here, in one place, and served to the records
          // below from this vector.
          coder->ordinals.clear();
          for (std::uint64_t k = 0; k < count; ++k) {
            coder->ordinals.push_back(static_cast<std::uint32_t>(
                in[0].svarint(coder->next_ordinal + static_cast<std::uint32_t>(k)) & 0xFFFFFFFFull));
          }
          if (!in[0].ok()) {
            return integrity("the control substream ends inside a segment's ordinals");
          }
        } else {
          coder->ordinals.clear();
          for (std::uint64_t k = 0; k < count; ++k) {
            coder->ordinals.push_back(coder->next_ordinal + static_cast<std::uint32_t>(k));
          }
        }
        if (coder->last_static != kNoStatic) {
          coder->learn_successor(coder->last_static, static_id);
        }
        coder->learn_segment(static_id, static_cast<std::uint32_t>(count));
        coder->last_static = static_id + static_cast<std::uint32_t>(count) - 1;
        coder->next_ordinal += static_cast<std::uint32_t>(count);
        segment_left = static_cast<std::uint32_t>(count);
        segment_static = static_id;
        coder->ordinal_at = 0;
      } else if (pending_kind == kS1Operand) {
        if ((op & kS1FlagFirst) != 0) {
          if (coder->last_static == kNoStatic) {
            return integrity("an operand entry predicts a row nothing before it stated");
          }
          static_id = coder->last_static;
        } else {
          const std::uint64_t base_id = coder->last_static == kNoStatic ? 0 : coder->last_static;
          static_id = static_cast<std::uint32_t>(in[0].svarint(base_id) & 0xFFFFFFFFull);
        }
        if (!in[0].ok() || static_id >= coder->rows()) {
          return integrity("an operand entry names row " + std::to_string(static_id) +
                           ", which is not a row of the instruction table");
        }
      } else {
        // ContextSelect, decoded below where its fields are written.
        std::uint32_t launch = coder->previous_launch;
        std::uint32_t cta[3] = {coder->previous_cta[0], coder->previous_cta[1],
                                coder->previous_cta[2]};
        std::uint32_t warp_in_cta = (coder->previous_warp_in_cta + 1u) & 0xFFFFu;
        if ((op & kS1FlagFirst) == 0) {
          launch = static_cast<std::uint32_t>(in[0].varint() & 0xFFFFFFFFull);
        }
        if ((op & (kS1FlagFirst << 1)) == 0) {
          for (std::size_t i = 0; i < 3; ++i) {
            cta[i] = static_cast<std::uint32_t>(in[0].varint() & 0xFFFFFFFFull);
          }
        }
        if ((op & (kS1FlagFirst << 2)) == 0) {
          warp_in_cta = static_cast<std::uint32_t>(in[0].varint() & 0xFFFFull);
        }
        if (!in[0].ok()) {
          return integrity("the control substream ends inside a context entry");
        }
        const std::size_t at =
            output->emit(v1::kTypeContextSelect, 28, 28);
        v1::store_u32(out->data() + at + v1::kContextSelectLaunchSeq, launch);
        for (std::size_t i = 0; i < 3; ++i) {
          v1::store_u32(out->data() + at + v1::kContextSelectCta + 4 * i, cta[i]);
        }
        v1::store_u16(out->data() + at + v1::kContextSelectWarpInCta,
                      static_cast<std::uint16_t>(warp_in_cta));
        coder->previous_launch = launch;
        coder->previous_cta[0] = cta[0];
        coder->previous_cta[1] = cta[1];
        coder->previous_cta[2] = cta[2];
        coder->previous_warp_in_cta = warp_in_cta;
        coder->begin_run();
        ++emitted;
        continue;
      }
    }

    if (kind == v1::kTypeContextSelect) {
      const std::uint8_t* raw = in[0].take(v1::kContextSelectReserved16);
      if (raw == nullptr) {
        return integrity("the control substream ends inside a context record");
      }
      const std::size_t at = output->emit(v1::kTypeContextSelect, 28, 28);
      for (std::size_t b = 0; b < v1::kContextSelectReserved16; ++b) {
        (*out)[at + b] = raw[b];
      }
      coder->begin_run();
      ++emitted;
      continue;
    }
    if (kind == v1::kTypeInstruction) {
      std::uint32_t ordinal = 0;
      if (control) {
        ordinal = coder->ordinals[coder->ordinal_at];
        ++coder->ordinal_at;
        --segment_left;
        if (segment_left > 0) {
          ++segment_static;
        }
      } else {
        const std::uint8_t* raw = in[0].take(8);
        if (raw == nullptr) {
          return integrity("the control substream ends inside an instruction record");
        }
        static_id = v1::load_u32(raw);
        ordinal = v1::load_u32(raw + 4);
        if (static_id >= coder->rows()) {
          return integrity("an Instruction record names row " + std::to_string(static_id) +
                           ", which is not a row of the instruction table");
        }
      }
      std::uint64_t active = 0;
      std::uint64_t predicate = 0;
      const support::Status decoded =
          decode_masks(coder, &in[1], masks, &active, &predicate, &mask_pending);
      if (!decoded.is_ok()) {
        return decoded;
      }
      if (!addresses) {
        const std::uint16_t count = in[2].u16();
        if (!in[2].ok()) {
          return integrity("the address substream ends inside a record");
        }
        const std::uint8_t* raw = in[2].take(count * v1::kAddressElementSize);
        if (raw == nullptr) {
          return integrity("the address substream ends inside a record's elements");
        }
        elements.clear();
        for (std::size_t a = 0; a < count; ++a) {
          const std::uint8_t* element = raw + a * v1::kAddressElementSize;
          AddressElement held;
          held.lane = element[v1::kAddressLane];
          held.reserved = element[v1::kAddressReserved];
          held.allocation = v1::load_u16(element + v1::kAddressAllocationId);
          held.offset = v1::load_u64(element + v1::kAddressOffset);
          elements.push_back(held);
        }
        output->append_addresses(elements);
        const std::size_t at = output->emit(
            v1::kTypeInstruction,
            v1::kInstructionRecordFixed + count * v1::kAddressElementSize,
            v1::kInstructionRecordFixed);
        v1::store_u32(out->data() + at + v1::kInstructionRecordStaticId, static_id);
        v1::store_u32(out->data() + at + v1::kInstructionRecordWarpOrdinal, ordinal);
        v1::store_u64(out->data() + at + v1::kInstructionRecordActiveMask, active);
        v1::store_u64(out->data() + at + v1::kInstructionRecordPredicateMask, predicate);
        v1::store_u16(out->data() + at + v1::kInstructionRecordAddrCount, count);
        if (output->is_canonical()) {
          std::copy(raw, raw + count * v1::kAddressElementSize,
                    out->data() + at + v1::kInstructionRecordFixed);
        }
      } else {
        AddressState& state = coder->addresses(static_id);
        if (address_pending > 0) {
          --address_pending;
          elements.clear();
          std::uint64_t predicted = state.first_offset + state.record_stride;
          for (std::size_t a = 0; a < state.count; ++a) {
            AddressElement held;
            held.lane = state.lanes[a];
            held.allocation = state.allocation;
            held.offset = predicted;
            elements.push_back(held);
            predicted += state.lane_stride;
          }
        } else {
          const std::uint8_t op = in[2].u8();
          if (!in[2].ok()) {
            return integrity("the address substream ends before the block's records do");
          }
          if (op == kS3Hit || op == kS3HitRun) {
            std::uint64_t run = 1;
            if (op == kS3HitRun) {
              run = in[2].varint();
              if (!in[2].ok() || run < 2) {
                return integrity("the address substream states a run of " + std::to_string(run) +
                                 " hits");
              }
            }
            if (!state.seen) {
              return integrity("an address record predicts a stride its static instruction has "
                               "not stated");
            }
            address_pending = run - 1;
            elements.clear();
            std::uint64_t predicted = state.first_offset + state.record_stride;
            for (std::size_t a = 0; a < state.count; ++a) {
              AddressElement held;
              held.lane = state.lanes[a];
              held.allocation = state.allocation;
              held.offset = predicted;
              elements.push_back(held);
              predicted += state.lane_stride;
            }
          } else if (op == kS3Miss) {
            const support::Status read = decode_address_miss(state, &in[2], &elements);
            if (!read.is_ok()) {
              return read;
            }
          } else {
            return reserved("the address substream states operation " + std::to_string(op));
          }
        }
        output->append_addresses(elements);
        const std::size_t at = output->emit(
            v1::kTypeInstruction,
            v1::kInstructionRecordFixed +
                elements.size() * v1::kAddressElementSize,
            v1::kInstructionRecordFixed);
        v1::store_u32(out->data() + at + v1::kInstructionRecordStaticId, static_id);
        v1::store_u32(out->data() + at + v1::kInstructionRecordWarpOrdinal, ordinal);
        v1::store_u64(out->data() + at + v1::kInstructionRecordActiveMask, active);
        v1::store_u64(out->data() + at + v1::kInstructionRecordPredicateMask, predicate);
        v1::store_u16(out->data() + at + v1::kInstructionRecordAddrCount,
                      static_cast<std::uint16_t>(elements.size()));
        if (output->is_canonical()) {
          for (std::size_t a = 0; a < elements.size(); ++a) {
            std::uint8_t* element =
                out->data() + at + v1::kInstructionRecordFixed +
                a * v1::kAddressElementSize;
            element[v1::kAddressLane] = elements[a].lane;
            v1::store_u16(element + v1::kAddressAllocationId,
                          elements[a].allocation);
            v1::store_u64(element + v1::kAddressOffset, elements[a].offset);
          }
        }
        coder->note(static_id);
        learn_addresses(&state, elements);
      }
      ++emitted;
      continue;
    }

    // SpinloopOperand.
    if (!control) {
      const std::uint8_t* raw = in[0].take(4);
      if (raw == nullptr) {
        return integrity("the control substream ends inside an operand record");
      }
      static_id = v1::load_u32(raw);
      if (static_id >= coder->rows()) {
        return integrity("a SpinloopOperand record names row " + std::to_string(static_id) +
                         ", which is not a row of the instruction table");
      }
    }
    if (!operands) {
      const std::uint16_t count = in[3].u16();
      if (!in[3].ok()) {
        return integrity("the operand substream ends inside a record");
      }
      const std::uint8_t* raw = in[3].take(count * v1::kOperandElementSize);
      if (raw == nullptr) {
        return integrity("the operand substream ends inside a record's elements");
      }
      const std::size_t payload_bytes =
          v1::kSpinloopRecordFixed + count * v1::kOperandElementSize;
      const std::size_t at =
          output->emit(v1::kTypeSpinloopOperand, payload_bytes, payload_bytes);
      v1::store_u32(out->data() + at + v1::kSpinloopRecordStaticId, static_id);
      v1::store_u16(out->data() + at + v1::kSpinloopRecordOperandCount, count);
      for (std::size_t b = 0; b < count * v1::kOperandElementSize; ++b) {
        (*out)[at + v1::kSpinloopRecordFixed + b] = raw[b];
      }
    } else {
      OperandState& state = coder->operands(static_id);
      if (operand_pending > 0) {
        --operand_pending;
        lane_operands.clear();
        for (std::size_t o = 0; o < state.values.size(); ++o) {
          OperandElement held;
          held.lane = state.lanes[o];
          held.slot = state.slots[o];
          held.value = state.values[o];
          lane_operands.push_back(held);
        }
      } else {
        const std::uint8_t op = in[3].u8();
        if (!in[3].ok()) {
          return integrity("the operand substream ends before the block's records do");
        }
        if (op == kS4Hit || op == kS4HitRun) {
          std::uint64_t run = 1;
          if (op == kS4HitRun) {
            run = in[3].varint();
            if (!in[3].ok() || run < 2) {
              return integrity("the operand substream states a run of " + std::to_string(run) +
                               " hits");
            }
          }
          if (!state.seen) {
            return integrity("an operand record predicts values its static instruction has not "
                             "stated");
          }
          operand_pending = run - 1;
          lane_operands.clear();
          for (std::size_t o = 0; o < state.values.size(); ++o) {
            OperandElement held;
            held.lane = state.lanes[o];
            held.slot = state.slots[o];
            held.value = state.values[o];
            lane_operands.push_back(held);
          }
        } else if (op == kS4Miss) {
          const support::Status read = decode_operand_miss(state, &in[3], &lane_operands);
          if (!read.is_ok()) {
            return read;
          }
        } else {
          return reserved("the operand substream states operation " + std::to_string(op));
        }
      }
      const std::size_t payload_bytes =
          v1::kSpinloopRecordFixed +
          lane_operands.size() * v1::kOperandElementSize;
      const std::size_t at =
          output->emit(v1::kTypeSpinloopOperand, payload_bytes, payload_bytes);
      v1::store_u32(out->data() + at + v1::kSpinloopRecordStaticId, static_id);
      v1::store_u16(out->data() + at + v1::kSpinloopRecordOperandCount,
                    static_cast<std::uint16_t>(lane_operands.size()));
      for (std::size_t o = 0; o < lane_operands.size(); ++o) {
        std::uint8_t* element =
            out->data() + at + v1::kSpinloopRecordFixed + o * v1::kOperandElementSize;
        element[v1::kOperandElementLane] = lane_operands[o].lane;
        element[v1::kOperandElementSlot] = lane_operands[o].slot;
        v1::store_u64(element + v1::kOperandElementValue, lane_operands[o].value);
      }
      coder->note_operand(static_id);
      learn_operands(&state, lane_operands);
    }
    ++emitted;
  }
  return support::Status::ok();
}

support::Status compact_canonical_frame(const std::uint8_t* canonical,
                                        std::size_t canonical_size,
                                        std::uint32_t record_count,
                                        CompactDecodedFrame* out) {
  FrameDecodeOutput output(*out);
  std::vector<AddressElement> elements;
  std::size_t at = 0;
  std::uint32_t observed = 0;
  while (at < canonical_size) {
    RecordSpan record;
    const support::Status framed =
        parse_record(canonical, at, canonical_size, &record);
    if (!framed.is_ok()) {
      return framed;
    }
    const std::uint8_t* payload = canonical + record.payload_at;
    const std::size_t canonical_payload = record.next - record.payload_at;
    std::size_t compact_payload = canonical_payload;
    if (record.type == v1::kTypeInstruction) {
      const std::size_t count =
          v1::load_u16(payload + v1::kInstructionRecordAddrCount);
      read_elements(payload, count, &elements);
      output.append_addresses(elements);
      compact_payload = v1::kInstructionRecordFixed;
    }
    const std::size_t payload_at =
        output.emit(record.type, canonical_payload, compact_payload);
    std::copy(payload, payload + compact_payload,
              output.records()->data() + payload_at);
    at = record.next;
    ++observed;
  }
  if (observed != record_count) {
    return integrity("a decoded frame states " + std::to_string(record_count) +
                     " records and holds " + std::to_string(observed));
  }
  return support::Status::ok();
}

// ---------------------------------------------------------------------------
// The image
// ---------------------------------------------------------------------------

struct Geometry {
  std::size_t dynamic_offset;
  std::size_t dynamic_length;
  std::size_t prologue_length;
  std::size_t block_count;
  std::size_t index_offset;
  std::size_t index_length;
  std::size_t footer_at;
  std::size_t instruction_count;
  bool indexed;

  Geometry()
      : dynamic_offset(0),
        dynamic_length(0),
        prologue_length(0),
        block_count(0),
        index_offset(0),
        index_length(0),
        footer_at(0),
        instruction_count(0),
        indexed(false) {}
};

support::Status read_geometry(const std::uint8_t* image, std::size_t image_size,
                              Geometry* out) {
  if (image_size < v1::kHeaderSize + v1::kFooterSize) {
    return integrity("the image is shorter than a header and a footer");
  }
  const std::uint8_t* header = image;
  for (std::size_t i = 0; i < sizeof(v1::kMagic); ++i) {
    if (header[v1::kHeaderMagic + i] != static_cast<std::uint8_t>(v1::kMagic[i])) {
      return integrity("the image does not open with the nvtrc magic");
    }
  }
  const std::uint32_t schema_version =
      v1::load_u32(header + v1::kHeaderSchemaVersion);
  if (!supported_schema_version(schema_version)) {
    return integrity("the image is not at a schema version this stage pipeline reads");
  }
  out->footer_at = image_size - v1::kFooterSize;
  out->dynamic_offset = static_cast<std::size_t>(v1::load_u64(header + v1::kHeaderDynamicOffset));
  out->dynamic_length = static_cast<std::size_t>(v1::load_u64(header + v1::kHeaderDynamicLength));
  out->prologue_length = static_cast<std::size_t>(v1::load_u64(header + kHeaderPrologueLength));
  out->block_count = v1::load_u32(header + kHeaderBlockCount);
  out->index_offset = static_cast<std::size_t>(v1::load_u64(header + kHeaderIndexOffset));
  out->index_length = static_cast<std::size_t>(v1::load_u64(header + kHeaderIndexLength));
  out->instruction_count = v1::load_u32(header + v1::kHeaderInstructionCount);
  out->indexed = header[kHeaderStageFirst + 3] != kStageNull;
  if (out->dynamic_offset < v1::kHeaderSize || out->dynamic_offset > out->footer_at ||
      out->dynamic_length > out->footer_at - out->dynamic_offset) {
    return integrity("the image states a dynamic section outside itself");
  }
  if (out->prologue_length > out->dynamic_length) {
    return integrity("the image states a prologue longer than its dynamic section");
  }
  if (out->index_length != 0 &&
      (out->index_offset < out->dynamic_offset + out->dynamic_length ||
       out->index_offset > out->footer_at || out->index_length > out->footer_at - out->index_offset)) {
    return integrity("the image states an index section outside itself");
  }
  return support::Status::ok();
}

support::Status read_geometry(const std::vector<std::uint8_t>& image,
                              Geometry* out) {
  return read_geometry(image.data(), image.size(), out);
}

// The frames of the canonical image. With the index selected a frame is a
// block, header and all, and the cut is already made; with it null the frames
// are cut at the same warps_per_block boundary so that the index stage's
// selection changes the index section and nothing else.
support::Status cut_frames(const std::vector<std::uint8_t>& image, Geometry* geometry,
                           std::uint32_t warps_per_block, std::vector<FrameCut>* out) {
  out->clear();
  const std::size_t dynamic_end = geometry->dynamic_offset + geometry->dynamic_length;
  std::size_t at = geometry->dynamic_offset + geometry->prologue_length;
  if (geometry->indexed) {
    for (std::size_t b = 0; b < geometry->block_count; ++b) {
      if (at + kBlockHeaderSize > dynamic_end) {
        return integrity("a block header runs past the dynamic section");
      }
      const std::uint8_t* header = image.data() + at;
      const std::uint32_t block_bytes = v1::load_u32(header + kBlockBytes);
      if (block_bytes < kBlockHeaderSize || at + block_bytes > dynamic_end) {
        return integrity("a block of " + std::to_string(block_bytes) +
                         " bytes runs past the dynamic section");
      }
      FrameCut frame;
      frame.begin = at + kBlockHeaderSize;
      frame.end = at + block_bytes;
      frame.warp_count = v1::load_u32(header + kBlockWarpCount);
      frame.record_count = v1::load_u32(header + kBlockRecordCount);
      out->push_back(frame);
      at += block_bytes;
    }
    if (at != dynamic_end) {
      return integrity("the blocks do not fill the dynamic section");
    }
    return support::Status::ok();
  }
  if (warps_per_block == 0) {
    return integrity("a byte-changing stage over an unindexed container needs the warps_per_block "
                     "the frames are cut at, and it is zero");
  }
  // With the index null the header states no prologue length, because there the
  // field belongs to the index stage. It is derivable and is derived rather than
  // added to the header: the prologue is what precedes every warp run, a warp
  // run opens with the ContextSelect record that names its warp, so the prologue
  // ends at the first ContextSelect in the dynamic section.
  while (at < dynamic_end) {
    RecordSpan record;
    const support::Status framed = parse_record(image.data(), at, dynamic_end, &record);
    if (!framed.is_ok()) {
      return framed;
    }
    if (record.type == v1::kTypeContextSelect) {
      break;
    }
    at = record.next;
  }
  geometry->prologue_length = at - geometry->dynamic_offset;
  FrameCut frame;
  frame.begin = at;
  frame.end = at;
  frame.warp_count = 0;
  frame.record_count = 0;
  while (at < dynamic_end) {
    RecordSpan record;
    const support::Status framed = parse_record(image.data(), at, dynamic_end, &record);
    if (!framed.is_ok()) {
      return framed;
    }
    if (record.type == v1::kTypeContextSelect && frame.warp_count == warps_per_block) {
      frame.end = at;
      out->push_back(frame);
      frame.begin = at;
      frame.warp_count = 0;
      frame.record_count = 0;
    }
    if (record.type == v1::kTypeContextSelect) {
      ++frame.warp_count;
    }
    ++frame.record_count;
    at = record.next;
  }
  if (frame.record_count > 0) {
    frame.end = dynamic_end;
    out->push_back(frame);
  }
  return support::Status::ok();
}

support::Status load_payload(const std::uint8_t* at, std::size_t length, std::uint8_t compressor,
                             std::vector<std::uint8_t>* out) {
  if (compressor == kStageNull) {
    out->assign(at, at + length);
    return support::Status::ok();
  }
  return decompress_substream(at, length, out);
}

support::Status decode_stored_frame(const std::uint8_t* image,
                                    const Geometry& geometry,
                                    const V2StageSelection& stages,
                                    std::size_t at, DecodedFrame* out,
                                    CompactDecodedFrame* compact_out) {
  const std::size_t dynamic_end = geometry.dynamic_offset + geometry.dynamic_length;
  if (at < geometry.dynamic_offset + geometry.prologue_length ||
      at + kBlockHeaderSize > dynamic_end) {
    return integrity("a frame header at offset " + std::to_string(at) +
                     " is outside the framed part of the dynamic section");
  }

  const std::uint8_t* header = image + at;
  const std::uint32_t frame_bytes = v1::load_u32(header + kBlockBytes);
  const std::uint32_t warp_count = v1::load_u32(header + kBlockWarpCount);
  const std::uint32_t record_count = v1::load_u32(header + kBlockRecordCount);
  const std::uint16_t substream_count = v1::load_u16(header + kBlockSubstreamCount);
  if (frame_bytes < kBlockHeaderSize || frame_bytes > dynamic_end - at) {
    return integrity("a frame of " + std::to_string(frame_bytes) +
                     " bytes runs past the dynamic section");
  }
  if (!all_zero(header + kBlockReserved, 2)) {
    return reserved("a frame has a non-zero reserved field in its header");
  }

  const bool split = stages.substream_decomposition != kStageNull;
  const bool pieces_exist = split || stages.substream_transformation != kStageNull;
  const std::size_t expected_substreams = split ? kSubstreamCount : 1u;
  if (substream_count != expected_substreams) {
    return integrity("a frame states " + std::to_string(substream_count) +
                     " substreams and its decomposition states " +
                     std::to_string(expected_substreams));
  }
  const std::uint64_t total_records =
      v1::load_u64(image + geometry.footer_at + v1::kFooterRecordCount);
  if (record_count > total_records) {
    return integrity("a frame states " + std::to_string(record_count) +
                     " records and the container states " +
                     std::to_string(total_records) + " in total");
  }

  std::size_t payload_bytes = 0;
  for (std::size_t s = 0; s < kSubstreamCount; ++s) {
    const std::uint32_t length =
        v1::load_u32(header + kBlockSubstreamLength + 4 * s);
    if (s >= substream_count && length != 0) {
      return integrity("a frame states a length for a substream it does not carry");
    }
    payload_bytes += length;
  }
  if (payload_bytes != frame_bytes - kBlockHeaderSize) {
    return integrity("a frame's substream lengths sum to " +
                     std::to_string(payload_bytes) + " and its payload holds " +
                     std::to_string(frame_bytes - kBlockHeaderSize));
  }

  Pieces pieces;
  std::vector<std::uint8_t> payload;
  std::vector<std::uint8_t> body;
  bool compacted_directly = false;
  std::size_t payload_at = at + kBlockHeaderSize;
  if (split) {
    for (std::size_t s = 0; s < kSubstreamCount; ++s) {
      const std::uint32_t length =
          v1::load_u32(header + kBlockSubstreamLength + 4 * s);
      const support::Status loaded =
          load_payload(image + payload_at, length,
                       stages.generic_compressor, &pieces.at[s]);
      if (!loaded.is_ok()) {
        return loaded;
      }
      payload_at += length;
    }
  } else {
    const std::uint32_t length =
        v1::load_u32(header + kBlockSubstreamLength);
    if (!pieces_exist && compact_out != nullptr &&
        stages.generic_compressor == kStageNull) {
      const support::Status compacted = compact_canonical_frame(
          image + payload_at, length, record_count, compact_out);
      if (!compacted.is_ok()) {
        return compacted;
      }
      compacted_directly = true;
    } else {
      const support::Status loaded =
          load_payload(image + payload_at, length,
                       stages.generic_compressor, &payload);
      if (!loaded.is_ok()) {
        return loaded;
      }
      if (!pieces_exist) {
        body.swap(payload);
      } else {
        ByteReader in(payload.data(), payload.size());
        std::size_t piece_lengths[kSubstreamCount];
        std::size_t sum = 0;
        for (std::size_t s = 0; s < kSubstreamCount; ++s) {
          piece_lengths[s] = static_cast<std::size_t>(in.varint());
          sum += piece_lengths[s];
        }
        if (!in.ok() || sum != in.remaining()) {
          return integrity("a frame's four substream lengths do not fill its single payload");
        }
        for (std::size_t s = 0; s < kSubstreamCount; ++s) {
          const std::uint8_t* piece = in.take(piece_lengths[s]);
          if (piece == nullptr) {
            return integrity("a frame's payload ends inside a substream");
          }
          pieces.at[s].assign(piece, piece + piece_lengths[s]);
        }
      }
    }
  }
  if (pieces_exist) {
    Coder coder(geometry.instruction_count);
    support::Status decoded = support::Status::ok();
    if (out != nullptr) {
      FrameDecodeOutput output(body);
      decoded = decode_frame(pieces, stages.substream_transformation,
                             record_count, &coder, &output);
    } else {
      FrameDecodeOutput output(*compact_out);
      decoded = decode_frame(pieces, stages.substream_transformation,
                             record_count, &coder, &output);
    }
    if (!decoded.is_ok()) {
      return decoded;
    }
  } else if (compact_out != nullptr && !compacted_directly) {
    compact_out->transient_canonical_bytes = body.size();
    const support::Status compacted = compact_canonical_frame(
        body.data(), body.size(), record_count, compact_out);
    if (!compacted.is_ok()) {
      return compacted;
    }
  }

  if (out != nullptr) {
    out->stored_bytes = frame_bytes;
    out->warp_count = warp_count;
    out->record_count = record_count;
    out->records.swap(body);
  } else {
    compact_out->stored_bytes = frame_bytes;
    compact_out->warp_count = warp_count;
    compact_out->record_count = record_count;
  }
  return support::Status::ok();
}

void append_payload(std::vector<std::uint8_t>* out, const std::vector<std::uint8_t>& payload) {
  out->insert(out->end(), payload.begin(), payload.end());
}

}  // namespace

StageStats::StageStats()
    : canonical_bytes(0),
      stored_bytes(0),
      prologue_bytes(0),
      frame_header_bytes(0),
      index_bytes(0),
      fixed_bytes(0),
      substream_transformed_bytes(),
      substream_stored_bytes(),
      warp_runs(0),
      instruction_records(0),
      operand_records(0),
      address_records(0),
      address_hits(0),
      stride_rows() {
  for (std::size_t s = 0; s < kSubstreamCount; ++s) {
    substream_transformed_bytes[s] = 0;
    substream_stored_bytes[s] = 0;
  }
}

DecodedFrame::DecodedFrame()
    : stored_bytes(0), warp_count(0), record_count(0), records() {}

CompactDecodedFrame::CompactDecodedFrame()
    : stored_bytes(0),
      warp_count(0),
      record_count(0),
      canonical_record_bytes(0),
      transient_canonical_bytes(0),
      records(),
      address_shapes(),
      address_values(),
      relative_offsets(),
      explicit_lanes(),
      explicit_reserved(),
      explicit_allocations(),
      explicit_offsets() {}

std::uint64_t CompactDecodedFrame::decoded_bytes() const {
  return records.size() +
         address_shapes.size() * sizeof(CompactAddressShape) +
         address_values.size() * sizeof(CompactAddressValues) +
         relative_offsets.size() * sizeof(std::uint32_t) +
         explicit_lanes.size() * sizeof(std::uint8_t) +
         explicit_reserved.size() * sizeof(std::uint8_t) +
         explicit_allocations.size() * sizeof(std::uint16_t) +
         explicit_offsets.size() * sizeof(std::uint64_t);
}

support::Status validate_stage_selection(const V2StageSelection& stages) {
  if (stages.substream_decomposition > kDecomposeFour) {
    return reserved("the substream decomposition of spec-01 s.7.2 is selected at implementation " +
                    std::to_string(stages.substream_decomposition) +
                    ", and this build implements 0 and 1");
  }
  if (stages.substream_transformation > kTransformAll) {
    return reserved("the per-substream transformation of spec-01 s.7.2 is selected at "
                    "implementation " +
                    std::to_string(stages.substream_transformation) +
                    ", and the mask over the four substreams is 0 through 15");
  }
  if (stages.generic_compressor > kCompressorZstd) {
    return reserved("the generic compressor of spec-01 s.7.2 is selected at implementation " +
                    std::to_string(stages.generic_compressor) +
                    ", and this build implements 0 for null, 1 for LZ4 and 2 for zstd");
  }
  if (stages.block_index != kStageNull && stages.block_index != kBlockIndexSorted) {
    return reserved("block index selection " + std::to_string(stages.block_index) +
                    " is outside the set this build implements");
  }
  return support::Status::ok();
}

support::Status stage_forward(const std::vector<std::uint8_t>& canonical_image,
                              const V2StageSelection& stages, std::uint32_t warps_per_block,
                              std::vector<std::uint8_t>* out, StageStats* stats) {
  const support::Status admitted = validate_stage_selection(stages);
  if (!admitted.is_ok()) {
    return admitted;
  }
  Geometry geometry;
  const support::Status read = read_geometry(canonical_image, &geometry);
  if (!read.is_ok()) {
    return read;
  }
  for (std::size_t s = 0; s < 3; ++s) {
    if (canonical_image[kHeaderStageFirst + s] != kStageNull) {
      return integrity("stage_forward was handed an image that already carries a byte-changing "
                       "stage at selection byte " +
                       std::to_string(s));
    }
  }
  if (!stages_change_bytes(stages)) {
    *out = canonical_image;
    return support::Status::ok();
  }

  std::vector<FrameCut> frames;
  const support::Status cut = cut_frames(canonical_image, &geometry, warps_per_block, &frames);
  if (!cut.is_ok()) {
    return cut;
  }

  const std::uint8_t decomposition = stages.substream_decomposition;
  const std::uint8_t mask = stages.substream_transformation;
  const std::uint8_t compressor = stages.generic_compressor;
  const bool split = decomposition != kStageNull;
  const bool pieces_exist = split || mask != kStageNull;

  const std::size_t body_at = geometry.dynamic_offset + geometry.prologue_length;
  out->assign(canonical_image.begin(), canonical_image.begin() + static_cast<std::ptrdiff_t>(body_at));

  if (stats != nullptr) {
    stats->stride_rows.assign(geometry.instruction_count, StrideRow());
  }

  const auto append_frame = [&](const FrameCut& frame,
                                FrameResult* result) -> support::Status {
    if (!result->status.is_ok()) {
      return result->status;
    }
    const std::size_t frame_at = out->size();
    out->resize(frame_at + kBlockHeaderSize, 0);
    for (std::size_t s = 0; s < kSubstreamCount; ++s) {
      out->insert(out->end(), result->payload[s].begin(), result->payload[s].end());
      if (stats != nullptr) {
        stats->substream_stored_bytes[s] += result->payload[s].size();
      }
    }

    std::uint8_t* header = out->data() + frame_at;
    v1::store_u32(header + kBlockBytes, static_cast<std::uint32_t>(out->size() - frame_at));
    v1::store_u32(header + kBlockWarpCount, frame.warp_count);
    v1::store_u32(header + kBlockRecordCount, frame.record_count);
    v1::store_u16(header + kBlockSubstreamCount, result->substream_count);
    for (std::size_t s = 0; s < kSubstreamCount; ++s) {
      v1::store_u32(header + kBlockSubstreamLength + 4 * s, result->lengths[s]);
    }
    if (stats != nullptr) {
      stats->frame_header_bytes += kBlockHeaderSize;
    }
    return support::Status::ok();
  };

  // Every frame resets its predictor state, so a fixed worker set performs the
  // transformation and compression together. At most two frames per worker are
  // in flight and completed frames are appended in canonical order. Statistics
  // stay on the serial path because nvas-size asks for per-row aggregation and
  // its measurement is not the tracer's write-time path.
  const unsigned hardware_workers = std::thread::hardware_concurrency();
  std::size_t worker_count =
      std::min<std::size_t>(frames.size(),
                            std::max<std::size_t>(1u, std::min<unsigned>(hardware_workers, 8u)));
  if (stats != nullptr || geometry.dynamic_length < kParallelEncodingMinimumBytes) {
    worker_count = std::min<std::size_t>(frames.size(), 1u);
  }
  const std::size_t window = worker_count * 2u;
  std::unique_ptr<FrameEncodingPool> pool;
  if (worker_count > 1) {
    pool.reset(new FrameEncodingPool(canonical_image, frames, mask, split, pieces_exist, compressor,
                                     geometry.instruction_count, worker_count, window));
  }
  std::unique_ptr<Coder> serial_coder;
  Pieces serial_pieces;
  if (pool == nullptr) {
    serial_coder.reset(new Coder(geometry.instruction_count));
  }

  std::size_t submitted = 0;
  std::size_t consumed = 0;
  for (std::size_t f = 0; f < frames.size(); ++f) {
    if (pool != nullptr) {
      pool->submit(f);
      ++submitted;
      if (submitted - consumed == window) {
        FrameResult result = pool->take(consumed);
        const support::Status appended = append_frame(frames[consumed], &result);
        if (!appended.is_ok()) {
          return appended;
        }
        ++consumed;
      }
    } else {
      FrameWork work;
      const support::Status prepared = prepare_frame(canonical_image, frames[f], mask, split,
                                                     pieces_exist, serial_coder.get(),
                                                     &serial_pieces, stats, &work);
      if (!prepared.is_ok()) {
        return prepared;
      }
      FrameResult result = compress_frame(std::move(work), compressor);
      const support::Status appended = append_frame(frames[f], &result);
      if (!appended.is_ok()) {
        return appended;
      }
    }
  }

  while (consumed < submitted) {
    FrameResult result = pool->take(consumed);
    const support::Status appended = append_frame(frames[consumed], &result);
    if (!appended.is_ok()) {
      return appended;
    }
    ++consumed;
  }

  const std::size_t stored_dynamic_length = out->size() - geometry.dynamic_offset;
  const std::size_t stored_index_at = out->size();
  if (geometry.index_length != 0) {
    out->insert(out->end(),
                canonical_image.begin() + static_cast<std::ptrdiff_t>(geometry.index_offset),
                canonical_image.begin() +
                    static_cast<std::ptrdiff_t>(geometry.index_offset + geometry.index_length));
  }
  out->insert(out->end(),
              canonical_image.begin() + static_cast<std::ptrdiff_t>(geometry.footer_at),
              canonical_image.end());

  std::uint8_t* header = out->data();
  header[kHeaderStageFirst + 0] = decomposition;
  header[kHeaderStageFirst + 1] = mask;
  header[kHeaderStageFirst + 2] = compressor;
  v1::store_u64(header + v1::kHeaderDynamicLength, stored_dynamic_length);
  // Stated whatever the index stage selected, because the inverse reads them to
  // find the first frame and to know how many follow. With the index null the
  // canonical image states zero in both, and the inverse writes zero back.
  v1::store_u64(header + kHeaderPrologueLength, geometry.prologue_length);
  v1::store_u32(header + kHeaderBlockCount, static_cast<std::uint32_t>(frames.size()));
  if (geometry.index_length != 0) {
    v1::store_u64(header + kHeaderIndexOffset, stored_index_at);
  }

  if (stats != nullptr) {
    stats->canonical_bytes = canonical_image.size();
    stats->stored_bytes = out->size();
    stats->prologue_bytes = geometry.prologue_length;
    stats->index_bytes = geometry.index_length;
    stats->fixed_bytes = geometry.dynamic_offset + v1::kFooterSize;
    std::vector<StrideRow> rows;
    for (std::size_t i = 0; i < stats->stride_rows.size(); ++i) {
      if (stats->stride_rows[i].records != 0) {
        rows.push_back(stats->stride_rows[i]);
      }
    }
    stats->stride_rows.swap(rows);
  }
  return support::Status::ok();
}

support::Status stage_inverse_frame(const std::vector<std::uint8_t>& stored_image,
                                    std::size_t frame_offset,
                                    DecodedFrame* out) {
  return stage_inverse_frame(stored_image.data(), stored_image.size(),
                             frame_offset, out);
}

support::Status stage_inverse_frame(const std::uint8_t* stored_image,
                                    std::size_t stored_size,
                                    std::size_t frame_offset,
                                    DecodedFrame* out) {
  Geometry geometry;
  const support::Status read = read_geometry(stored_image, stored_size, &geometry);
  if (!read.is_ok()) {
    return read;
  }
  V2StageSelection stages;
  stages.substream_decomposition = stored_image[kHeaderStageFirst + 0];
  stages.substream_transformation = stored_image[kHeaderStageFirst + 1];
  stages.generic_compressor = stored_image[kHeaderStageFirst + 2];
  stages.block_index = stored_image[kHeaderStageFirst + 3];
  const support::Status admitted = validate_stage_selection(stages);
  if (!admitted.is_ok()) {
    return admitted;
  }
  return decode_stored_frame(stored_image, geometry, stages, frame_offset, out,
                             nullptr);
}

support::Status stage_inverse_frame_compact(const std::uint8_t* stored_image,
                                            std::size_t stored_size,
                                            std::size_t frame_offset,
                                            CompactDecodedFrame* out) {
  Geometry geometry;
  const support::Status read =
      read_geometry(stored_image, stored_size, &geometry);
  if (!read.is_ok()) {
    return read;
  }
  V2StageSelection stages;
  stages.substream_decomposition = stored_image[kHeaderStageFirst + 0];
  stages.substream_transformation = stored_image[kHeaderStageFirst + 1];
  stages.generic_compressor = stored_image[kHeaderStageFirst + 2];
  stages.block_index = stored_image[kHeaderStageFirst + 3];
  const support::Status admitted = validate_stage_selection(stages);
  if (!admitted.is_ok()) {
    return admitted;
  }
  *out = CompactDecodedFrame();
  return decode_stored_frame(stored_image, geometry, stages, frame_offset,
                             nullptr, out);
}

support::Status stage_inverse(const std::vector<std::uint8_t>& stored_image,
                              std::vector<std::uint8_t>* out) {
  Geometry geometry;
  const support::Status read = read_geometry(stored_image, &geometry);
  if (!read.is_ok()) {
    return read;
  }
  V2StageSelection stages;
  stages.substream_decomposition = stored_image[kHeaderStageFirst + 0];
  stages.substream_transformation = stored_image[kHeaderStageFirst + 1];
  stages.generic_compressor = stored_image[kHeaderStageFirst + 2];
  stages.block_index = stored_image[kHeaderStageFirst + 3];
  const support::Status admitted = validate_stage_selection(stages);
  if (!admitted.is_ok()) {
    return admitted;
  }
  if (!stages_change_bytes(stages)) {
    *out = stored_image;
    return support::Status::ok();
  }

  const std::size_t body_at = geometry.dynamic_offset + geometry.prologue_length;
  out->assign(stored_image.begin(), stored_image.begin() + static_cast<std::ptrdiff_t>(body_at));

  const std::size_t dynamic_end = geometry.dynamic_offset + geometry.dynamic_length;
  std::size_t at = body_at;

  for (std::size_t f = 0; f < geometry.block_count; ++f) {
    DecodedFrame frame;
    const support::Status decoded =
        decode_stored_frame(stored_image.data(), geometry, stages, at, &frame,
                            nullptr);
    if (!decoded.is_ok()) {
      return decoded;
    }

    if (geometry.indexed) {
      const std::size_t block_at = out->size();
      out->resize(block_at + kBlockHeaderSize, 0);
      std::uint8_t* rebuilt = out->data() + block_at;
      v1::store_u32(rebuilt + kBlockBytes,
                    static_cast<std::uint32_t>(kBlockHeaderSize + frame.records.size()));
      v1::store_u32(rebuilt + kBlockWarpCount, frame.warp_count);
      v1::store_u32(rebuilt + kBlockRecordCount, frame.record_count);
      v1::store_u16(rebuilt + kBlockSubstreamCount, 1);
      v1::store_u32(rebuilt + kBlockSubstreamLength,
                    static_cast<std::uint32_t>(frame.records.size()));
    }
    append_payload(out, frame.records);
    at += frame.stored_bytes;
  }
  if (at != dynamic_end) {
    return integrity("the frames do not fill the dynamic section");
  }

  const std::size_t canonical_dynamic_length = out->size() - geometry.dynamic_offset;
  const std::size_t canonical_index_at = out->size();
  if (geometry.index_length != 0) {
    out->insert(out->end(),
                stored_image.begin() + static_cast<std::ptrdiff_t>(geometry.index_offset),
                stored_image.begin() +
                    static_cast<std::ptrdiff_t>(geometry.index_offset + geometry.index_length));
  }
  out->insert(out->end(), stored_image.begin() + static_cast<std::ptrdiff_t>(geometry.footer_at),
              stored_image.end());

  std::uint8_t* header = out->data();
  header[kHeaderStageFirst + 0] = kStageNull;
  header[kHeaderStageFirst + 1] = kStageNull;
  header[kHeaderStageFirst + 2] = kStageNull;
  v1::store_u64(header + v1::kHeaderDynamicLength, canonical_dynamic_length);
  v1::store_u64(header + kHeaderPrologueLength, geometry.indexed ? geometry.prologue_length : 0);
  v1::store_u32(header + kHeaderBlockCount,
                geometry.indexed ? static_cast<std::uint32_t>(geometry.block_count) : 0);
  if (geometry.index_length != 0) {
    v1::store_u64(header + kHeaderIndexOffset, canonical_index_at);
  }
  return support::Status::ok();
}

}  // namespace v2
}  // namespace trace
}  // namespace nvarchsim
