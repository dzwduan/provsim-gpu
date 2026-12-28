#ifndef NVARCHSIM_SRC_TRACE_V2_STAGE_H
#define NVARCHSIM_SRC_TRACE_V2_STAGE_H

#include <cstddef>
#include <cstdint>
#include <vector>

#include "support/status.h"
#include "trace/v2_layout.h"
#include "trace/v2_writer.h"

// The v2 encoding stages of spec-01 s.7.2, as a pair of functions over a whole
// container image. This header is the interface; whoever adds a stage
// implements against what is stated here and changes nothing above it.
//
// ---------------------------------------------------------------------------
// What a stage is
// ---------------------------------------------------------------------------
//
// A stage is a transformation of the bytes a container occupies. It changes how
// many bytes the trace takes and it changes nothing about what the trace means:
// the schema of spec-01 section 3 is what a reader delivers, and every stage
// selection delivers the same schema from the same run. A stage is therefore
// not a format. A transformation preserves the input schema version, whether
// it is base schema 2 or the schema 3 memcpy-offset extension, and a selection
// is a byte in the header rather than a new container.
//
// The four stages, in the order s.7.2 lists them and in the order they are
// applied, are the substream decomposition, the per-substream transformation,
// the generic compressor and the block index. The first three change bytes and
// are this interface's; the fourth is a section of the file that the writer
// builds and the reader checks, and it is not applied through here.
//
// ---------------------------------------------------------------------------
// The canonical image
// ---------------------------------------------------------------------------
//
// Everything below is defined against one artefact: the null-stage image, the
// container this project's v2 writer produces with the three byte-changing
// stages null. In schema 2 that image is a v1 record stream by layout. Schema 3
// adds the self-framed extended memcpy type and changes nothing about canonical
// byte positions.
//
//     null-stage image  --stage_forward-->  stored image
//     stored image      --stage_inverse-->  null-stage image
//
// stage_inverse must reproduce the null-stage image byte for byte. Not an
// equivalent record stream, not the same events in a different order: the same
// bytes. Two consequences follow and both are load-bearing.
//
// The block index needs no separate treatment. Its entries are file offsets
// into the canonical image, so they are the same 40 bytes whatever the three
// byte-changing stages did, and the index section is copied through both
// directions unchanged. That is what makes "the stages preserve the index" a
// property of the definition rather than a property that has to be maintained.
// A reader that has run stage_inverse holds the image the index describes.
//
// Exactness is checked directly. Write one request twice, once with
// the stages null and once with them selected, run stage_inverse on the second,
// and compare. tests/trace/v2/ does exactly that.
//
// ---------------------------------------------------------------------------
// What a stage may assume about what precedes it
// ---------------------------------------------------------------------------
//
// The three byte-changing stages are applied in one pass over the canonical
// image and each one's input is stated, not discovered:
//
//   substream decomposition   sees a frame's records as records. It may assume
//                             every record is one of the three a warp run can
//                             hold and that its fields are within the bounds
//                             spec-01 s.4.4 and s.5 state, because the writer
//                             validated them before the canonical image existed.
//                             It may not assume anything about a record's file
//                             offset: a frame is decoded from its own bytes.
//
//   per-substream transform   sees one substream's values and the substreams
//                             decoded before it in the fixed order S1, S2, S3,
//                             S4, for the same record. S3 reads the active mask
//                             S2 carried; S2 reads nothing but its own values.
//                             It may not read a later substream and it may not
//                             read another frame: every stream's coder state
//                             starts empty at each frame, which is what keeps a
//                             frame independently decodable.
//
//   generic compressor        sees one substream as opaque bytes. It may assume
//                             nothing about them and it reads no other
//                             substream, which is what lets the selection
//                             change without the other two stages changing.
//
// A stage may not assume that a stage before it was selected. Each of the four
// combinations of decomposition and transformation is a defined encoding, and
// the compressor applies to whichever substreams the decomposition produced.
//
// ---------------------------------------------------------------------------
// How a selection is expressed
// ---------------------------------------------------------------------------
//
// Four u8 keys in the writer's configuration, loaded by load_v2_write_options,
// and the same four bytes at header offset 84 so that a reader learns the
// selection from the file and never from its own configuration:
//
//   trace.v2.stage.substream_decomposition    0 null, one substream per frame
//                                             1 four substreams, S1..S4
//
//   trace.v2.stage.substream_transformation   a mask over the four substreams:
//                                             0 null, bit 0 S1, bit 1 S2,
//                                             bit 2 S3, bit 3 S4, so 15 is all
//                                             four. A substream whose bit is
//                                             clear is written as the record
//                                             bytes it holds
//
//   trace.v2.stage.generic_compressor         0 null, 1 LZ4, 2 zstd
//
//   trace.v2.stage.block_index                0 null, 1 the sorted array
//
// The mask is a closed set of sixteen values and not an open bit field: a value
// outside 0..15 is NVTRC-E-RESERVED-VALUE, as a selection outside any stage's
// stated set is. It is a mask rather than an enumeration of the useful
// combinations because plan-l1-v2-stages AC-6 attributes stored bytes to S1
// through S4 by turning one substream's transformation off and re-measuring,
// and an enumeration would make that attribution a different encoding each time.
//
// ---------------------------------------------------------------------------
// What the stored image looks like
// ---------------------------------------------------------------------------
//
//   0            128                            dynamic_offset
//   | header 128 | static section, unchanged   |
//                                               | prologue, unchanged bytes   |
//                                               | frame 0 | frame 1 | ... |
//   index_offset                                 footer_offset
//   | the canonical image's index, unchanged    | footer 128 |
//
// A frame is the 32-byte block header of v2_layout.h followed by
// substream_count substream payloads in order. When the block index is selected
// a frame is one block of the canonical image and carries that block's own
// warp_count and record_count; when it is null the canonical image has no block
// headers and the frames are cut at the same warps_per_block boundary anyway,
// so that turning the index off changes the index section and nothing else.
//
// When the compressor is null a substream payload is the substream's bytes.
// When it is not, the payload is a one-byte method, a four-byte decompressed
// length and the codec's output, and the method may be 0 for a substream the
// codec did not shrink. The length is there because LZ4's block interface needs
// the destination size before it decodes, and the method is there so that a
// substream the codec could not shrink costs five bytes rather than a copy that
// grew.
//
// ---------------------------------------------------------------------------
// What it costs to reach one warp
// ---------------------------------------------------------------------------
//
// A frame is independently decodable. The compressor never spans one and every
// predictor's state starts empty at each frame, so decoding frame k needs
// frame k's bytes and nothing before them. The frame a warp is in is derivable
// from the frame headers alone -- walk block_bytes, prefix-sum warp_count --
// and that walk touches 32 bytes a frame and no payload. So the format supports
// answering "give me warp W" by decoding one frame, with no field added to it
// and no second index.
//
// V2Reader uses that boundary for indexed containers. It builds a directory
// from frame headers and the sorted index, then decodes a frame when a warp in
// it is admitted. Frames with live cursors remain cached; inactive frames use a
// small LRU. An index-null container still needs a sequential canonical stream
// and uses stage_inverse over the whole image.
//
// warps_per_block is used only when the block index is null. An indexed
// canonical image already carries its block boundaries and the frames are cut
// on them, so turning the index off changes the index section and nothing else
// about where a frame begins.
//
// ---------------------------------------------------------------------------
// Which numbers come back out
// ---------------------------------------------------------------------------
//
// StageStats is filled by stage_forward, because the forward direction is where
// a byte count and a prediction outcome both exist at once. plan-l1-v2-stages
// AC-6 asks for stored bytes attributed per substream and for the S3 stride hit
// rate beside them, and a mean reported without the hit rate is a figure that
// cannot be read: 1.0 byte at a 99% hit rate and 1.0 byte at a 60% hit rate are
// different claims about the next workload. The per-static-instruction rows are
// there for the same reason at a finer grain -- one badly predicted instruction
// inside a kernel is invisible in a per-kernel mean.
//
// A measurement gets both from one call and not from two runs of the writer:
// write the request with the three stages null, which is the canonical image,
// then call stage_forward on it once per selection. stored_bytes and
// address_hits over address_records come out of the same call over the same
// bytes, so the hit rate is the one that produced that byte count. Nothing in
// V2WriteRequest carries a StageStats back, deliberately -- the writer's seam
// is what a container is, and a prediction outcome is not part of one.

namespace nvarchsim {
namespace trace {
namespace v2 {

// Substream decomposition selections.
inline constexpr std::uint8_t kDecomposeFour = 1;

// Per-substream transformation mask bits, S1 through S4 of spec-01 s.7.2.
inline constexpr std::uint8_t kTransformControlFlow = 0x1;  // S1
inline constexpr std::uint8_t kTransformMasks = 0x2;        // S2
inline constexpr std::uint8_t kTransformAddresses = 0x4;    // S3
inline constexpr std::uint8_t kTransformOperands = 0x8;     // S4
inline constexpr std::uint8_t kTransformAll = 0xF;

// Generic compressor selections.
inline constexpr std::uint8_t kCompressorLz4 = 1;
inline constexpr std::uint8_t kCompressorZstd = 2;

// The number of substreams a selected decomposition produces. Four, and spec-01
// s.7.2 names all four, so a fifth is a spec change and not an implementation
// choice. kBlockSubstreamSlots is the four the block header has room for.
inline constexpr std::size_t kSubstreamCount = 4;

// How one static instruction's addresses were predicted, over one container.
//
// A record counts here when it carried at least one address. A hit is a record
// whose addresses stage_forward reproduced from the predictor alone: the first
// lane's offset from the last offset and the last inter-record stride, and the
// remaining lanes from the last inter-lane stride. Anything else is a miss,
// including the first record of a static instruction in a frame, which has no
// state to predict from.
struct StrideRow {
  std::uint32_t static_id;
  std::uint64_t records;
  std::uint64_t hits;
};

// What one call to stage_forward produced, for plan-l1-v2-stages AC-6 and for
// nothing the encoding itself reads.
struct StageStats {
  std::uint64_t canonical_bytes;  // the whole null-stage image
  std::uint64_t stored_bytes;     // the whole image stage_forward produced
  std::uint64_t prologue_bytes;   // copied through, in both
  std::uint64_t frame_header_bytes;
  std::uint64_t index_bytes;
  std::uint64_t fixed_bytes;  // header, static section and footer, in both

  // Per substream, over every frame. transformed_bytes is what the
  // transformation produced and stored_bytes is what the compressor stored,
  // the five-byte prefix included, so the difference between them is what the
  // compressor contributed and nothing else.
  std::uint64_t substream_transformed_bytes[kSubstreamCount];
  std::uint64_t substream_stored_bytes[kSubstreamCount];

  std::uint64_t warp_runs;
  std::uint64_t instruction_records;
  std::uint64_t operand_records;

  // S3, over the whole container and per static instruction. address_records is
  // the denominator of the hit rate and instruction_records is not: an
  // instruction that carries no address neither hits nor misses.
  std::uint64_t address_records;
  std::uint64_t address_hits;
  std::vector<StrideRow> stride_rows;  // ascending by static_id

  StageStats();
};

struct DecodedFrame {
  DecodedFrame();

  std::uint32_t stored_bytes;
  std::uint32_t warp_count;
  std::uint32_t record_count;
  std::vector<std::uint8_t> records;
};

// The indexed reader keeps instruction headers and fixed payloads in record
// order, but does not retain the canonical 12-byte element for every lane
// address. Most address lists are one allocation and one affine sequence over
// their ascending lanes. Irregular offsets within a 32-bit span share a
// 64-bit base. Mixed allocations, wider spans and invalid lane or reserved
// values stay explicit so deferred validation retains its original diagnostic.
struct CompactAddressShape {
  std::uint32_t lane_mask;
  std::uint16_t allocation_id;
  std::uint8_t representation;
};

struct CompactAddressValues {
  // Affine rows store (first offset, stride). Other rows store the first
  // array index and the base offset, which is zero for explicit rows.
  std::uint64_t primary;
  std::uint64_t stride_or_base;
};

inline constexpr std::uint8_t kCompactAddressAffine = 0;
inline constexpr std::uint8_t kCompactAddressExplicit = 1;
inline constexpr std::uint8_t kCompactAddressRelative32 = 2;

struct CompactDecodedFrame {
  CompactDecodedFrame();

  std::uint32_t stored_bytes;
  std::uint32_t warp_count;
  std::uint32_t record_count;
  std::uint64_t canonical_record_bytes;
  std::uint64_t transient_canonical_bytes;
  std::vector<std::uint8_t> records;
  std::vector<CompactAddressShape> address_shapes;
  std::vector<CompactAddressValues> address_values;
  std::vector<std::uint32_t> relative_offsets;
  std::vector<std::uint8_t> explicit_lanes;
  std::vector<std::uint8_t> explicit_reserved;
  std::vector<std::uint16_t> explicit_allocations;
  std::vector<std::uint64_t> explicit_offsets;

  std::uint64_t decoded_bytes() const;
};

// NVTRC-E-RESERVED-VALUE when any of the four selections is outside the set
// this build implements. Called by the writer before it builds anything and by
// the reader before it parses anything, so that one table decides both.
support::Status validate_stage_selection(const V2StageSelection& stages);

// Whether the three byte-changing stages leave the canonical image alone. False
// is the Stage 4 selection and is the path that must stay byte-identical.
inline bool stages_change_bytes(const V2StageSelection& stages) {
  return stages.substream_decomposition != kStageNull ||
         stages.substream_transformation != kStageNull ||
         stages.generic_compressor != kStageNull;
}

// canonical_image is a container this build's v2 writer produced with the three
// byte-changing stages null. warps_per_block cuts the frames and must be the
// value the canonical image was written with, so that a frame holds the warps a
// block holds. stats may be null.
//
// The produced image carries the selection at header offset 84 and a complete footer.
support::Status stage_forward(const std::vector<std::uint8_t>& canonical_image,
                              const V2StageSelection& stages, std::uint32_t warps_per_block,
                              std::vector<std::uint8_t>* out, StageStats* stats);

// The inverse. stored_image is what stage_forward produced; out receives the
// canonical image it was produced from, byte for byte.
support::Status stage_inverse(const std::vector<std::uint8_t>& stored_image,
                              std::vector<std::uint8_t>* out);

// Decodes one frame to the canonical record bytes that follow its block
// header. Predictor and compressor state are frame-local, so this produces the
// same bytes stage_inverse appends for the frame without decoding any other
// frame.
support::Status stage_inverse_frame(const std::vector<std::uint8_t>& stored_image,
                                    std::size_t frame_offset, DecodedFrame* out);
support::Status stage_inverse_frame(const std::uint8_t* stored_image,
                                    std::size_t stored_size,
                                    std::size_t frame_offset, DecodedFrame* out);

// The indexed-reader inverse. It decodes the same frame and validates the same
// stage state as stage_inverse_frame, while retaining lane addresses in the
// compact structured representation above. Its record stream omits only the
// address elements after an Instruction record's fixed payload.
support::Status stage_inverse_frame_compact(const std::uint8_t* stored_image,
                                            std::size_t stored_size,
                                            std::size_t frame_offset,
                                            CompactDecodedFrame* out);

}  // namespace v2
}  // namespace trace
}  // namespace nvarchsim

#endif  // NVARCHSIM_SRC_TRACE_V2_STAGE_H
