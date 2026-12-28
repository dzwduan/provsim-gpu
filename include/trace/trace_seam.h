#ifndef NVARCHSIM_TRACE_TRACE_SEAM_H
#define NVARCHSIM_TRACE_TRACE_SEAM_H

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>

#include "support/config_tree.h"
#include "support/status.h"
#include "trace/target.h"

// The trace seam. spec-01 section 3 is the normative definition of what a trace
// carries and this header is its C++ statement; spec-00 section 5.2 gives the
// seam's shape only and says so.
//
// Field names here are normative, because two independently written encodings
// must agree on them and because the two encodings are written in two
// worktrees. Nothing below is a forward declaration, and the two that would
// most plausibly have been are the two a caller cannot use at all without a
// layout: spec-01 s.7.5 compares the static tables row for row from outside
// this layer, and s.3.8 has the caller allocate the cursor. What the trace
// layer still decides is where the four tables are stored and what a cursor's
// words mean, and this header states neither.
//
// Nothing above this layer sees a byte, a raw word or a decoding. That is
// structural rather than a convention: StaticInstruction has no raw_word
// member, so a second decoder cannot appear above L1 even by accident.

namespace nvarchsim {
namespace trace {

// The memory shape an instruction row carries, and the shape a MemoryAccess
// carries with it into the model. Both enumerator sets are fixed by spec-01
// s.3.3 and both are stated here rather than left opaque: model_seam.h holds
// them by value, and every consumer above this layer selects on the
// enumerators, which an opaque enumeration lets it hold but not name.
enum class MemorySpace : std::uint8_t {
  None = 0,
  Global,
  Local,
  Shared,
  Constant,
  Generic,
  Texture,
  Surface,
};

enum class AccessKind : std::uint8_t {
  None = 0,
  Load,
  Store,
  Atomic,
  Reduction,
  AsyncCopy,
};

// How the producer observed an allocation mapping. This is not a page-size
// inference: CUDA's ordinary allocation and module-global APIs expose a range
// but do not state which GPU PTE size backs it.
enum class AllocationMappingKind : std::uint8_t {
  Unknown = 0,
  Device,
  Managed,
  ModuleGlobal,
};

// The GPU page size explicitly reported for a mapping. Unknown is a first-class
// value, not a default page size. The other values are the sm_89 PTE classes
// supported by the installed Ada MMU source; a producer may select one only
// when the allocation API or mapping source actually identifies it.
enum class AllocationPageClass : std::uint8_t {
  Unknown = 0,
  Page4KiB,
  Page64KiB,
  Page2MiB,
  Page512MiB,
};

// Not an opcode enumeration -- base_opcode is that -- but the closed set of
// shapes the timing model dispatches on differently. spec-01 s.3.3.
enum class InstructionClass : std::uint8_t {
  FixedLatency = 0,  // arithmetic, logic, movement, MMA
  Memory,            // anything reaching the memory hierarchy
  Barrier,           // DEPBAR, LDGDEPBAR, BAR, MEMBAR
  Branch,            // BRA, BSSY, BSYNC, YIELD, EXIT, RET, CALL
  SpecialFunction,   // MUFU and the transcendental unit
};

inline constexpr std::uint32_t kBaseOpcodeBarSync = 5;
inline constexpr std::uint32_t kBaseOpcodeDeferredBarrier = 112;
inline constexpr std::uint32_t kBaseOpcodeHmnmx2 = 113;
inline constexpr std::uint32_t kBaseOpcodeMovm = 114;
inline constexpr std::uint32_t kBaseOpcodeUp2ur = 115;
inline constexpr std::uint32_t kBaseOpcodeFset = 116;
inline constexpr std::uint32_t kBaseOpcodeCctlIvall = 117;
inline constexpr std::uint32_t kBaseOpcodeUvimnmx = 118;

// spec-01 s.3.4, stated before the row of s.3.3 that holds eight of them
// because a member needs a complete type. The typing is load-bearing and not
// decorative: UniformReg against Reg on an address operand is what chooses
// between the 9-cycle and the 11-cycle WAR release, and width_regs is what
// charges a multi-register operand group its real width to the register file
// ports.
enum class OperandKind : std::uint8_t {
  None = 0,
  Reg,           // regular register file, index is the register number
  UniformReg,    // uniform register file
  PredReg,       // predicate register
  Immediate,     // value holds the immediate
  ConstBank,     // index is the bank, value is the byte offset
  BarrierIndex,  // index is 0..5, naming a dependence counter
  Label,         // value is a pc_offset within the same function
};

struct Operand {
  OperandKind kind;
  std::uint8_t index;       // register number, bank number, or barrier index
  std::uint8_t width_regs;  // 1, 2 or 4 consecutive registers
  std::int64_t value;       // immediate, constant offset, or label
};

// One row per static instruction. spec-01 s.3.3.
//
// raw_word is deliberately absent. It exists in the v1 encoding, where the
// conformance check of spec-01 s.6.3 reads it, and it does not exist in the
// schema; its absence is what makes spec-00 section 4's statement that no layer
// above this one sees a raw word structural rather than a convention.
//
// depbar_barrier and depbar_threshold are resolved from the operand list at
// decode time so that the model reads two integers and never walks operands:
// the wait of DEPBAR.LE SBx, N is "at most N" and N is an immediate, so a
// consumer given only wait_mask would have to recover it from the raw word.
struct StaticInstruction {
  std::uint32_t function_id;
  std::uint32_t pc_offset;    // byte offset within the function
  std::uint32_t base_opcode;  // stable opcode ID; usually short, specialized when timing differs
  InstructionClass klass;

  // Control region, decoded per DR-0023.
  std::uint8_t stall_count;    // control bits 108-105, range 0..15
  std::uint8_t yield_encoded;  // control bit 109; 1 means do not yield
  std::uint8_t write_barrier;  // 0..5 name a counter, 7 none, 6 invalid
  std::uint8_t read_barrier;   // same
  std::uint8_t wait_mask;      // bits 121-116, six meaningful bits
  std::uint8_t reuse_mask;     // bits 124-122, three meaningful bits

  // Decoded dependence semantics, spec-01 s.3.4.
  std::uint8_t depbar_barrier;    // 0..5, 7 = this is not a DEPBAR
  std::uint8_t depbar_threshold;  // the N of DEPBAR.LE SBx, N

  // Memory shape.
  MemorySpace space;
  AccessKind access;
  std::uint8_t access_width_log2;  // 0 when not a memory operation
  std::uint8_t async_group_op;     // 0 none, 1 = LDGDEPBAR closes the group

  // Predication.
  std::uint8_t predicate_register;  // 0..7, 8 = none
  std::uint8_t predicate_negate;
  std::uint8_t predicate_uniform;

  // Operands, spec-01 s.3.4.
  std::uint8_t dst_count;  // 0..2
  std::uint8_t src_count;  // 0..6
  Operand dst[2];
  Operand src[6];

  // Control flow.
  std::uint32_t branch_target_pc;  // pc_offset of the target; 0xFFFFFFFF none
  std::uint16_t spinloop_region;   // index into the region table, 0xFFFF none
  std::uint8_t spinloop_role;      // 0 none, 1 body, 2 exit test, 3 back edge,
                                   // 4 poll load, 5 release site

  std::uint8_t subcore_rule;  // 1 = WARP_IDENTIFIER_MODULO_FOUR
};

// One row per statically identified spinloop region. spec-01 s.3.5.
//
// The declaration is static and is read before the stream starts, which is what
// DR-0016 requires: a reader knows which instructions may legally carry operand
// values before it sees one. Roles 4 and 5 of spinloop_role above name the
// consumer and the producer of the value a loop waits on, and they are what
// lets an exit condition depend on the simulated memory hierarchy rather than
// on the traced iteration count.
struct SpinloopRegion {
  std::uint32_t function_id;
  std::uint32_t entry_pc;        // first instruction of the loop body
  std::uint32_t exit_test_pc;    // the instruction whose predicate decides the exit
  std::uint32_t back_edge_pc;    // the branch that closes the loop
  std::uint8_t operand_count;    // source operands the exit test reads
};

// spec-01 s.3.2 states this row and the one after it in prose -- for a
// function: name, register count, shared bytes, and the range of instruction
// rows belonging to it -- and names the tables rather than their rows, so both
// type names here are this header's. The field names are the ones the v1 layout
// of spec-01 s.4.3 gives the same fields.
// name_offset and name_length are not among them: a position in a name blob is
// an encoding choice, and spec-01 s.7.5 compares two containers' function names
// as strings. The characters live in reader-owned storage that is immutable for
// the run, so the view is valid as long as the reader is.
struct FunctionRow {
  std::uint32_t function_id;  // equals the row index
  std::string_view name;
  std::uint32_t instruction_first;  // first row of this function in the instruction table
  std::uint32_t instruction_count;
  std::uint32_t register_count;
  std::uint32_t shared_bytes;
  std::uint32_t target_id;  // SASS encoding target of this function's module
};

// spec-01 s.3.2. Identifiers are dense and assigned by canonical order over
// content rather than by discovery order, which is what makes two producers of
// the same program agree.
struct AllocationRow {
  std::uint32_t allocation_id;  // equals the row index
  MemorySpace space;
  std::uint64_t logical_base;  // logical, never a device virtual address
  std::uint64_t length;
  AllocationMappingKind mapping_kind;
  AllocationPageClass page_class;
};

// The four tables of spec-01 s.3.2, materialised before the event stream is
// read and immutable for the run. Four pointers and four counts, owning
// nothing: the arrays are the reader's and live as long as it does.
//
// The field set is stated here rather than hidden behind accessors for two
// reasons that agree. The conformance procedure of spec-01 s.7.5 compares two
// readers' tables row for row from outside this layer, so a caller does need
// the rows. And the model reads the instruction row of every instruction it
// issues, which behind a virtual accessor would put a call through a vtable in
// the hottest loop in the simulator -- the cost s.3.6 already refuses for
// TraceEvent.
//
// A dense identifier is a row index. function_id, allocation_id and the
// static_id an Instruction event carries each index their own table directly,
// which is what makes the identifiers of s.3.2 usable without a map.
struct StaticTables {
  std::uint32_t target_id = 0;  // set by a builder or reader before publication
  const FunctionRow* functions;
  std::size_t function_count;
  const AllocationRow* allocations;
  std::size_t allocation_count;
  const StaticInstruction* instructions;
  std::size_t instruction_count;
  const SpinloopRegion* spinloop_regions;
  std::size_t spinloop_region_count;
};

// Dense, reader-assigned, stable for the reader's life. spec-01 s.3.6.
using WarpHandle = std::uint32_t;

// The stable identity behind a handle. Complete here because it is returned by
// value and because the conformance comparison between the two encodings is
// written against these three fields. spec-01 s.3.6.
struct WarpKey {
  std::uint32_t launch_seq;
  std::uint32_t cta[3];
  std::uint16_t warp_in_cta;
};

// spec-01 s.3.6.
enum class EventKind : std::uint8_t {
  LaunchBegin = 0,
  LaunchEnd,
  Instruction,
  SpinloopOperand,
  MemcpyHtoD,
  MemcpyDtoH,
};

// The two side-array element types. spec-01 s.3.6.
struct LaneAddress {
  std::uint8_t lane;
  std::uint16_t allocation_id;
  std::uint64_t offset;
};

struct LaneOperand {
  std::uint8_t lane;
  std::uint8_t slot;
  std::uint64_t value;
};

// Identity is carried per instruction event, not by a preceding selector: v1
// uses ContextSelect records and v2 uses the block index, and neither is
// visible here. Reading a member the kind discriminant does not select is a
// programming error rather than a diagnostic, which is why this is a tagged
// union and not a variant -- a variant's throwing accessors would put an
// exception path in the hottest loop in the simulator. spec-01 s.3.6.
//
// The alternatives are named types rather than the anonymous nested structs
// spec-01 s.3.6 writes them as: an anonymous type inside an anonymous union is
// a compiler extension, which -Wpedantic rejects. Every
// field name and every member name is the spec's, which is the part it makes
// normative.
struct TraceEvent {
  struct LaunchBegin {
    std::uint32_t function_id;
    std::uint32_t launch_seq;
    std::uint32_t grid[3];
    std::uint32_t block[3];
    std::uint32_t shared_bytes;  // dynamic shared bytes; FunctionRow carries static shared
    std::uint64_t stream;
  };

  struct LaunchEnd {
    std::uint32_t launch_seq;
  };

  struct Instruction {
    WarpHandle warp;
    std::uint32_t static_id;
    std::uint32_t warp_ordinal;  // per-warp dynamic sequence number
    std::uint32_t active_mask;
    std::uint32_t predicate_mask;
    std::uint32_t addr_first;  // index into the batch's address array
    std::uint16_t addr_count;
  };

  struct SpinloopOperand {
    WarpHandle warp;
    std::uint32_t static_id;
    std::uint32_t operand_first;  // index into the batch's operand array
    std::uint16_t operand_count;
  };

  struct Memcpy {
    std::uint32_t allocation_id;
    std::uint64_t offset;
    std::uint64_t length;
  };

  EventKind kind;
  union {
    LaunchBegin launch_begin;
    LaunchEnd launch_end;
    Instruction instruction;
    SpinloopOperand spinloop_operand;
    Memcpy memcpy;
  };
};

// Address and operand payloads are variable-length, so they travel in
// caller-owned side arrays the event indexes into. The reader fills all three
// and stops at whichever capacity is reached first, leaving its own position so
// the next call resumes. Nothing in a TraceEvent points into reader state,
// which a returned span would break. spec-01 s.3.7.
struct EventBatch {
  TraceEvent* events;
  std::size_t event_capacity;
  std::size_t event_count;
  LaneAddress* addrs;
  std::size_t addr_capacity;
  std::size_t addr_count;
  LaneOperand* operands;
  std::size_t operand_capacity;
  std::size_t operand_count;
};

struct GlobalEventRange {
  const TraceEvent* events;
  std::size_t count;
};

struct TraceReaderStats {
  std::uint64_t stored_bytes = 0;
  // Current retained canonical bytes and their peak. The peak also includes a
  // transient canonical frame required by a compressor-only compact decode.
  std::uint64_t canonical_bytes_materialized = 0;
  std::uint64_t peak_canonical_bytes_materialized = 0;
  // Retained compact vector element bytes. Allocator capacity is process RSS,
  // not part of this semantic representation counter.
  std::uint64_t compact_decoded_bytes = 0;
  std::uint64_t peak_compact_decoded_bytes = 0;
  std::uint64_t frames_decoded = 0;
  std::uint64_t frame_cache_hits = 0;
  std::uint64_t peak_decoded_frames = 0;
};

// A reader's position within one warp's event sequence, in indexed mode.
// spec-01 s.3.8.
//
// The size is fixed here and the meaning of every word is the reader's. It has
// to be: seek_warp below takes a WarpCursor* the caller allocates, the caller
// is the replay driver two layers above this one, and it cannot allocate an
// incomplete type. Nothing above the trace layer reads a word, so a reader is
// free to lay out its own decode position however it decodes. Eight 64-bit
// words is what a v2 reader needs to name the block that holds a warp's stream
// and a position in each of the four substreams of spec-01 s.7.2, and it makes
// the cursor 64 bytes, which is the figure that matters because the driver
// holds one per live warp.
struct WarpCursor {
  std::uint64_t reader_state[8];
};

// Whether replay is indexed or sequential is a capability of the reader rather
// than a property of the interface. spec-01 s.3.8.
class TraceReader {
 public:
  virtual ~TraceReader() {}

  virtual support::Status open(const std::string& path) = 0;

  virtual const StaticTables& statics() const = 0;
  virtual std::size_t warp_count() const = 0;
  virtual WarpKey warp_key(WarpHandle handle) const = 0;

  // Sequential mode. Every reader supports this.
  virtual support::Status next(EventBatch* batch) = 0;

  // Indexed mode. A reader that returns false from supports_warp_access() fails
  // both calls below with NVTRC-E-ACCESS-MODE-UNAVAILABLE.
  virtual bool supports_warp_access() const = 0;
  // A successful seek may retain decoded reader state until next_in_warp
  // reaches the end of that cursor. Callers in this project drain every cursor
  // before reusing or discarding it; abandoning one may retain its frame until
  // the reader is destroyed.
  virtual support::Status seek_warp(WarpHandle handle, WarpCursor* out) = 0;
  virtual support::Status next_in_warp(WarpCursor* cursor, EventBatch* batch) = 0;

  // Indexed containers keep launch and memcpy records in an unchanged
  // prologue. A full-GPU owner can read that envelope without decoding every
  // warp stream first.
  virtual bool supports_global_event_access() const { return false; }
  virtual GlobalEventRange global_events() const { return GlobalEventRange{nullptr, 0}; }

  virtual TraceReaderStats performance_stats() const { return TraceReaderStats(); }

  virtual support::Status status() const = 0;
};

// Two encodings behind one interface. Nothing above this layer can observe
// which one a file used, which is what makes the second encoding an evolution
// step rather than a rewrite.
std::unique_ptr<TraceReader> make_v1_reader(const support::ConfigTree& limits);
std::unique_ptr<TraceReader> make_v2_reader(const support::ConfigTree& limits);

}  // namespace trace
}  // namespace nvarchsim

#endif  // NVARCHSIM_TRACE_TRACE_SEAM_H
