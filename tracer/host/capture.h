#ifndef NVARCHSIM_TRACER_CAPTURE_H
#define NVARCHSIM_TRACER_CAPTURE_H

#include <cstdint>
#include <string>
#include <vector>

#include "trace/static_tables.h"
#include "trace/trace_seam.h"

// What the static pass produces and the encode stage consumes, spec-02
// sections 3 and 6.
//
// Everything here is in discovery order and everything here is named by an
// index into its own vector. That is DR-0011's discipline stated one layer
// earlier than static_tables.h states it: a producer observes rows in the order
// a program happens to load its modules and launch its kernels, and canonical
// order is a function of content, so the two orders are different and the
// producer must not confuse them. The device pushes these indices, because they
// are the only names that exist while the program runs; the encode stage
// resolves each one to the row it landed on after the tables are built.
//
// Nothing in this header depends on CUDA or on NVBit, which is what lets the
// whole encode path be exercised on a machine that has neither.

namespace nvarchsim {
namespace tracer {

struct CaptureFunction {
  std::string name;              // as the module names it, mangled
  std::uint32_t register_count;
  // The shared memory the module declares for this function. The dynamic
  // carveout is not here and cannot be: it is an argument of a launch, and one
  // function is launched many times with different values, so it belongs to
  // CaptureLaunch and the two are added there.
  std::uint32_t shared_bytes;
  std::uint32_t target_id = 0;  // zero inherits the capture's execution target
};

// Where a memory reference's address comes from, for the reaching-definition
// walk of spec-02 section 7. The base is a register of one of the two files or
// there is none, and a reference with no register base -- an absolute address
// or a pure constant-bank address -- is matched by no walk.
inline constexpr std::uint8_t kBaseVectorRegister = 0;
inline constexpr std::uint8_t kBaseUniformRegister = 1;
inline constexpr std::uint8_t kBaseNone = 2;

struct CaptureInstruction {
  std::uint32_t function;  // index into CaptureProgram::functions
  trace::StaticInstruction row;  // function_id and spinloop_region are the builder's to fill
  trace::RawWord raw;

  // What the capture stage spools for this row, decided once in the static
  // pass. spec-02 section 5's table: a memory instruction spools its per-lane
  // addresses and the mask of lanes that executed, a predicated instruction
  // spools that mask, and everything else spools nothing because its active
  // mask is the block's, its predicate mask is all lanes and it touches no
  // memory. Recording those would be recording what the static table implies.
  bool captures_addresses;
  bool captures_predicate;

  // The five fields below are defaulted rather than left to the caller. They
  // say what an instruction takes no part in, and every one of their defaults
  // is that: no register base, no stored value, no ordering, no operand
  // record. A producer that does not know about spinloops therefore builds a
  // row this stage reads correctly instead of one it reads out of uninitialised
  // memory.

  // The register the memory reference is based on. Not derivable from the row:
  // the operand list of spec-01 s.3.4 is flat and a memory reference is
  // expanded into it, so which source operand carried the address is a fact
  // only the decoder still has.
  std::uint8_t address_base_file = kBaseNone;
  std::uint8_t address_base_index = 0;
  // NVBit numbers memory references in SASS operand order. LDGSTS has a shared
  // destination at index 0 and a global source at index 1; all other supported
  // memory rows use index 0.
  std::uint8_t memory_reference_index = 0;

  // The source operand holding the value a store or an atomic writes, as a slot
  // in row.src, or 0xFF when the instruction writes no value. Recorded for the
  // same reason as the base: the flat operand list does not say which operand
  // was the memory reference, so it does not say which one followed it either.
  std::uint8_t data_src_slot = 0xFF;

  // The destination operand holding the value an atomic returned, as a slot in
  // row.dst, or 0xFF when the instruction returns none. Not row.dst[0]: an
  // sm_89 atomic leads with a predicate destination and the returned value is
  // the register after it, so the slot has to be recorded like the one above
  // rather than assumed.
  std::uint8_t data_dst_slot = 0xFF;

  // The access carries a memory ordering stronger than the default, which is
  // what a volatile access compiles to on sm_89: LDG.E.STRONG.SYS. spec-02
  // section 7's first clause asks for a volatile load and the decoded row has
  // no field for it, because spec-01 s.3.3 does not carry memory ordering.
  bool strong_ordering = false;

  // Spinloop operand records this instruction pushes per execution, spec-02
  // section 7's capture clause; zero for every instruction that pushes none.
  // The encode stage consumes exactly this many after the row's memory or
  // predicate record, whether or not the region survives the narrowing, so a
  // record that is discarded is still a record that was read.
  std::uint8_t operand_slots = 0;
};

// A natural loop the syntactic clause of spec-02 section 7 matched, marked in
// stage 1 and narrowed in stage 3. Every index is an index into
// CaptureProgram::instructions.
//
// The candidate is not yet a region. spec-01 s.3.5's SpinloopRegion is what the
// container carries and it exists only for a candidate whose release set came
// back non-empty, so the two types are separate: this one is the producer's
// working form and it holds the poll set the narrowing needs, which the
// container's row does not carry.
struct CaptureSpinloopCandidate {
  std::uint32_t function;
  std::uint32_t entry;      // first instruction of the loop body
  std::uint32_t exit_test;  // the comparison the back edge's predicate comes from
  std::uint32_t back_edge;  // the branch that closes the loop
  std::vector<std::uint32_t> poll_loads;  // body loads the exit test reads, role 4
  std::uint8_t operand_count;             // slots the exit test carries, spec-01 s.3.5
};

// A maximal run of instructions with one entry and one exit, spec-02 section 4.
// The instruction list is in program order and is what the encode stage walks
// when a block entry arrives.
struct CaptureBlock {
  std::uint32_t function;
  std::vector<std::uint32_t> instructions;  // indices into CaptureProgram::instructions
};

struct CaptureLaunch {
  std::uint32_t function;  // index into CaptureProgram::functions
  std::uint32_t grid[3];
  std::uint32_t block[3];
  std::uint32_t shared_bytes;
  std::uint64_t stream;

  // The linearisation the device uses for warp_slot and the encode stage
  // inverts. Held per launch because it is a function of the launch geometry
  // and the spool records carry only the result.
  std::uint32_t warps_per_cta;
};

// An allocation as the run observed it. device_base is the virtual address the
// driver returned and never reaches a container: spec-01 s.3.2 requires the
// stored base to be logical. What the container carries is assigned by
// assign_allocation_layout below.
//
// live_from and live_to bound the allocation in launches rather than in time.
// A program that frees a buffer and allocates another gets the same virtual
// address back from the driver often enough that it is the normal case, not an
// unusual one, and the two are different allocations with possibly different
// lengths. Without the bounds an address in a kernel of the second half of the
// run would be attributed to whichever of the two rows the lookup reached
// first. The bounds are launch indices because the only time an address is
// looked up is inside a launch, and a launch index is what the record carries.
struct CaptureAllocation {
  trace::MemorySpace space;
  std::uint64_t device_base;
  std::uint64_t length;
  std::uint32_t live_from;  // index of the next launch when it was allocated
  std::uint32_t live_to;    // the same at the free; kAlwaysLive if never freed
  trace::AllocationMappingKind mapping_kind = trace::AllocationMappingKind::Unknown;
  trace::AllocationPageClass page_class = trace::AllocationPageClass::Unknown;

  // Host-only identity for module globals, used to close their lifetime when a
  // successfully unloaded module is observed. It never reaches a container.
  std::uint64_t module_token = 0;
};

inline constexpr std::uint32_t kAlwaysLive = 0xFFFFFFFFu;

// A host-to-device or device-to-host copy, placed in the event stream before
// the launch that was next to start. spec-01 s.3.6 has the two kinds and gives
// them an allocation and a length; the position is this tool's, and it is
// recorded as a launch index rather than as a timestamp so that it does not
// depend on when a host thread got there.
struct CaptureMemcpy {
  bool to_device;
  std::uint64_t device_address;
  std::uint64_t length;
  std::uint32_t before_launch;  // index into CaptureProgram::launches
};

struct CaptureProgram {
  std::vector<CaptureFunction> functions;
  std::vector<CaptureInstruction> instructions;
  std::vector<CaptureBlock> blocks;
  std::vector<CaptureLaunch> launches;
  std::vector<CaptureAllocation> allocations;
  std::vector<CaptureMemcpy> memcpys;

  // The static clause of spec-02 section 7, evaluated once by the producer and
  // read by the encode stage. It is held here rather than recomputed at encode
  // time because it is what the instrumentation was written against: an encode
  // stage that re-derived the candidate set could derive a different one -- the
  // release-candidate clause quantifies over the whole module and the producer
  // sees a module at a time -- and would then expect operand records that no
  // injected call pushes.
  std::vector<CaptureSpinloopCandidate> spinloop_candidates;
  std::vector<std::uint32_t> release_candidates;  // instruction indices, ascending
};

// The allocation table in canonical order, with the logical bases assigned.
//
// spec-01 s.3.2 says only that the stored base is logical and never a device
// virtual address, and spec-05 computes a cache line as
// (allocation_base + offset) / line_size, so the bases have to be disjoint and
// the mapping from an observed address to a row has to be exact. Neither
// document states how to choose them, so this is the tool's rule and it is
// stated here rather than left in the code:
//
//   rows are ordered by (space, length, mapping kind, page class, observation
//   ordinal), and the bases are
//   assigned in that order, each rounded up to its explicitly known page class
//   (or 4096 bytes when unknown) after the previous row's extent.
//
// The first four key terms are row content, which is what DR-0011 requires. The
// observation ordinal is the sole non-content tie-break and is reached only by
// allocations with the same space, length, mapping kind and page class. Those
// rows are indistinguishable in the table, so their order leaves the table a
// function of the multiset while preserving the address lookup of a
// deterministically allocating program.
struct AllocationLayout {
  std::vector<trace::AllocationInput> rows;  // canonical order, logical bases assigned

  // Sorted by device_base, for the address lookup. Parallel to nothing: each
  // entry names the row it belongs to.
  struct Range {
    std::uint64_t device_base;
    std::uint64_t length;
    std::uint32_t live_from;
    std::uint32_t live_to;
    std::uint32_t allocation_id;
  };
  std::vector<Range> ranges;

  // The longest length in ranges, which bounds how far back the lookup walks
  // when several ranges begin at or below the address.
  std::uint64_t longest;
};

AllocationLayout assign_allocation_layout(const std::vector<CaptureAllocation>& observed);

// When the address was touched, relative to the launch index the caller passes.
// The two lookups this tool makes stand in different relations to the same
// bound and one predicate cannot serve both.
//
// A lane address is touched while launch k runs, so an allocation freed at k
// was freed after that launch finished and live_to == k excludes it.
//
// A memcpy is not inside a launch. spec-01 s.3.6 puts it in the event stream
// between launches and this tool records its position as the index of the
// launch that came next, so a copy at position k happened after launch k-1
// finished and before launch k started. An allocation freed in that same gap
// carries live_to == k as well, and the copy is inside its life rather than
// outside it: a correct program frees after its last access, so the copy came
// first. Treating the two alike dropped the device-to-host copy that every
// program in this tool's corpus makes after its last launch, because that copy
// and the cudaFree that follows it both carry the launch count.
//
// The bound stays inclusive at the top for this case even when a second
// allocation reuses the address in the same gap, because the two rows are
// examined newest first and the newest is the one a copy after the reuse is in.
enum class AddressTime {
  DuringLaunch,     // a lane address spooled by launch launch_index
  BetweenLaunches,  // a memcpy positioned before launch launch_index
};

// The row an address falls in at that point of the run, or false when it falls
// in none. A false is not an error here: a program can touch memory this tool
// never saw allocated, and the encode stage counts those rather than refusing
// the container.
bool locate_address(const AllocationLayout& layout, std::uint32_t launch_index, AddressTime when,
                    std::uint64_t device_address, std::uint32_t* allocation_id,
                    std::uint64_t* offset);

}  // namespace tracer
}  // namespace nvarchsim

#endif  // NVARCHSIM_TRACER_CAPTURE_H
