#ifndef NVARCHSIM_TRACER_STATIC_PASS_H
#define NVARCHSIM_TRACER_STATIC_PASS_H

#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "nvbit.h"
#include "support/status.h"
#include "tracer/host/capture.h"

// Stage 1 of spec-02 section 3, run once per function at module load.
//
// Everything the container says about a module is decided here: the raw word,
// the control fields, the stable opcode identifier, the memory shape, the
// operands, the basic-block partition, and which instructions the capture
// stage has to observe at all. spec-02 section 5 is the reason the last of
// those belongs in this file rather than in the injected code: an unpredicated,
// non-memory instruction inside a basic block costs nothing at run time because
// its active mask is the block's, its predicate mask is all lanes and it
// touches no memory. Deciding that once per module is the difference between a
// tool that instruments three instructions in ten and one that instruments ten.
//
// The pass refuses rather than guesses. An opcode the table does not carry, a
// control word that does not round trip, a module whose target has no decoder
// compiled in, and a function whose control flow graph cannot be partitioned
// are all failures here, at
// instrumentation time, before any record exists. spec-02 section 10 requires
// the target failures to happen exactly here and not at flush.
//
// What it does not refuse it counts. NVBit's operand list carries forms this
// project's Operand has no kind for -- barrier registers, descriptors, TMA
// handles -- and an operand of one of those forms is dropped from the row and
// added to declined(). A mechanism that declines invisibly cannot be told from
// one that ran, so the count is reported at the end of every run.
//
// Decoding and instrumenting are two phases of one call and not one phase,
// because spec-02 section 7's release-candidate clause quantifies over the whole
// program: whether a store is a release candidate depends on constant-bank
// offsets other functions poll, so no instruction can be instrumented until
// every function reachable from the launch has been decoded. observe() decodes
// the whole batch nvbit_get_related_functions returns, runs the static spinloop
// clause over the program, and only then walks the new blocks inserting calls.

namespace nvarchsim {
namespace tracer {

enum class BlockPartition {
  // nvbit_get_CFG's partition, which is the one spec-02 section 4 describes.
  ControlFlowGraph,
  // One instruction per block. Every partition property holds trivially, so
  // this is what a function with a degenerate control flow graph can still be
  // traced under, and it is the partition the container produced under it can
  // be compared against.
  PerInstruction,
};

struct StaticPassOptions {
  BlockPartition partition = BlockPartition::ControlFlowGraph;

  // The verification mode of spec-02 section 5. Every instruction is
  // instrumented with its active mask and nothing else is instrumented, so the
  // run produces a spool block_check.h reads and no container.
  bool every_instruction = false;

  // The ChannelDev the injected calls push through, as a device pointer the
  // injected call carries as a constant.
  std::uint64_t channel_dev = 0;

  // Where nvbit_dump_cubin writes the image whose ELF header carries
  // EF_CUDA_SM. spec-02 section 10 takes the target from the module and not
  // from the device, and NVBit exposes the module only as a file.
  std::string cubin_scratch_path;
};

class StaticPass {
 public:
  explicit StaticPass(const StaticPassOptions& options);

  // Instruments func and every function it can call, once each. A second call
  // naming a function already instrumented does nothing, which is what makes
  // this safe to call on every launch.
  support::Status observe(CUcontext ctx, CUfunction func);

  // The index of an already observed function, for the launch record.
  bool function_index(CUfunction func, std::uint32_t* out) const;

  // nvbit.h states that nvbit_at_ctx_init must not allocate CUDA memory and
  // that nvbit_tool_init runs before the first kernel launch. The allocations
  // and transfers a container has to record happen between those two points,
  // so the pass is constructed at context init, when its channel does not yet
  // exist, and is given the address once the channel is allocated. Nothing is
  // instrumented before the first launch, so the address is always set before
  // it is read.
  void set_channel_dev(std::uint64_t address) { options_.channel_dev = address; }

  const CaptureProgram& program() const { return program_; }
  CaptureProgram& program() { return program_; }

  // Compute capability of the execution device; zero before the first launch.
  // Individual CaptureFunction rows retain their module's EF_CUDA_SM target.
  std::uint32_t sm_version() const { return sm_version_; }

  // Operands dropped because this project's Operand has no kind for them, and
  // the instructions they belonged to.
  std::uint64_t declined_operands() const { return declined_operands_; }
  std::uint64_t declined_instructions() const { return declined_instructions_; }

  // Instructions the module holds that no basic block reaches: the branch to
  // itself and the NOP padding ptxas puts after a function's last EXIT. They
  // are in the static tables and are never instrumented.
  std::uint64_t unreachable_instructions() const { return unreachable_instructions_; }

  // Loops whose shape the syntactic clause of spec-02 section 7 did not match,
  // which is the first of that section's three fallback causes and the only one
  // the static pass can decide. The other two need addresses.
  std::uint64_t unmatched_loops() const { return unmatched_loops_; }

 private:
  support::Status observe_one(CUcontext ctx, CUfunction func);
  support::Status read_target(CUcontext ctx, CUfunction func, std::uint32_t* sm_version);

  // Inserts the injected calls for every block from first_block onward, which
  // are the blocks the decode phase of this call added.
  support::Status instrument(std::uint32_t first_block);

  // One nvtrc_operand call reading one register operand, spec-02 section 7's
  // capture clause. A one-register operand is passed with a zero high half.
  void insert_operand_call(Instr* instr, ipoint_t point, std::uint32_t index, std::uint32_t slot,
                           const trace::Operand& operand);

  StaticPassOptions options_;
  CaptureProgram program_;
  std::unordered_map<CUfunction, std::uint32_t> function_of_;
  std::unordered_set<CUfunction> observed_;
  // NVBit's instruction for each row of program_.instructions, parallel to it.
  // The decode phase does not instrument, so the pointer has to outlive the
  // function that produced it; NVBit owns the Instr and keeps it for the life of
  // the process, so holding the pointer is holding a name and not a copy.
  std::vector<Instr*> instr_of_;
  std::uint32_t sm_version_;
  std::uint64_t declined_operands_;
  std::uint64_t declined_instructions_;
  std::uint64_t unreachable_instructions_;
  std::uint64_t unmatched_loops_;
};

}  // namespace tracer
}  // namespace nvarchsim

#endif  // NVARCHSIM_TRACER_STATIC_PASS_H
