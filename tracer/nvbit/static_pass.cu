#include "tracer/nvbit/static_pass.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "support/diagnostic.h"
#include "tracer/host/control_decode.h"
#include "tracer/host/cubin_target.h"
#include "tracer/host/opcode_table.h"
#include "tracer/host/spinloop.h"

namespace nvarchsim {
namespace tracer {

namespace {

namespace ids = support::diagnostic_id;

support::Status integrity(const std::string& detail) {
  return support::Status::error(ids::kIntegrity, detail);
}

// The sixteen bytes of the instruction word in file order. getSassBinary hands
// them over one at a time; the count is kept so that a word of another length
// is a failure rather than a partly filled buffer.
struct RawCollector {
  std::uint8_t byte[16];
  unsigned count;
};

void collect_raw_byte(std::uint8_t one, void* user) {
  RawCollector* collector = static_cast<RawCollector*>(user);
  if (collector->count < sizeof(collector->byte)) {
    collector->byte[collector->count] = one;
  }
  ++collector->count;
}

// spec-01 s.3.3's spaces from NVBit's. The two sets are not the same shape:
// NVBit distinguishes the source and destination spaces of an asynchronous
// global-to-shared copy in one value, and this project's space names where the
// address is, with the copy recorded as an access kind. So GLOBAL_TO_SHARED
// maps to Global and the copy shows up in access.
bool map_memory_space(InstrType::MemorySpace from, trace::MemorySpace* to) {
  switch (from) {
    case InstrType::MemorySpace::NONE: *to = trace::MemorySpace::None; return true;
    case InstrType::MemorySpace::LOCAL: *to = trace::MemorySpace::Local; return true;
    case InstrType::MemorySpace::GENERIC: *to = trace::MemorySpace::Generic; return true;
    case InstrType::MemorySpace::GLOBAL: *to = trace::MemorySpace::Global; return true;
    case InstrType::MemorySpace::SHARED: *to = trace::MemorySpace::Shared; return true;
    case InstrType::MemorySpace::CONSTANT: *to = trace::MemorySpace::Constant; return true;
    case InstrType::MemorySpace::GLOBAL_TO_SHARED: *to = trace::MemorySpace::Global; return true;
    case InstrType::MemorySpace::SURFACE: *to = trace::MemorySpace::Surface; return true;
    case InstrType::MemorySpace::TEXTURE: *to = trace::MemorySpace::Texture; return true;
    default:
      // DISTRIBUTED_SHARED, TENSOR_MEM and TENSOR_CORE_MEM are Hopper and
      // Blackwell forms. Reaching one on an sm_89 module means the space set
      // this maps from has changed, which is worth a failure rather than a
      // default.
      return false;
  }
}

bool starts_with(const std::string& text, const char* prefix) {
  const std::size_t length = std::strlen(prefix);
  return text.size() >= length && text.compare(0, length, prefix) == 0;
}

// The instructions after which a warp's active mask can be larger than it was
// before them. On sm_70 and later a divergent warp reconverges at an explicit
// instruction rather than at a reconvergence point the hardware infers, and
// these two are where lanes rejoin: BSYNC waits on the convergence barrier BSSY
// set up, WARPSYNC waits on a mask given as an operand. BSSY only creates the
// barrier and leaves the mask alone; every other instruction that changes the
// mask -- a predicated EXIT, a divergent BRA, RET -- transfers control and so
// already ends a basic block.
//
// nvbit_get_CFG ends a block at a control transfer, which is the standard
// definition and is not the property spec-02 section 5 needs. Section 5 needs
// the active mask to be constant across a block, and a block whose head is a
// BSYNC does not have that. Measured on the divergent fixture of this tool's
// corpus, traced with NVTRC_MODE=block-check: nvbit_get_CFG returned one block
// holding BSYNC at 0x0dd0 and the seven instructions after it; warp 0 executed
// the BSYNC three times under 0x01010101, 0x54545454 and 0xaaaaaaaa and the
// seven once under 0xffffffff, which is the union of the three. NVBit runs an
// injected call before the instruction it is attached to, so the block entry
// ran once per arriving lane subset while the rest of the block ran once for
// the converged warp, and the record stream stopped matching the static
// partition. The same shape appeared at the BSYNCs at 0x08f0 and 0x0c20.
//
// So a block ends here as well. The two names are what sm_89 has; a target
// whose convergence instruction is a third name would break the invariant the
// same way, and the verification mode of spec-02 section 5 is what reports it,
// as it did here.
bool converges_warp(const char* short_opcode) {
  return std::strcmp(short_opcode, "BSYNC") == 0 || std::strcmp(short_opcode, "WARPSYNC") == 0;
}

support::Status partition_function(
    CUcontext ctx, CUfunction func, const std::vector<Instr*>& instructions,
    BlockPartition partition, const std::string& name,
    std::vector<std::vector<Instr*>>* blocks) {
  blocks->clear();
  if (partition == BlockPartition::PerInstruction) {
    for (Instr* instruction : instructions) {
      blocks->push_back(std::vector<Instr*>(1, instruction));
    }
    return support::Status::ok();
  }

  const CFG_t& cfg = nvbit_get_CFG(ctx, func);
  if (cfg.is_degenerate) {
    return support::Status::error(
        support::diagnostic_id::kBlockInvariant,
        name + " uses a branch whose target is only known at run time, so NVBit cannot state a "
               "basic-block partition for it and this tool will not invent one; trace it with "
               "NVTRC_BLOCK_PARTITION=instruction, which is a partition every property holds "
               "for");
  }
  for (std::size_t b = 0; b < cfg.bbs.size(); ++b) {
    const std::vector<Instr*>& bb = cfg.bbs[b]->instrs;
    std::vector<Instr*> run;
    for (std::size_t n = 0; n < bb.size(); ++n) {
      run.push_back(bb[n]);
      if (n + 1 < bb.size() && converges_warp(bb[n]->getOpcodeShort())) {
        blocks->push_back(run);
        run.clear();
      }
    }
    if (!run.empty()) blocks->push_back(run);
  }
  return support::Status::ok();
}

// The barrier index of an operand written "SB3". NVBit gives these as generic
// operands carrying the string, so the string is what there is to read.
bool parse_barrier_operand(const char* text, int* index) {
  if (text == nullptr || text[0] != 'S' || text[1] != 'B' || text[2] == '\0') {
    return false;
  }
  int value = 0;
  for (const char* at = text + 2; *at != '\0'; ++at) {
    if (*at < '0' || *at > '9') {
      return false;
    }
    value = value * 10 + (*at - '0');
    if (value > 63) {
      return false;
    }
  }
  *index = value;
  return true;
}

bool is_register_like(trace::OperandKind kind) {
  return kind == trace::OperandKind::Reg || kind == trace::OperandKind::UniformReg ||
         kind == trace::OperandKind::PredReg;
}

// spec-01 s.4.3 states the closed set 1, 2, 4 for width_regs and states no rule
// for arriving at it. NVBit's operand record carries the operand's size in
// bytes, so the rule used here is that size in 32-bit words, read from the
// decoded instruction rather than assumed from the operand's kind. An operand
// that reports fewer than four bytes -- a predicate, a barrier name -- occupies
// one slot of its file and is one word. Three words is not in the set and is
// refused rather than rounded, because rounding would put a width in the
// container that the instruction does not have.
bool operand_width(int nbytes, std::uint8_t* out) {
  const int words = (nbytes + 3) / 4;
  if (words <= 1) {
    *out = 1;
    return true;
  }
  if (words == 2 || words == 4) {
    *out = static_cast<std::uint8_t>(words);
    return true;
  }
  return false;
}

// NVBit 1.8 reports one 32-bit register for each textual MMA operand even when
// the SASS operand names a group. Recover the group widths from the full opcode
// that ptxas emitted; leaving them at one makes every real MMA miss the model's
// measured 4/2/4, 2/1/4, and 4/2/2 shapes.
bool matrix_operand_widths(const std::string& opcode, std::uint8_t width[4]) {
  const std::size_t end = opcode.find_first_of(" \t");
  const std::string text = opcode.substr(0, end);
  std::vector<std::string> parts;
  std::size_t begin = 0;
  while (begin <= text.size()) {
    const std::size_t dot = text.find('.', begin);
    parts.push_back(text.substr(begin, dot == std::string::npos ? std::string::npos : dot - begin));
    if (dot == std::string::npos) {
      break;
    }
    begin = dot + 1;
  }
  if (parts.size() < 2) {
    return false;
  }

  bool fp16_accumulate = false;
  bool tf32_inputs = false;
  for (std::size_t i = 2; i < parts.size(); ++i) {
    fp16_accumulate = fp16_accumulate || parts[i] == "F16";
    tf32_inputs = tf32_inputs || parts[i] == "TF32";
  }
  std::uint8_t accumulator = fp16_accumulate ? 2 : 4;

  std::uint8_t a = 0;
  std::uint8_t b = 0;
  if (parts[0] == "HMMA" && parts[1] == "16816") {
    a = 4;
    b = 2;
  } else if (parts[0] == "HMMA" && parts[1] == "1688") {
    a = tf32_inputs ? 4 : 2;
    b = tf32_inputs ? 2 : 1;
  } else if (parts[0] == "IMMA" && parts[1] == "8816") {
    a = 1;
    b = 1;
    accumulator = 2;
  } else if ((parts[0] == "IMMA" || parts[0] == "QMMA") && parts[1] == "16832") {
    a = 4;
    b = 2;
  } else {
    return false;
  }

  width[0] = accumulator;
  width[1] = a;
  width[2] = b;
  width[3] = accumulator;
  return true;
}

// The registers holding a memory reference's address, which is not the size of
// the access and so is not op->nbytes. sm_89 addresses shared and local memory
// with one register and everything else with a pair.
std::uint8_t address_width(trace::MemorySpace space) {
  return space == trace::MemorySpace::Shared || space == trace::MemorySpace::Local ? 1 : 2;
}

trace::Operand make_operand(trace::OperandKind kind, std::uint8_t index, std::uint8_t width,
                            std::int64_t value) {
  trace::Operand operand;
  operand.kind = kind;
  operand.index = index;
  operand.width_regs = width;
  operand.value = value;
  return operand;
}

}  // namespace

StaticPass::StaticPass(const StaticPassOptions& options)
    : options_(options),
      sm_version_(0),
      declined_operands_(0),
      declined_instructions_(0),
      unreachable_instructions_(0),
      unmatched_loops_(0) {}

bool StaticPass::function_index(CUfunction func, std::uint32_t* out) const {
  const auto at = function_of_.find(func);
  if (at == function_of_.end()) {
    return false;
  }
  *out = at->second;
  return true;
}

support::Status StaticPass::observe(CUcontext ctx, CUfunction func) {
  // The injected calls carry this address as a constant and store through it
  // on the device. A zero here means instrumentation was reached before
  // nvbit_tool_init allocated the channel, which the device would report as a
  // fault inside the traced kernel rather than as a fault in this tool.
  if (options_.channel_dev == 0) {
    return integrity("instrumentation was reached before the channel was allocated");
  }

  // The whole batch is decoded before any of it is instrumented, because the
  // release-candidate clause of spec-02 section 7 quantifies over the module:
  // a store in one function is a candidate because of a poll load in another,
  // and which calls to insert is not decidable one function at a time.
  const std::uint32_t first_block = static_cast<std::uint32_t>(program_.blocks.size());
  const std::uint32_t first_instruction = static_cast<std::uint32_t>(program_.instructions.size());

  std::vector<CUfunction> related = nvbit_get_related_functions(ctx, func);
  related.push_back(func);
  for (std::size_t i = 0; i < related.size(); ++i) {
    if (observed_.find(related[i]) != observed_.end()) {
      continue;
    }
    const support::Status status = observe_one(ctx, related[i]);
    if (!status.is_ok()) {
      return status;
    }
    observed_.insert(related[i]);
  }
  if (program_.instructions.size() == first_instruction) {
    return support::Status::ok();
  }

  if (!options_.every_instruction) {
    // The slots of everything already instrumented, kept across the analysis.
    // A later module can add a poll load whose constant-bank offset makes an
    // earlier module's store a release candidate, and that store's calls were
    // inserted when the earlier module loaded; capturing it now is not possible
    // and expecting its records at encode time would desynchronise the spool.
    // So the earlier decision stands and the late candidate is dropped, which
    // is the same conservatism the rule already has everywhere else.
    std::vector<std::uint8_t> frozen(first_instruction, 0);
    for (std::size_t i = 0; i < frozen.size(); ++i) {
      frozen[i] = program_.instructions[i].operand_slots;
    }

    SpinloopStaticReport report;
    analyze_spinloops(&program_, &report);
    unmatched_loops_ = report.unmatched;

    for (std::size_t i = 0; i < frozen.size(); ++i) {
      if (program_.instructions[i].operand_slots == frozen[i]) {
        continue;
      }
      program_.instructions[i].operand_slots = frozen[i];
      const auto at = std::find(program_.release_candidates.begin(),
                                program_.release_candidates.end(), i);
      if (at != program_.release_candidates.end()) {
        program_.release_candidates.erase(at);
      }
      for (std::size_t c = program_.spinloop_candidates.size(); c-- > 0;) {
        if (program_.spinloop_candidates[c].exit_test == i) {
          program_.spinloop_candidates.erase(program_.spinloop_candidates.begin() +
                                             static_cast<std::ptrdiff_t>(c));
        }
      }
    }
  }

  return instrument(first_block);
}

// spec-02 section 10: the target is a property of the module's image. NVBit
// exposes the image only by writing it out, so it is written out and read back
// once per function; the path is reused, because what is wanted is the four
// bytes of e_flags and not a collection of cubins.
support::Status StaticPass::read_target(CUcontext ctx, CUfunction func,
                                        std::uint32_t* sm_version) {
  // nvbit_dump_cubin's bool is not read, and not because a failure is
  // tolerable. In NVBit 1.8 the function never returns true: its object code
  // holds one ret, five xor %eax,%eax and no instruction that puts 1 in eax,
  // so the value is false on the path that wrote a correct cubin as well as on
  // the path that wrote nothing. What did happen is on disk, so the scratch
  // file is removed first and then read back, and an absent or malformed file
  // is the failure -- reported by read_cubin_target_file as kFileUnreadable.
  // Removing it first is what keeps a previous function's image from being
  // read as this one's target.
  std::remove(options_.cubin_scratch_path.c_str());
  nvbit_dump_cubin(ctx, func, options_.cubin_scratch_path.c_str());
  return read_cubin_target_file(options_.cubin_scratch_path, sm_version);
}

support::Status StaticPass::observe_one(CUcontext ctx, CUfunction func) {
  const char* raw_name = nvbit_get_func_name(ctx, func, true);
  const std::string name = raw_name == nullptr ? std::string() : std::string(raw_name);

  std::uint32_t sm = 0;
  const support::Status target = read_target(ctx, func, &sm);
  if (!target.is_ok()) {
    return target;
  }
  if (sm_version_ == 0) {
    CUdevice device = 0;
    int major = 0;
    int minor = 0;
    CUresult result = cuCtxGetDevice(&device);
    if (result == CUDA_SUCCESS) {
      result = cuDeviceGetAttribute(
          &major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device);
    }
    if (result == CUDA_SUCCESS) {
      result = cuDeviceGetAttribute(
          &minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device);
    }
    if (result != CUDA_SUCCESS) {
      return support::Status::error(
          ids::kDeviceApiFailed,
          "CUDA driver could not report the execution device compute capability: " +
              std::to_string(static_cast<unsigned>(result)));
    }
    sm_version_ = static_cast<std::uint32_t>(major * 10 + minor);
    const support::Status execution_target =
        container_target_id(sm_version_, nullptr);
    if (!execution_target.is_ok()) return execution_target;
  }
  std::uint32_t function_target_id = 0;
  const support::Status function_target =
      container_target_id(sm, &function_target_id);
  if (!function_target.is_ok()) return function_target;

  const std::uint32_t function_index = static_cast<std::uint32_t>(program_.functions.size());
  {
    CaptureFunction row;
    row.name = name;
    int registers = 0;
    int shared = 0;
    cuFuncGetAttribute(&registers, CU_FUNC_ATTRIBUTE_NUM_REGS, func);
    cuFuncGetAttribute(&shared, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, func);
    row.register_count = static_cast<std::uint32_t>(registers < 0 ? 0 : registers);
    row.shared_bytes = static_cast<std::uint32_t>(shared < 0 ? 0 : shared);
    row.target_id = function_target_id;
    program_.functions.push_back(row);
  }
  function_of_[func] = function_index;

  const std::vector<Instr*>& instrs = nvbit_get_instrs(ctx, func);
  std::vector<std::vector<Instr*>> block_instrs;
  const support::Status partitioned = partition_function(
      ctx, func, instrs, options_.partition, name, &block_instrs);
  if (!partitioned.is_ok()) return partitioned;

  // NVBit returns section-alignment tails and other instructions no CFG block
  // can reach. They are never instrumented or executed, so establish coverage
  // before decoding and omit them from the static table as well. The separate
  // dynamic instruction-count comparison detects any CFG omission that does
  // execute.
  std::unordered_map<const Instr*, std::size_t> ordinal_of;
  ordinal_of.reserve(instrs.size());
  for (std::size_t n = 0; n < instrs.size(); ++n) {
    ordinal_of[instrs[n]] = n;
  }
  std::vector<std::uint8_t> covered(instrs.size(), 0);
  for (const std::vector<Instr*>& block : block_instrs) {
    for (Instr* instruction : block) {
      const auto at = ordinal_of.find(instruction);
      if (at == ordinal_of.end()) {
        return integrity(name + " has a basic block holding an instruction that is not in the "
                                "function's own instruction list");
      }
      ++covered[at->second];
    }
  }
  for (std::size_t n = 0; n < covered.size(); ++n) {
    if (covered[n] > 1) {
      return integrity(name + " at program counter " +
                       std::to_string(instrs[n]->getOffset()) + " is in " +
                       std::to_string(covered[n]) +
                       " basic blocks, and a partition puts it in at most one");
    }
    if (covered[n] == 0) ++unreachable_instructions_;
  }

  // Every program counter in the function, so that a branch operand can be
  // told from an immediate that happens to look like one.
  std::vector<std::uint32_t> offsets;
  offsets.reserve(instrs.size());
  for (std::size_t i = 0; i < instrs.size(); ++i) {
    offsets.push_back(instrs[i]->getOffset());
  }
  std::sort(offsets.begin(), offsets.end());

  std::unordered_map<const Instr*, std::uint32_t> index_of;
  index_of.reserve(instrs.size() * 2);

  for (std::size_t n = 0; n < instrs.size(); ++n) {
    if (covered[n] == 0) continue;
    Instr* instr = instrs[n];
    const std::string where = name + " at program counter " + std::to_string(instr->getOffset());

    RawCollector collector;
    collector.count = 0;
    std::memset(collector.byte, 0, sizeof(collector.byte));
    instr->getSassBinary(collect_raw_byte, &collector);
    if (collector.count != sizeof(collector.byte)) {
      return integrity(where + " has a " + std::to_string(collector.count) +
                       "-byte encoding and spec-01 s.4.3 stores sixteen");
    }

    ControlFields control;
    const support::Status verified = verify_control(sm, collector.byte, &control);
    if (!verified.is_ok()) {
      return verified;
    }

    const std::string opcode = instr->getOpcodeShort();
    const std::string full = instr->getOpcode();
    const OpcodeEntry* entry = nullptr;
    const support::Status mapped =
        lookup_opcode(sm, opcode.c_str(), full.c_str(), &entry);
    if (!mapped.is_ok()) {
      return mapped;
    }
    if (opcode == "BAR" && entry->base_opcode != trace::kBaseOpcodeDeferredBarrier &&
        full.find(".SYNC") == std::string::npos) {
      return support::Status::error(
          ids::kOpcodeUnmapped,
          where + " uses " + full +
              "; full-GPU replay implements CTA BAR.SYNC and no value-producing BAR form");
    }

    CaptureInstruction captured;
    captured.function = function_index;
    std::memcpy(captured.raw.byte, collector.byte, sizeof(collector.byte));

    trace::StaticInstruction& row = captured.row;
    std::memset(&row, 0, sizeof(row));
    row.function_id = 0;  // build() writes it
    row.pc_offset = instr->getOffset();
    row.base_opcode = entry->base_opcode;
    row.klass = entry->klass;
    row.stall_count = control.stall_count;
    row.yield_encoded = control.yield_encoded;
    row.write_barrier = control.write_barrier;
    row.read_barrier = control.read_barrier;
    row.wait_mask = control.wait_mask;
    row.reuse_mask = control.reuse_mask;
    row.spinloop_region = trace::kNoSpinloopRegion;  // Stage 4, DR-0016
    row.spinloop_role = 0;
    row.branch_target_pc = trace::kNoBranchTarget;
    // DR-0022: sm_89 issues a warp on the subcore its identifier modulo four
    // names, and the field exists so a container states the rule it was
    // produced under rather than leaving the reader to assume one.
    row.subcore_rule = 1;

    if (!map_memory_space(instr->getMemorySpace(), &row.space)) {
      return support::Status::error(ids::kUnknownRecord,
                                    where + " is in NVBit memory space " +
                                        std::to_string(static_cast<int>(instr->getMemorySpace())) +
                                        ", which spec-01 s.3.3 has no name for");
    }

    if (row.space == trace::MemorySpace::None) {
      row.access = trace::AccessKind::None;
      row.access_width_log2 = 0;
    } else {
      if (instr->getMemorySpace() == InstrType::MemorySpace::GLOBAL_TO_SHARED) {
        row.access = trace::AccessKind::AsyncCopy;
      } else if (starts_with(opcode, "ATOM")) {
        row.access = trace::AccessKind::Atomic;
      } else if (starts_with(opcode, "RED")) {
        row.access = trace::AccessKind::Reduction;
      } else if (instr->isStore()) {
        row.access = trace::AccessKind::Store;
      } else if (instr->isLoad()) {
        row.access = trace::AccessKind::Load;
      } else {
        row.access = trace::AccessKind::None;
      }
      const int size = instr->getSize();
      if (size <= 0) {
        row.access_width_log2 = 0;
      } else if ((size & (size - 1)) != 0) {
        return support::Status::error(
            ids::kLimitExceeded,
            where + " accesses " + std::to_string(size) +
                " bytes per lane and spec-01 s.3.4 stores the width as a power of two");
      } else {
        std::uint8_t log2 = 0;
        while ((1 << log2) < size) {
          ++log2;
        }
        row.access_width_log2 = log2;
      }
    }

    row.async_group_op = opcode == "LDGDEPBAR" ? 1 : 0;

    if (instr->hasPred()) {
      row.predicate_register = static_cast<std::uint8_t>(instr->getPredNum());
      row.predicate_negate = instr->isPredNeg() ? 1 : 0;
      row.predicate_uniform = instr->isPredUniform() ? 1 : 0;
    } else {
      row.predicate_register = 8;  // none
      row.predicate_negate = 0;
      row.predicate_uniform = 0;
    }

    // The operands, in NVBit's order, with a memory reference expanded into
    // the registers that form it. The split into destinations and sources is
    // below; spec-01 s.3.4 states neither the split nor this expansion, so both
    // are this tool's and both are stated where they are made.
    std::vector<trace::Operand> flat;
    // Where the memory reference landed in the flat list and what its base was,
    // for spec-02 section 7. Recorded here because this is the last point at
    // which the reference is still distinguishable: after the expansion its
    // registers are ordinary operands.
    captured.address_base_file = kBaseNone;
    captured.address_base_index = 0;
    captured.memory_reference_index = 0;
    std::size_t mref_last = 0;
    std::uint8_t mref_count = 0;
    bool saw_mref = false;
    bool declined_here = false;
    int depbar_barrier = -1;
    std::int64_t depbar_threshold = 0;
    const int operand_count = instr->getNumOperands();
    std::uint8_t matrix_width[4] = {0, 0, 0, 0};
    const bool grouped_matrix = matrix_operand_widths(full, matrix_width);
    for (int k = 0; k < operand_count; ++k) {
      const InstrType::operand_t* op = instr->getOperand(k);
      std::uint8_t width = 1;
      if (!operand_width(op->nbytes, &width)) {
        return support::Status::error(
            ids::kLimitExceeded,
            where + " has an operand of " + std::to_string(op->nbytes) +
                " bytes, and spec-01 s.4.3 states operand widths of one, two and four registers");
      }
      switch (op->type) {
        case InstrType::OperandType::REG:
          if (grouped_matrix && k < 4) {
            width = matrix_width[k];
          }
          flat.push_back(make_operand(trace::OperandKind::Reg,
                                      static_cast<std::uint8_t>(op->u.reg.num), width, 0));
          break;
        case InstrType::OperandType::UREG:
          flat.push_back(make_operand(trace::OperandKind::UniformReg,
                                      static_cast<std::uint8_t>(op->u.reg.num), width, 0));
          break;
        case InstrType::OperandType::PRED:
        case InstrType::OperandType::UPRED:
          // spec-01 s.3.4 has one predicate kind and sm_89 has two files. The
          // uniform one is recorded as a predicate register, which loses the
          // distinction; nothing in Stage 2 or Stage 3 reads it.
          flat.push_back(make_operand(trace::OperandKind::PredReg,
                                      static_cast<std::uint8_t>(op->u.pred.num), width, 0));
          break;
        case InstrType::OperandType::IMM_UINT64:
          flat.push_back(make_operand(trace::OperandKind::Immediate, 0, width,
                                      static_cast<std::int64_t>(op->u.imm_uint64.value)));
          if (depbar_barrier >= 0 && depbar_threshold == 0) {
            depbar_threshold = static_cast<std::int64_t>(op->u.imm_uint64.value);
          }
          break;
        case InstrType::OperandType::IMM_DOUBLE: {
          std::int64_t bits = 0;
          std::memcpy(&bits, &op->u.imm_double.value, sizeof(bits));
          flat.push_back(make_operand(trace::OperandKind::Immediate, 0, width, bits));
          break;
        }
        case InstrType::OperandType::CBANK:
          flat.push_back(make_operand(trace::OperandKind::ConstBank,
                                      static_cast<std::uint8_t>(op->u.cbank.id), width,
                                      op->u.cbank.has_imm_offset ? op->u.cbank.imm_offset : 0));
          if (op->u.cbank.has_reg_offset) {
            if (!saw_mref) {
              captured.address_base_file = kBaseVectorRegister;
              captured.address_base_index =
                  static_cast<std::uint8_t>(op->u.cbank.reg_offset);
            }
            // A constant-bank offset is a 32-bit byte index even though the
            // value loaded can be 64 bits. NVBit exposes it on the CBANK
            // operand rather than as an MREF, so it must be preserved here or
            // replay mistakes LDC c[bank][R] for an immediate address.
            flat.push_back(make_operand(trace::OperandKind::Reg,
                                        static_cast<std::uint8_t>(op->u.cbank.reg_offset), 1, 0));
          }
          break;
        case InstrType::OperandType::MREF: {
          const std::int64_t displacement = op->u.mref.has_imm ? op->u.mref.imm : 0;
          const std::uint8_t address = address_width(row.space);
          if (op->u.mref.has_ra) {
            captured.address_base_file = kBaseVectorRegister;
            captured.address_base_index = static_cast<std::uint8_t>(op->u.mref.ra_num);
            flat.push_back(make_operand(trace::OperandKind::Reg,
                                        static_cast<std::uint8_t>(op->u.mref.ra_num), address,
                                        displacement));
          }
          if (op->u.mref.has_ur) {
            if (!op->u.mref.has_ra) {
              captured.address_base_file = kBaseUniformRegister;
              captured.address_base_index = static_cast<std::uint8_t>(op->u.mref.ur_num);
            }
            flat.push_back(make_operand(trace::OperandKind::UniformReg,
                                        static_cast<std::uint8_t>(op->u.mref.ur_num), address,
                                        op->u.mref.has_ra ? 0 : displacement));
          }
          if (!op->u.mref.has_ra && !op->u.mref.has_ur) {
            flat.push_back(make_operand(trace::OperandKind::Immediate, 0, address, displacement));
          }
          mref_last = flat.size() - 1;
          if (mref_count != 0xFF) {
            ++mref_count;
          }
          saw_mref = true;
          break;
        }
        case InstrType::OperandType::GENERIC: {
          int barrier = 0;
          if (parse_barrier_operand(op->u.generic.array, &barrier)) {
            flat.push_back(make_operand(trace::OperandKind::BarrierIndex,
                                        static_cast<std::uint8_t>(barrier), width, 0));
            if (depbar_barrier < 0) {
              depbar_barrier = barrier;
            }
            break;
          }
          declined_here = true;
          ++declined_operands_;
          break;
        }
        default:
          // MEM_DESC and TMA_PARAM_HANDLE. Neither has a kind in spec-01 s.3.4
          // and neither is read by anything this project runs.
          declined_here = true;
          ++declined_operands_;
          break;
      }
    }
    if (declined_here) {
      ++declined_instructions_;
    }
    if (opcode == "BAR" && entry->base_opcode == trace::kBaseOpcodeBarSync &&
        full.find(".SYNC") != std::string::npos &&
        flat.size() > 1) {
      return support::Status::error(
          ids::kOpcodeUnmapped,
          where + " is \"" + instr->getSass() +
              "\"; replay supports whole-CTA BAR.SYNC but not its thread-count form");
    }

    if (opcode == "DEPBAR") {
      if (depbar_barrier < 0 || depbar_barrier > 5) {
        return support::Status::error(ids::kRangeBarrier,
                                      where + " is \"" + instr->getSass() +
                                          "\" and names no dependence counter in zero to five");
      }
      row.depbar_barrier = static_cast<std::uint8_t>(depbar_barrier);
      row.depbar_threshold = static_cast<std::uint8_t>(depbar_threshold & 0xFF);
    } else {
      row.depbar_barrier = 7;  // this is not a DEPBAR
      row.depbar_threshold = 0;
    }

    // The destination rule, stated once. Operand zero is the destination when
    // the instruction writes a register at all, and a second register-like
    // operand beside a first predicate one is a second destination in two
    // forms: the compare-and-set forms, which write two predicates, and the
    // atomics, which lead with a predicate and follow it with the register the
    // value read is returned in. A pure store writes no register; an atomic
    // both loads and stores, so it does. A branch or a barrier writes none.
    //
    // The atomic clause names isLoad and isStore rather than an opcode because
    // that is the property it depends on. It is here because spec-02 section 7
    // captures the value an atomic returned, which is that second destination:
    // recorded as a source it would be read before the instruction rather than
    // after it, and the value would be whatever the register held before.
    //
    // What this does not catch is the carry-out of IADD3 and its relatives,
    // where the second operand is a predicate destination beside a register
    // first, and the value destination of SHFL, which has the atomics' shape
    // and neither loads nor stores: those are recorded as sources. It is stated
    // rather than hidden because nothing else in Stage 2 or Stage 3 reads the
    // split, and a rule that guessed per opcode would be a second opcode table.
    std::size_t destinations = 0;
    const bool writes_a_register = row.klass != trace::InstructionClass::Branch &&
                                   row.klass != trace::InstructionClass::Barrier &&
                                   !(instr->isStore() && !instr->isLoad());
    if (writes_a_register && !flat.empty() && is_register_like(flat[0].kind)) {
      destinations = 1;
      if (flat[0].kind == trace::OperandKind::PredReg && flat.size() > 1 &&
          is_register_like(flat[1].kind) &&
          (flat[1].kind == trace::OperandKind::PredReg ||
           (instr->isLoad() && instr->isStore()))) {
        destinations = 2;
      }
    }
    if (flat.size() - destinations > 6) {
      return support::Status::error(ids::kLimitExceeded,
                                    where + " is \"" + instr->getSass() + "\" and reduces to " +
                                        std::to_string(flat.size() - destinations) +
                                        " source operands, and spec-01 s.3.4 stores six");
    }
    row.dst_count = static_cast<std::uint8_t>(destinations);
    row.src_count = static_cast<std::uint8_t>(flat.size() - destinations);
    for (std::size_t d = 0; d < destinations; ++d) {
      row.dst[d] = flat[d];
    }
    for (std::size_t s = 0; s + destinations < flat.size(); ++s) {
      row.src[s] = flat[s + destinations];
    }

    // The value a store or an atomic writes is the operand after the memory
    // reference, which is where SASS puts it for every store form on sm_89.
    // spec-02 section 7 needs it by name and the flat list does not carry the
    // distinction, so it is recorded as a slot in row.src.
    captured.data_src_slot = 0xFF;
    if (saw_mref && mref_last + 1 < flat.size() && mref_last + 1 >= destinations) {
      captured.data_src_slot = static_cast<std::uint8_t>(mref_last + 1 - destinations);
    }

    // The value an atomic returns, by the destination rule above: the first
    // destination that is a register file, which is the one after the leading
    // predicate.
    captured.data_dst_slot = 0xFF;
    for (std::size_t d = 0; d < destinations; ++d) {
      if (row.dst[d].kind == trace::OperandKind::Reg ||
          row.dst[d].kind == trace::OperandKind::UniformReg) {
        captured.data_dst_slot = static_cast<std::uint8_t>(d);
        break;
      }
    }

    // A load whose memory ordering is stronger than the default, which is what
    // a volatile access compiles to. getOpcodeShort drops the modifiers and
    // the ordering modifier is matched here after the same full opcode has
    // supplied any grouped MMA operand widths above.
    captured.strong_ordering = full.find(".STRONG") != std::string::npos;
    captured.operand_slots = 0;

    if (row.klass == trace::InstructionClass::Branch) {
      for (std::size_t k = 0; k < flat.size(); ++k) {
        if (flat[k].kind != trace::OperandKind::Immediate || flat[k].value < 0) {
          continue;
        }
        const std::uint32_t candidate = static_cast<std::uint32_t>(flat[k].value);
        if (std::binary_search(offsets.begin(), offsets.end(), candidate)) {
          row.branch_target_pc = candidate;
          break;
        }
      }
    }

    // Global/generic addresses are later mapped to a CUDA allocation. Shared
    // addresses are already CTA-relative offsets and are carried with allocation
    // zero; the static memory-space row disambiguates that namespace.
    bool has_memory_reference = false;
    for (int k = 0; k < operand_count; ++k) {
      if (instr->getOperand(k)->type == InstrType::OperandType::MREF) {
        has_memory_reference = true;
        break;
      }
    }
    captured.captures_addresses =
        has_memory_reference && (row.space == trace::MemorySpace::Global ||
                                 row.space == trace::MemorySpace::Generic ||
                                 row.space == trace::MemorySpace::Shared);
    if (captured.captures_addresses &&
        instr->getMemorySpace() == InstrType::MemorySpace::GLOBAL_TO_SHARED &&
        mref_count >= 2) {
      captured.memory_reference_index = 1;
    }
    captured.captures_predicate = instr->hasPred() && !captured.captures_addresses;

    index_of[instr] = static_cast<std::uint32_t>(program_.instructions.size());
    program_.instructions.push_back(captured);
    instr_of_.push_back(instr);
  }

  // The partition. Blocks are recorded for this function before anything is
  // instrumented, because the block index the injected call carries is the
  // index in program_.blocks and the call is written with that constant.
  const std::uint32_t first_block = static_cast<std::uint32_t>(program_.blocks.size());

  for (std::size_t b = 0; b < block_instrs.size(); ++b) {
    CaptureBlock block;
    block.function = function_index;
    for (std::size_t n = 0; n < block_instrs[b].size(); ++n) {
      const auto at = index_of.find(block_instrs[b][n]);
      if (at == index_of.end()) {
        return integrity(name + " has a basic block holding an instruction that is not in the "
                                "function's own instruction list");
      }
      block.instructions.push_back(at->second);
    }
    if (block.instructions.empty()) {
      return integrity(name + " has an empty basic block");
    }
    program_.blocks.push_back(block);
  }

  return support::Status::ok();
}

// One operand slot, as spec-02 section 7's capture clause spells it: the
// instruction, the slot number, and a value in two halves because NVBit hands
// over one register at a time. A one-register operand passes a zero high half.
void StaticPass::insert_operand_call(Instr* instr, ipoint_t point, std::uint32_t index,
                                     std::uint32_t slot, const trace::Operand& operand) {
  nvbit_insert_call(instr, "nvtrc_operand", point);
  nvbit_add_call_arg_guard_pred_val(instr);
  nvbit_add_call_arg_const_val32(instr, index);
  nvbit_add_call_arg_const_val32(instr, slot);
  if (operand.kind == trace::OperandKind::UniformReg) {
    nvbit_add_call_arg_ureg_val(instr, operand.index);
    if (operand.width_regs >= 2) {
      nvbit_add_call_arg_ureg_val(instr, operand.index + 1);
    } else {
      nvbit_add_call_arg_const_val32(instr, 0);
    }
  } else {
    nvbit_add_call_arg_reg_val(instr, operand.index);
    if (operand.width_regs >= 2) {
      nvbit_add_call_arg_reg_val(instr, operand.index + 1);
    } else {
      nvbit_add_call_arg_const_val32(instr, 0);
    }
  }
  nvbit_add_call_arg_launch_val32(instr, 0);
  nvbit_add_call_arg_const_val64(instr, options_.channel_dev);
}

support::Status StaticPass::instrument(std::uint32_t first_block) {
  // The exit test of every candidate, by instruction index, so that the loop
  // below can insert its operand calls without searching the candidate list
  // once per instruction.
  std::unordered_map<std::uint32_t, std::uint32_t> candidate_of_exit_test;
  for (std::size_t c = 0; c < program_.spinloop_candidates.size(); ++c) {
    candidate_of_exit_test[program_.spinloop_candidates[c].exit_test] =
        static_cast<std::uint32_t>(c);
  }

  for (std::size_t b = first_block; b < program_.blocks.size(); ++b) {
    const std::uint32_t block_index = static_cast<std::uint32_t>(b);
    const CaptureBlock& block = program_.blocks[b];
    Instr* first = instr_of_[block.instructions[0]];

    // Inserted before the block's own instructions, because NVBit runs
    // injected calls in insertion order and a block entry that arrived after
    // the first instruction's memory record would put the record outside the
    // block it belongs to.
    nvbit_insert_call(first, "nvtrc_block_entry", IPOINT_BEFORE);
    nvbit_add_call_arg_guard_pred_val(first);
    nvbit_add_call_arg_const_val32(first, block_index);
    nvbit_add_call_arg_launch_val32(first, 0);
    nvbit_add_call_arg_const_val64(first, options_.channel_dev);

    for (std::size_t n = 0; n < block.instructions.size(); ++n) {
      const std::uint32_t index = block.instructions[n];
      Instr* instr = instr_of_[index];
      const CaptureInstruction& captured = program_.instructions[index];

      if (options_.every_instruction) {
        nvbit_insert_call(instr, "nvtrc_active_mask", IPOINT_BEFORE);
        nvbit_add_call_arg_guard_pred_val(instr);
        nvbit_add_call_arg_const_val32(instr, index);
        nvbit_add_call_arg_launch_val32(instr, 0);
        nvbit_add_call_arg_const_val64(instr, options_.channel_dev);
        continue;
      }
      if (captured.captures_addresses) {
        nvbit_insert_call(instr, "nvtrc_memory", IPOINT_BEFORE);
        nvbit_add_call_arg_guard_pred_val(instr);
        nvbit_add_call_arg_const_val32(instr, index);
        nvbit_add_call_arg_mref_addr64(instr, captured.memory_reference_index);
        nvbit_add_call_arg_const_val32(
            instr, static_cast<std::uint32_t>(captured.row.space));
        nvbit_add_call_arg_launch_val32(instr, 0);
        nvbit_add_call_arg_const_val64(instr, options_.channel_dev);
      } else if (captured.captures_predicate) {
        nvbit_insert_call(instr, "nvtrc_predicate", IPOINT_BEFORE);
        nvbit_add_call_arg_guard_pred_val(instr);
        nvbit_add_call_arg_const_val32(instr, index);
        nvbit_add_call_arg_launch_val32(instr, 0);
        nvbit_add_call_arg_const_val64(instr, options_.channel_dev);
      }
      if (captured.operand_slots == 0) {
        continue;
      }

      // Operand calls last, so the encode stage reads a row's memory or
      // predicate record before its operand records. Within these, the slots
      // are in insertion order and the one read after the instruction comes
      // last, which is the order slot numbers are assigned in below.
      const auto at = candidate_of_exit_test.find(index);
      if (at != candidate_of_exit_test.end()) {
        const trace::StaticInstruction& row = captured.row;
        std::uint32_t slot = 0;
        for (std::uint8_t s = 0; s < row.src_count; ++s) {
          if (row.src[s].kind != trace::OperandKind::Reg &&
              row.src[s].kind != trace::OperandKind::UniformReg) {
            continue;
          }
          if ((row.src[s].kind == trace::OperandKind::Reg && row.src[s].index == 255) ||
              (row.src[s].kind == trace::OperandKind::UniformReg && row.src[s].index == 63)) {
            continue;
          }
          insert_operand_call(instr, IPOINT_BEFORE, index, slot, row.src[s]);
          ++slot;
        }
        // The predicate the exit branch consumes, read after the comparison has
        // written it. Before the comparison it still holds the previous
        // iteration's answer, which is the value the branch already acted on.
        const std::uint32_t back_edge = program_.spinloop_candidates[at->second].back_edge;
        const std::uint8_t predicate = program_.instructions[back_edge].row.predicate_register;
        nvbit_insert_call(instr, "nvtrc_operand", IPOINT_AFTER);
        nvbit_add_call_arg_guard_pred_val(instr);
        nvbit_add_call_arg_const_val32(instr, index);
        nvbit_add_call_arg_const_val32(instr, slot);
        nvbit_add_call_arg_pred_val_at(instr, predicate);
        nvbit_add_call_arg_const_val32(instr, 0);
        nvbit_add_call_arg_launch_val32(instr, 0);
        nvbit_add_call_arg_const_val64(instr, options_.channel_dev);
        continue;
      }

      // A release site: the value written, and for an atomic the value it
      // returned, which exists only after the instruction has run.
      const trace::StaticInstruction& row = captured.row;
      insert_operand_call(instr, IPOINT_BEFORE, index, 0, row.src[captured.data_src_slot]);
      if (captured.operand_slots >= 2) {
        insert_operand_call(instr, IPOINT_AFTER, index, 1, row.dst[captured.data_dst_slot]);
      }
    }
  }

  return support::Status::ok();
}

}  // namespace tracer
}  // namespace nvarchsim
