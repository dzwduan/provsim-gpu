#include "tracer/host/spinloop.h"

#include <algorithm>

namespace nvarchsim {
namespace tracer {

namespace {

constexpr std::uint32_t kNoCandidate = 0xFFFFFFFFu;

// The registers that read as zero rather than as state. Capturing one would
// spend an operand slot on a constant the static row already carries.
constexpr std::uint8_t kZeroRegister = 255;
constexpr std::uint8_t kZeroUniformRegister = 63;

// The base opcodes of tracer/host/opcode_table.cpp that stop a warp until
// another warp arrives. spec-02 section 7 excludes a body holding a barrier
// that is not a memory fence, and this is that set: MEMBAR is the fence and is
// admitted, DEPBAR, LDGDEPBAR and NANOSLEEP are warp-local waits that no other
// warp has to reach, and BAR and ERRBAR are the two that cannot complete inside
// a loop only some warps are executing.
constexpr std::uint8_t kOpcodeBar = 5;
constexpr std::uint8_t kOpcodeErrbar = 22;

bool blocks_the_warp(const trace::StaticInstruction& row) {
  return row.klass == trace::InstructionClass::Barrier &&
         (row.base_opcode == kOpcodeBar || row.base_opcode == kOpcodeErrbar);
}

bool is_global_or_generic(trace::MemorySpace space) {
  return space == trace::MemorySpace::Global || space == trace::MemorySpace::Generic;
}

bool is_register_file(trace::OperandKind kind) {
  return kind == trace::OperandKind::Reg || kind == trace::OperandKind::UniformReg;
}

// A register operand naming state rather than the zero register.
bool holds_state(const trace::Operand& operand) {
  if (operand.kind == trace::OperandKind::Reg) {
    return operand.index != kZeroRegister;
  }
  if (operand.kind == trace::OperandKind::UniformReg) {
    return operand.index != kZeroUniformRegister;
  }
  return false;
}

bool same_register(const trace::Operand& operand, std::uint8_t file, std::uint8_t index) {
  const trace::OperandKind kind =
      file == kBaseUniformRegister ? trace::OperandKind::UniformReg : trace::OperandKind::Reg;
  return operand.kind == kind && operand.index == index;
}

// A memory operand's value fits the sixty-four bits spec-01 s.3.6 gives a
// LaneOperand when it occupies one or two registers. A wider one is not
// truncated: the instruction is left out of the release candidate set, which
// costs a declaration and never a wrong value.
bool value_fits(const trace::Operand& operand) {
  return operand.width_regs == 1 || operand.width_regs == 2;
}

// The instructions of each function, ascending by program counter. Program
// order is what the reaching-definition walk and the body range are stated in,
// and neither the order the producer discovered functions in nor the order
// NVBit returned instructions in is required to be that.
std::vector<std::vector<std::uint32_t>> instructions_by_function(const CaptureProgram& program) {
  std::vector<std::vector<std::uint32_t>> by_function(program.functions.size());
  for (std::size_t i = 0; i < program.instructions.size(); ++i) {
    const std::uint32_t function = program.instructions[i].function;
    if (function < by_function.size()) {
      by_function[function].push_back(static_cast<std::uint32_t>(i));
    }
  }
  for (std::size_t f = 0; f < by_function.size(); ++f) {
    std::sort(by_function[f].begin(), by_function[f].end(),
              [&program](std::uint32_t a, std::uint32_t b) {
                return program.instructions[a].row.pc_offset < program.instructions[b].row.pc_offset;
              });
  }
  return by_function;
}

// The constant-bank operand of the instruction that last defined a register
// before position, within one function. This is the reaching-definition walk of
// spec-02 section 7 restricted to the linear predecessor chain: exact when the
// definition is in the same basic block, which is where a kernel parameter's
// materialisation is, and an approximation otherwise. Both directions of that
// approximation cost a declaration and neither costs a wrong one -- the whole
// clause is an over-approximation the narrowing then cuts down.
bool defining_const_bank(const CaptureProgram& program, const std::vector<std::uint32_t>& order,
                         std::size_t position, std::uint8_t file, std::uint8_t index,
                         std::uint8_t* bank, std::int64_t* offset) {
  if (file == kBaseNone) {
    return false;
  }
  for (std::size_t back = position; back-- > 0;) {
    const trace::StaticInstruction& row = program.instructions[order[back]].row;
    bool defines = false;
    for (std::uint8_t d = 0; d < row.dst_count; ++d) {
      if (same_register(row.dst[d], file, index)) {
        defines = true;
        break;
      }
    }
    if (!defines) {
      continue;
    }
    for (std::uint8_t s = 0; s < row.src_count; ++s) {
      if (row.src[s].kind == trace::OperandKind::ConstBank) {
        *bank = row.src[s].index;
        *offset = row.src[s].value;
        return true;
      }
    }
    return false;
  }
  return false;
}

struct BankOffset {
  std::uint8_t bank;
  std::int64_t offset;
};

bool bank_offset_before(const BankOffset& a, const BankOffset& b) {
  if (a.bank != b.bank) {
    return a.bank < b.bank;
  }
  return a.offset < b.offset;
}

bool bank_offset_same(const BankOffset& a, const BankOffset& b) {
  return a.bank == b.bank && a.offset == b.offset;
}

// The syntactic clause of spec-02 section 7 over one natural loop, whose body
// is order[body .. back] inclusive. Returns false when the loop is one the rule
// does not match, which is the first of the three fallback causes and not an
// error.
bool match_candidate(const CaptureProgram& program, std::uint32_t function,
                     const std::vector<std::uint32_t>& order, std::size_t body, std::size_t back,
                     CaptureSpinloopCandidate* out) {
  const trace::StaticInstruction& edge = program.instructions[order[back]].row;

  // An unpredicated back edge closes a loop with no exit condition, and a
  // uniform predicate is read by an instrumentation call this tool does not
  // insert. Either way there is no exit comparison to substitute for.
  if (edge.predicate_register > 7 || edge.predicate_uniform != 0) {
    return false;
  }

  const std::uint32_t entry_pc = program.instructions[order[body]].row.pc_offset;
  const std::uint32_t back_pc = edge.pc_offset;

  // Single entry. A branch from outside the body into anywhere but the header
  // makes the range a region with two entries rather than a natural loop, and
  // the iteration the operand records are per would not be one trip of one
  // loop.
  for (std::size_t k = 0; k < order.size(); ++k) {
    if (k >= body && k <= back) {
      continue;
    }
    const std::uint32_t target = program.instructions[order[k]].row.branch_target_pc;
    if (target != trace::kNoBranchTarget && target > entry_pc && target <= back_pc) {
      return false;
    }
  }

  std::vector<std::uint32_t> body_loads;
  for (std::size_t k = body; k <= back; ++k) {
    const CaptureInstruction& instruction = program.instructions[order[k]];
    const trace::StaticInstruction& row = instruction.row;
    if (row.access == trace::AccessKind::Store && is_global_or_generic(row.space)) {
      return false;
    }
    if (blocks_the_warp(row)) {
      return false;
    }
    // "a load from a volatile or generic address space", narrowed to the spaces
    // spec-02 section 5 records addresses for. A poll load whose addresses are
    // never spooled could not be narrowed against anything, so its region would
    // come back empty on every run and the count would say the release set was
    // empty when the truth is that nothing was looked at.
    if (row.access == trace::AccessKind::Load && is_global_or_generic(row.space) &&
        (instruction.strong_ordering || row.space == trace::MemorySpace::Generic) &&
        row.dst_count >= 1 && is_register_file(row.dst[0].kind)) {
      body_loads.push_back(order[k]);
    }
  }
  if (body_loads.empty()) {
    return false;
  }

  // The exit test is the last instruction of the body that writes the predicate
  // the back edge reads. Last rather than first because a body that computes
  // the predicate twice exits on the second.
  std::size_t exit_test = back;
  bool found_exit_test = false;
  for (std::size_t k = back; k-- > body;) {
    const trace::StaticInstruction& row = program.instructions[order[k]].row;
    if (row.klass != trace::InstructionClass::FixedLatency) {
      continue;
    }
    bool writes = false;
    for (std::uint8_t d = 0; d < row.dst_count; ++d) {
      if (row.dst[d].kind == trace::OperandKind::PredReg &&
          row.dst[d].index == edge.predicate_register) {
        writes = true;
        break;
      }
    }
    if (writes) {
      exit_test = k;
      found_exit_test = true;
      break;
    }
  }
  if (!found_exit_test) {
    return false;
  }

  // The poll set: the body loads whose destination the exit comparison reads.
  const trace::StaticInstruction& test = program.instructions[order[exit_test]].row;
  std::vector<std::uint32_t> poll_loads;
  for (std::size_t l = 0; l < body_loads.size(); ++l) {
    const trace::Operand& produced = program.instructions[body_loads[l]].row.dst[0];
    for (std::uint8_t s = 0; s < test.src_count; ++s) {
      if (test.src[s].kind == produced.kind && test.src[s].index == produced.index) {
        poll_loads.push_back(body_loads[l]);
        break;
      }
    }
  }
  if (poll_loads.empty()) {
    return false;
  }

  // The operand slots: the comparison's register sources, then the predicate
  // the branch consumes. spec-01 s.3.5 stores six and validate_static_tables
  // enforces it, so a comparison reading more than five registers is a loop
  // whose region this schema cannot state.
  std::uint32_t slots = 1;
  for (std::uint8_t s = 0; s < test.src_count; ++s) {
    if (!holds_state(test.src[s])) {
      continue;
    }
    if (!value_fits(test.src[s])) {
      return false;
    }
    ++slots;
  }
  if (slots > kMaxSpinloopOperandSlots) {
    return false;
  }

  out->function = function;
  out->entry = order[body];
  out->exit_test = order[exit_test];
  out->back_edge = order[back];
  out->poll_loads = std::move(poll_loads);
  out->operand_count = static_cast<std::uint8_t>(slots);
  return true;
}

// The slots a release candidate captures: the value written, and for an atomic
// the value it returned. Zero when the instruction is no release candidate.
//
// Store and Atomic and not Reduction, although a reduction writes global memory
// as well. v2_layout.h's operand_bound_of_row gives a role-5 row an operand
// bound only for those two, so a reduction declared as a release site is a row
// the container has no place to put its value in. A program whose release is a
// RED therefore leaves its region's release set empty and the region is
// declined under that cause -- conservative, and visible in the count.
std::uint8_t release_slots(const CaptureInstruction& instruction) {
  const trace::StaticInstruction& row = instruction.row;
  if (!is_global_or_generic(row.space)) {
    return 0;
  }
  if (row.access != trace::AccessKind::Store && row.access != trace::AccessKind::Atomic) {
    return 0;
  }
  if (instruction.data_src_slot >= row.src_count) {
    return 0;
  }
  const trace::Operand& value = row.src[instruction.data_src_slot];
  if (!is_register_file(value.kind) || !value_fits(value)) {
    return 0;
  }
  if (row.access == trace::AccessKind::Atomic && instruction.data_dst_slot < row.dst_count &&
      is_register_file(row.dst[instruction.data_dst_slot].kind) &&
      value_fits(row.dst[instruction.data_dst_slot])) {
    return 2;
  }
  return 1;
}

}  // namespace

void analyze_spinloops(CaptureProgram* program, SpinloopStaticReport* report) {
  program->spinloop_candidates.clear();
  program->release_candidates.clear();
  for (std::size_t i = 0; i < program->instructions.size(); ++i) {
    program->instructions[i].operand_slots = 0;
  }
  report->loops = 0;
  report->candidates = 0;
  report->unmatched = 0;
  report->release_candidates = 0;

  const std::vector<std::vector<std::uint32_t>> by_function = instructions_by_function(*program);

  for (std::size_t f = 0; f < by_function.size(); ++f) {
    const std::vector<std::uint32_t>& order = by_function[f];
    for (std::size_t k = 0; k < order.size(); ++k) {
      const trace::StaticInstruction& row = program->instructions[order[k]].row;
      if (row.klass != trace::InstructionClass::Branch ||
          row.branch_target_pc == trace::kNoBranchTarget ||
          row.branch_target_pc > row.pc_offset) {
        continue;
      }
      // A natural loop is derived from the branch and the range it closes, not
      // from a dominator tree: nvbit_get_CFG returns basic blocks with no
      // successor edges, so there is no graph here to compute dominators over.
      // The single-entry check inside match_candidate is what the derivation
      // owes in exchange.
      std::size_t body = order.size();
      for (std::size_t j = 0; j <= k; ++j) {
        if (program->instructions[order[j]].row.pc_offset == row.branch_target_pc) {
          body = j;
          break;
        }
      }
      if (body > k) {
        continue;
      }
      ++report->loops;
      CaptureSpinloopCandidate candidate;
      if (!match_candidate(*program, static_cast<std::uint32_t>(f), order, body, k, &candidate)) {
        ++report->unmatched;
        continue;
      }
      program->spinloop_candidates.push_back(std::move(candidate));
    }
  }
  report->candidates = program->spinloop_candidates.size();

  // The constant-bank offsets that define the base of some poll load. This is
  // module-wide, as spec-02 section 7 writes it, and the walk that produced
  // each one stayed inside its own function.
  std::vector<BankOffset> poll_offsets;
  for (std::size_t c = 0; c < program->spinloop_candidates.size(); ++c) {
    const CaptureSpinloopCandidate& candidate = program->spinloop_candidates[c];
    const std::vector<std::uint32_t>& order = by_function[candidate.function];
    for (std::size_t p = 0; p < candidate.poll_loads.size(); ++p) {
      const CaptureInstruction& load = program->instructions[candidate.poll_loads[p]];
      const std::size_t position = static_cast<std::size_t>(
          std::find(order.begin(), order.end(), candidate.poll_loads[p]) - order.begin());
      BankOffset found;
      if (defining_const_bank(*program, order, position, load.address_base_file,
                              load.address_base_index, &found.bank, &found.offset)) {
        poll_offsets.push_back(found);
      }
    }
  }
  std::sort(poll_offsets.begin(), poll_offsets.end(), bank_offset_before);
  poll_offsets.erase(std::unique(poll_offsets.begin(), poll_offsets.end(), bank_offset_same),
                     poll_offsets.end());

  for (std::size_t f = 0; f < by_function.size(); ++f) {
    const std::vector<std::uint32_t>& order = by_function[f];
    for (std::size_t k = 0; k < order.size(); ++k) {
      const CaptureInstruction& instruction = program->instructions[order[k]];
      const std::uint8_t slots = release_slots(instruction);
      if (slots == 0) {
        continue;
      }
      // The same clause for a store and for an atomic. An earlier form of this
      // let every atomic through on the reasoning that an atomic is a
      // synchronisation instruction to begin with, which made every atomic in a
      // module with no matched loop a release candidate: instrumentation for a
      // region that cannot be declared, in a program that has no spinloop in
      // it. What decides a candidate is the address it writes, and the clause
      // that approximates that statically does not depend on which of the two
      // writes it.
      BankOffset found;
      if (!defining_const_bank(*program, order, k, instruction.address_base_file,
                               instruction.address_base_index, &found.bank, &found.offset)) {
        continue;
      }
      if (!std::binary_search(poll_offsets.begin(), poll_offsets.end(), found,
                              bank_offset_before)) {
        continue;
      }
      program->release_candidates.push_back(order[k]);
      program->instructions[order[k]].operand_slots = slots;
    }
  }
  std::sort(program->release_candidates.begin(), program->release_candidates.end());
  report->release_candidates = program->release_candidates.size();

  // The exit tests last. A comparison is not a memory instruction, so no
  // instruction is both an exit test and a release candidate and this cannot
  // overwrite a count assigned above.
  for (std::size_t c = 0; c < program->spinloop_candidates.size(); ++c) {
    const CaptureSpinloopCandidate& candidate = program->spinloop_candidates[c];
    program->instructions[candidate.exit_test].operand_slots = candidate.operand_count;
  }
}

ReleaseNarrowing::ReleaseNarrowing(const CaptureProgram& program, const SpinloopOptions& options)
    : program_(&program),
      options_(options),
      candidates_(program.spinloop_candidates.size()),
      candidate_of_poll_(program.instructions.size(), kNoCandidate),
      is_release_candidate_(program.instructions.size(), 0),
      retained_(program.instructions.size(), 0) {
  for (std::size_t c = 0; c < candidates_.size(); ++c) {
    candidates_[c].overflowed = false;
    const CaptureSpinloopCandidate& candidate = program.spinloop_candidates[c];
    for (std::size_t p = 0; p < candidate.poll_loads.size(); ++p) {
      // First writer wins, and the candidates arrive innermost first: a loop is
      // discovered at its back edge and the back edge of a nested loop precedes
      // the one that encloses it. The outer loop of a shared load therefore
      // polls nothing, comes back with an empty release set and is declined
      // under that cause, which is the conservative direction.
      std::uint32_t& owner = candidate_of_poll_[candidate.poll_loads[p]];
      if (owner == kNoCandidate) {
        owner = static_cast<std::uint32_t>(c);
      }
    }
  }
  for (std::size_t r = 0; r < program.release_candidates.size(); ++r) {
    is_release_candidate_[program.release_candidates[r]] = 1;
  }
}

void ReleaseNarrowing::observe_poll(std::uint32_t instruction, const std::uint64_t* addrs,
                                    unsigned count) {
  if (instruction >= candidate_of_poll_.size()) {
    return;
  }
  const std::uint32_t which = candidate_of_poll_[instruction];
  if (which == kNoCandidate) {
    return;
  }
  Candidate& candidate = candidates_[which];
  if (candidate.overflowed) {
    return;
  }
  for (unsigned a = 0; a < count; ++a) {
    const auto at = std::lower_bound(candidate.polled.begin(), candidate.polled.end(), addrs[a]);
    if (at != candidate.polled.end() && *at == addrs[a]) {
      continue;
    }
    if (candidate.polled.size() >= options_.max_polled_addresses) {
      // The set is released rather than kept. spec-02 section 7 requires that a
      // partial release set is never written, and a set that stayed in memory
      // is one a later change could write.
      candidate.overflowed = true;
      std::vector<std::uint64_t>().swap(candidate.polled);
      return;
    }
    candidate.polled.insert(at, addrs[a]);
  }
}

void ReleaseNarrowing::observe_release(std::uint32_t instruction, const std::uint64_t* addrs,
                                       unsigned count) {
  if (instruction >= is_release_candidate_.size() || is_release_candidate_[instruction] == 0) {
    return;
  }
  for (std::size_t c = 0; c < candidates_.size(); ++c) {
    Candidate& candidate = candidates_[c];
    if (candidate.overflowed || candidate.polled.empty()) {
      continue;
    }
    bool writes_polled = false;
    for (unsigned a = 0; a < count && !writes_polled; ++a) {
      writes_polled =
          std::binary_search(candidate.polled.begin(), candidate.polled.end(), addrs[a]);
    }
    if (!writes_polled) {
      continue;
    }
    const auto at =
        std::lower_bound(candidate.releases.begin(), candidate.releases.end(), instruction);
    if (at == candidate.releases.end() || *at != instruction) {
      candidate.releases.insert(at, instruction);
    }
  }
}

SpinloopNarrowing ReleaseNarrowing::finish() {
  SpinloopNarrowing out;
  out.declined_empty_release_set = 0;
  out.declined_address_overflow = 0;
  std::fill(retained_.begin(), retained_.end(), 0);

  for (std::size_t c = 0; c < candidates_.size(); ++c) {
    const Candidate& candidate = candidates_[c];
    if (candidate.overflowed) {
      ++out.declined_address_overflow;
      continue;
    }
    if (candidate.releases.empty()) {
      ++out.declined_empty_release_set;
      continue;
    }
    SpinloopNarrowing::Region region;
    region.candidate = static_cast<std::uint32_t>(c);
    const std::vector<std::uint32_t>& matched = program_->spinloop_candidates[c].poll_loads;
    for (std::size_t p = 0; p < matched.size(); ++p) {
      if (candidate_of_poll_[matched[p]] == static_cast<std::uint32_t>(c)) {
        region.poll_loads.push_back(matched[p]);
      }
    }
    std::sort(region.poll_loads.begin(), region.poll_loads.end());
    region.release_sites = candidate.releases;
    out.declared.push_back(std::move(region));

    retained_[program_->spinloop_candidates[c].exit_test] = 1;
    for (std::size_t r = 0; r < candidate.releases.size(); ++r) {
      retained_[candidate.releases[r]] = 1;
    }
  }
  return out;
}

bool ReleaseNarrowing::retains_operands(std::uint32_t instruction) const {
  return instruction < retained_.size() && retained_[instruction] != 0;
}

}  // namespace tracer
}  // namespace nvarchsim
