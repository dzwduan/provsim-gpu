#include "tracer/host/block_check.h"

#include <algorithm>
#include <vector>

#include "support/diagnostic.h"
#include "tracer/host/spool_file.h"
#include "tracer/host/spool_record.h"

namespace nvarchsim {
namespace tracer {

namespace {

support::Status integrity(const std::string& detail) {
  return support::Status::error(support::diagnostic_id::kIntegrity, detail);
}

std::string hex_mask(std::uint32_t mask) {
  static const char digits[] = "0123456789abcdef";
  std::string text = "0x";
  for (int shift = 28; shift >= 0; shift -= 4) {
    text += digits[(mask >> shift) & 0xFu];
  }
  return text;
}

// The records of one warp in the order the channel delivered them, which within
// a warp is program order, spec-02 section 9.
struct WarpRecords {
  std::uint32_t launch_seq;
  std::uint32_t warp_slot;
  std::vector<SpoolRecord> records;
};

bool warp_before(const WarpRecords& a, const WarpRecords& b) {
  if (a.launch_seq != b.launch_seq) {
    return a.launch_seq < b.launch_seq;
  }
  return a.warp_slot < b.warp_slot;
}

}  // namespace

support::Status check_block_invariant(const CaptureProgram& program,
                                      const std::string& spool_path, BlockCheckReport* report) {
  BlockCheckReport counted;
  counted.warps = 0;
  counted.blocks_entered = 0;
  counted.instructions_checked = 0;

  // Grouped as the spool is read. The index is a linear search over a vector
  // that stays short for a fixture and is not the shape a benchmark would need;
  // this mode is not run over a benchmark.
  std::vector<WarpRecords> warps;
  {
    SpoolReader reader;
    const support::Status opened = reader.open(spool_path);
    if (!opened.is_ok()) {
      return opened;
    }
    std::uint64_t index = 0;
    for (;;) {
      bool have = false;
      SpoolRecord head;
      const std::uint64_t* addrs = nullptr;
      const support::Status read = reader.next(&have, &head, &addrs);
      if (!read.is_ok()) {
        return read;
      }
      if (!have) {
        break;
      }
      const std::string where = "spool record " + std::to_string(index);
      ++index;
      if (head.kind == kSpoolFlush) {
        continue;
      }
      if (head.kind != kSpoolBlockEntry && head.kind != kSpoolActiveMask) {
        return integrity(where + " has kind " + std::to_string(head.kind) +
                         ", and the verification mode pushes block entries and active masks only");
      }
      if (head.launch_seq >= program.launches.size()) {
        return integrity(where + " names launch " + std::to_string(head.launch_seq) +
                         " and this run made " + std::to_string(program.launches.size()));
      }
      std::size_t at = warps.size();
      for (std::size_t w = 0; w < warps.size(); ++w) {
        if (warps[w].launch_seq == head.launch_seq && warps[w].warp_slot == head.warp_slot) {
          at = w;
          break;
        }
      }
      if (at == warps.size()) {
        WarpRecords entry;
        entry.launch_seq = head.launch_seq;
        entry.warp_slot = head.warp_slot;
        warps.push_back(entry);
      }
      warps[at].records.push_back(head);
    }
    const support::Status closed = reader.close();
    if (!closed.is_ok()) {
      return closed;
    }
  }

  // Ordered so that a failure names the same warp on two runs of the same
  // program. Arrival order across warps is not reproducible, DR-0017.
  std::sort(warps.begin(), warps.end(), warp_before);
  counted.warps = warps.size();

  for (std::size_t w = 0; w < warps.size(); ++w) {
    const WarpRecords& warp = warps[w];
    const std::string who = "launch " + std::to_string(warp.launch_seq) + " warp slot " +
                            std::to_string(warp.warp_slot);
    std::size_t position = 0;
    while (position < warp.records.size()) {
      const SpoolRecord& entry = warp.records[position];
      if (entry.kind != kSpoolBlockEntry) {
        return integrity(who + " has an active-mask record for instruction " +
                         std::to_string(entry.subject) +
                         " outside any block, so the block it belongs to was not delivered");
      }
      if (entry.subject >= program.blocks.size()) {
        return integrity(who + " enters block " + std::to_string(entry.subject) +
                         ", which this run did not instrument");
      }
      const CaptureBlock& block = program.blocks[entry.subject];
      const std::uint32_t expected = entry.mask;
      ++position;
      ++counted.blocks_entered;

      for (std::size_t b = 0; b < block.instructions.size(); ++b) {
        const std::uint32_t index = block.instructions[b];
        if (position >= warp.records.size()) {
          return integrity(who + " ends inside block " + std::to_string(entry.subject) +
                           ", before the active mask of its instruction " + std::to_string(b));
        }
        const SpoolRecord& observed = warp.records[position];
        ++position;
        if (observed.kind != kSpoolActiveMask || observed.subject != index) {
          return integrity(who + " was expecting the active mask of instruction " +
                           std::to_string(index) + " and read kind " +
                           std::to_string(observed.kind) + " for instruction " +
                           std::to_string(observed.subject));
        }
        ++counted.instructions_checked;
        if (observed.mask == expected) {
          continue;
        }
        // spec-02 section 5's precondition does not hold for this partition.
        // The instruction is named because it is the one to move to a block
        // boundary, which is what plan-t-tracer AC-3's negative case asks the
        // failure to say.
        const CaptureInstruction& instruction = program.instructions[index];
        return support::Status::error(
            support::diagnostic_id::kBlockInvariant,
            who + " executes " + program.functions[instruction.function].name +
                " at program counter " + std::to_string(instruction.row.pc_offset) +
                " under active mask " + hex_mask(observed.mask) +
                ", and it is the instruction at position " + std::to_string(b) + " of block " +
                std::to_string(entry.subject) + ", which was entered under " +
                hex_mask(expected) +
                "; an instruction that changes the active mask has to end a block");
      }
    }
  }

  if (report != nullptr) {
    *report = counted;
  }
  return support::Status::ok();
}

}  // namespace tracer
}  // namespace nvarchsim
