#ifndef NVARCHSIM_TESTS_MODEL_TENSOR_TEST_SUPPORT_H
#define NVARCHSIM_TESTS_MODEL_TENSOR_TEST_SUPPORT_H

#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#include "model/tensor_opcode.h"
#include "sm_test_support.h"
#include "support/config_tree.h"
#include "support/diagnostic.h"
#include "support/status.h"
#include "trace/trace_seam.h"

// Readers for the two shapes of probe fixture the tensor checks are run
// against, and the configuration composer the rejection checks need.
//
// The fixtures are parsed rather than transcribed. A check carrying its own
// copy of what cuobjdump printed would agree with itself while the fixture
// changed underneath it, and the fixtures are the only statement in this tree
// about what a real image contains.
//
// blank_row and reg_operand come from sm_test_support.h rather than from a copy
// here: there is one definition in this directory of what an all-fields-set row
// is, and a fixture that carried its own would drift from the seam.

namespace nvarchsim {
namespace model_test {

// spec-01 section 6 owns these identifiers. src/model/tensor_opcode.cpp and
// src/model/sm_pipes.cpp each name the ones they need for the same reason this
// does: the trace seam carries base_opcode as an integer and exposes no
// constants. Three copies of a number is a drift hazard, so
// tensor_taxonomy_test checks this copy against sm_pipes.cpp's by routing every
// row it builds through pipe_of.
inline constexpr std::uint32_t kProbeBaseOpcodeDmma = 19;
inline constexpr std::uint32_t kProbeBaseOpcodeHmma = 38;
inline constexpr std::uint32_t kProbeBaseOpcodeImma = 48;
inline constexpr std::uint32_t kProbeBaseOpcodeLdsm = 58;
inline constexpr std::uint32_t kProbeBaseOpcodeQmma = 72;

// One row of probe/seq*.txt: the disassembled instruction and the control
// fields cuobjdump's annotation columns carry beside it.
struct ProbeRow {
  ProbeRow()
      : opcode(),
        operands(),
        stall(0),
        yield_encoded(0),
        write_barrier(7),
        read_barrier(7),
        wait_mask(0),
        reuse_mask(0),
        annotated_reuse_operands(0),
        truncated(false) {}

  std::string opcode;                 // the full string, modifiers included
  std::vector<std::string> operands;  // destination first, as written
  std::uint8_t stall;
  std::uint8_t yield_encoded;
  std::uint8_t write_barrier;
  std::uint8_t read_barrier;
  std::uint8_t wait_mask;
  std::uint8_t reuse_mask;
  std::uint8_t annotated_reuse_operands;  // operands printed with a .reuse suffix
  bool truncated;  // the scan clipped the operand list at a fixed column
};

inline std::vector<std::string> split_whitespace(const std::string& line) {
  std::vector<std::string> tokens;
  std::string current;
  for (std::size_t i = 0; i < line.size(); ++i) {
    const char c = line[i];
    if (c == ' ' || c == '\t' || c == '\r') {
      if (!current.empty()) {
        tokens.push_back(current);
        current.clear();
      }
      continue;
    }
    current.push_back(c);
  }
  if (!current.empty()) {
    tokens.push_back(current);
  }
  return tokens;
}

inline std::uint8_t parse_binary_mask(const std::string& text) {
  std::uint8_t value = 0;
  for (std::size_t i = 0; i < text.size(); ++i) {
    value = static_cast<std::uint8_t>(value << 1);
    if (text[i] == '1') {
      value = static_cast<std::uint8_t>(value | 1u);
    }
  }
  return value;
}

// True when the operand names a regular register, and then *index is its
// number. "R100.reuse" and "R44.COL" are registers; "RZ", "UR7", "P5" and
// "[R3+UR4+0x8]" are not.
inline bool parse_register_operand(const std::string& text, std::uint8_t* index) {
  if (text.size() < 2 || text[0] != 'R') {
    return false;
  }
  std::size_t at = 1;
  std::uint32_t value = 0;
  while (at < text.size() && text[at] >= '0' && text[at] <= '9') {
    value = value * 10 + static_cast<std::uint32_t>(text[at] - '0');
    ++at;
  }
  if (at == 1 || value > 255) {
    return false;
  }
  if (at != text.size() && text[at] != '.') {
    return false;
  }
  *index = static_cast<std::uint8_t>(value);
  return true;
}

inline bool operand_has_reuse_suffix(const std::string& text) {
  return text.find(".reuse") != std::string::npos;
}

// The base opcode of a disassembled string, by its family. False for a family
// outside the matrix unit and the fragment load.
inline bool probe_base_opcode(const std::string& text, std::uint32_t* out) {
  const std::size_t dot = text.find('.');
  const std::string family = dot == std::string::npos ? text : text.substr(0, dot);
  if (family == "HMMA") {
    *out = kProbeBaseOpcodeHmma;
  } else if (family == "IMMA") {
    *out = kProbeBaseOpcodeImma;
  } else if (family == "QMMA") {
    *out = kProbeBaseOpcodeQmma;
  } else if (family == "LDSM") {
    *out = kProbeBaseOpcodeLdsm;
  } else if (family == "DMMA") {
    *out = kProbeBaseOpcodeDmma;
  } else {
    return false;
  }
  return true;
}

// probe/seq*.txt: an instruction, then stall, yield, write barrier, read
// barrier, wait mask and reuse mask. The instruction text contains spaces, so
// the six columns are taken from the end of the line.
inline bool read_probe_sequence(const std::string& path, std::vector<ProbeRow>* out) {
  std::ifstream input(path.c_str());
  if (!input) {
    return false;
  }
  std::string line;
  while (std::getline(input, line)) {
    const std::vector<std::string> tokens = split_whitespace(line);
    if (tokens.size() < 7 || tokens[0] == "instruction") {
      continue;
    }
    const std::size_t columns = tokens.size() - 6;

    ProbeRow row;
    row.stall = static_cast<std::uint8_t>(std::atoi(tokens[columns + 0].c_str()));
    row.yield_encoded = static_cast<std::uint8_t>(std::atoi(tokens[columns + 1].c_str()));
    row.write_barrier = static_cast<std::uint8_t>(std::atoi(tokens[columns + 2].c_str()));
    row.read_barrier = static_cast<std::uint8_t>(std::atoi(tokens[columns + 3].c_str()));
    row.wait_mask = parse_binary_mask(tokens[columns + 4]);
    row.reuse_mask = static_cast<std::uint8_t>(std::atoi(tokens[columns + 5].c_str()));

    std::size_t first = 0;
    if (!tokens[first].empty() && tokens[first][0] == '@') {
      ++first;  // the predicate guard is not part of the opcode
    }
    if (first >= columns) {
      continue;
    }
    row.opcode = tokens[first];

    // The operand list is everything between the opcode and the annotation
    // columns, re-joined and split on commas.
    std::string operands;
    for (std::size_t i = first + 1; i < columns; ++i) {
      operands += tokens[i];
    }
    // The scan clips the instruction text at a fixed column, so a long operand
    // list loses its tail and the last name may be a prefix of a real one. A
    // row that ends without a closing bracket or that ends in a comma is one of
    // those; sequences taken from it are read for their control columns only.
    row.truncated = !operands.empty() && operands[operands.size() - 1] == ',';

    std::string current;
    for (std::size_t i = 0; i <= operands.size(); ++i) {
      if (i == operands.size() || operands[i] == ',') {
        if (!current.empty()) {
          row.operands.push_back(current);
          if (operand_has_reuse_suffix(current)) {
            row.annotated_reuse_operands =
                static_cast<std::uint8_t>(row.annotated_reuse_operands + 1);
          }
          current.clear();
        }
        continue;
      }
      current.push_back(operands[i]);
    }
    out->push_back(row);
  }
  return true;
}

// probe/mma_cublas*.txt: a count and an opcode string per row, under header
// lines this reader skips by requiring the first token to be a number.
struct ProbeOpcodeCount {
  ProbeOpcodeCount() : count(0), opcode() {}

  std::uint64_t count;
  std::string opcode;
};

inline bool read_probe_opcode_counts(const std::string& path,
                                     std::vector<ProbeOpcodeCount>* out) {
  std::ifstream input(path.c_str());
  if (!input) {
    return false;
  }
  std::string line;
  while (std::getline(input, line)) {
    const std::vector<std::string> tokens = split_whitespace(line);
    if (tokens.size() != 2) {
      continue;
    }
    bool numeric = true;
    for (std::size_t i = 0; i < tokens[0].size(); ++i) {
      if (tokens[0][i] < '0' || tokens[0][i] > '9') {
        numeric = false;
        break;
      }
    }
    if (!numeric) {
      continue;
    }
    ProbeOpcodeCount row;
    row.count = static_cast<std::uint64_t>(std::atoll(tokens[0].c_str()));
    row.opcode = tokens[1];
    out->push_back(row);
  }
  return true;
}

// A static row for an MMA, with the operand group widths the taxonomy states
// for that opcode. The widths are not in the disassembly text: a register
// operand prints as one name whether it names one register or four, and the
// instruction's definition is what says which.
inline trace::StaticInstruction mma_row(model::TensorOpcode opcode, std::uint32_t base_opcode,
                                        std::uint8_t dst, std::uint8_t a, std::uint8_t b,
                                        std::uint8_t c) {
  const model::TensorOpInfo& info = model::tensor_op_info(opcode);
  trace::StaticInstruction row = blank_row();
  row.base_opcode = base_opcode;
  row.dst_count = 1;
  row.dst[0] = reg_operand(dst, info.c_regs);
  row.src_count = 3;
  row.src[0] = reg_operand(a, info.a_regs);
  row.src[1] = reg_operand(b, info.b_regs);
  row.src[2] = reg_operand(c, info.c_regs);
  return row;
}

// The same, from a disassembled row: the register numbers and the control
// fields come from the fixture, the widths from the decoded identity.
inline bool probe_mma_row(const ProbeRow& probe, model::TensorOpcode opcode,
                          trace::StaticInstruction* out) {
  std::uint32_t base_opcode = 0;
  if (!probe_base_opcode(probe.opcode, &base_opcode) || probe.operands.size() < 4) {
    return false;
  }
  std::uint8_t index[4] = {0, 0, 0, 0};
  for (std::size_t i = 0; i < 4; ++i) {
    if (!parse_register_operand(probe.operands[i], &index[i])) {
      return false;
    }
  }
  trace::StaticInstruction row = mma_row(opcode, base_opcode, index[0], index[1], index[2],
                                         index[3]);
  row.stall_count = probe.stall;
  row.yield_encoded = probe.yield_encoded;
  row.write_barrier = probe.write_barrier;
  row.read_barrier = probe.read_barrier;
  row.wait_mask = probe.wait_mask;
  row.reuse_mask = probe.reuse_mask;
  *out = row;
  return true;
}

// The shipped tensor parameters with keys removed and keys added, loaded as a
// run would load them.
//
// The base file is read rather than restated so that a rejection check is
// caused by the one key it changes and by nothing else. A key the caller states
// is dropped from the copy first: load_config refuses a key defined twice
// rather than taking the later one, which is what keeps a run from shadowing a
// layer default, and it applies to a fixture as much as to a run.
inline support::Status compose_tensor_config(
    const std::string& base_path, const std::string& scratch_dir, const std::string& name,
    const std::vector<std::string>& dropped,
    const std::vector<std::pair<std::string, std::string> >& stated, support::ConfigTree* out) {
  std::ifstream base(base_path.c_str());
  if (!base) {
    return support::Status::error(support::diagnostic_id::kFileUnreadable, base_path);
  }
  const std::string composed_path = scratch_dir + "/" + name;
  std::ofstream composed(composed_path.c_str());
  if (!composed) {
    return support::Status::error(support::diagnostic_id::kFileUnwritable, composed_path);
  }

  std::string line;
  while (std::getline(base, line)) {
    const std::size_t equals = line.find('=');
    bool removed = false;
    if (equals != std::string::npos && equals > 0) {
      const std::size_t first = line.find_first_not_of(" \t");
      const std::size_t last = line.find_last_not_of(" \t", equals - 1);
      if (first != std::string::npos && last != std::string::npos && first <= last) {
        const std::string key = line.substr(first, last - first + 1);
        for (std::size_t i = 0; i < dropped.size() && !removed; ++i) {
          removed = dropped[i] == key;
        }
        for (std::size_t i = 0; i < stated.size() && !removed; ++i) {
          removed = stated[i].first == key;
        }
      }
    }
    if (!removed) {
      composed << line << "\n";
    }
  }
  for (std::size_t i = 0; i < stated.size(); ++i) {
    composed << stated[i].first << " = " << stated[i].second << "\n";
  }
  composed.close();

  std::vector<std::string> paths;
  paths.push_back(composed_path);
  return support::load_config(paths, out);
}

}  // namespace model_test
}  // namespace nvarchsim

#endif  // NVARCHSIM_TESTS_MODEL_TENSOR_TEST_SUPPORT_H
