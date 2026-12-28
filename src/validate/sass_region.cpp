#include "validate/sass_region.h"

#include <cstdlib>
#include <sstream>

#include "model/sm_dependence.h"
#include "support/diagnostic.h"
#include "trace/sm89_control.h"
#include "trace/trace_seam.h"

namespace nvarchsim {
namespace validate {
namespace {

std::string trim(const std::string& text) {
  std::string::size_type first = 0;
  while (first < text.size() && (text[first] == ' ' || text[first] == '\t' || text[first] == '\r')) {
    ++first;
  }
  std::string::size_type last = text.size();
  while (last > first &&
         (text[last - 1] == ' ' || text[last - 1] == '\t' || text[last - 1] == '\r')) {
    --last;
  }
  return text.substr(first, last - first);
}

bool starts_with(const std::string& text, const char* prefix) {
  const std::string wanted(prefix);
  return text.size() >= wanted.size() && text.compare(0, wanted.size(), wanted) == 0;
}

// "arch = sm_89" appears once per fatbin section. A multi-architecture binary
// holds the same function names in every section, so the architecture is read
// before the function and not after.
bool architecture_line(const std::string& trimmed, std::string* out) {
  if (!starts_with(trimmed, "arch")) {
    return false;
  }
  const std::string::size_type equals = trimmed.find('=');
  if (equals == std::string::npos) {
    return false;
  }
  *out = trim(trimmed.substr(equals + 1));
  return !out->empty();
}

bool function_line(const std::string& trimmed, std::string* out) {
  if (!starts_with(trimmed, "Function :")) {
    return false;
  }
  *out = trim(trimmed.substr(std::string("Function :").size()));
  return !out->empty();
}

// A listing line is one of three things: an instruction, the second encoding
// word of the instruction above it, or neither. The three are told apart by
// what is left after the leading /*...*/ comment: an instruction has its opcode
// there, an encoding word has nothing.
bool split_leading_comment(const std::string& trimmed, std::string* comment, std::string* rest) {
  if (!starts_with(trimmed, "/*")) {
    return false;
  }
  const std::string::size_type close = trimmed.find("*/");
  if (close == std::string::npos) {
    return false;
  }
  *comment = trim(trimmed.substr(2, close - 2));
  *rest = trim(trimmed.substr(close + 2));
  return true;
}

// The encoding word a listing prints as a trailing comment. Absent when the
// tool was asked not to print it, which the caller is told about rather than
// left to infer from a zero.
bool trailing_encoding(const std::string& rest, std::uint64_t* word, std::string* text) {
  const std::string::size_type open = rest.rfind("/*");
  if (open == std::string::npos || rest.size() < 2 || rest.compare(rest.size() - 2, 2, "*/") != 0) {
    *text = rest;
    return false;
  }
  const std::string body = trim(rest.substr(open + 2, rest.size() - open - 4));
  *text = trim(rest.substr(0, open));
  *word = std::strtoull(body.c_str(), nullptr, 0);
  return true;
}

std::string strip_semicolon(const std::string& text) {
  const std::string trimmed = trim(text);
  if (!trimmed.empty() && trimmed[trimmed.size() - 1] == ';') {
    return trim(trimmed.substr(0, trimmed.size() - 1));
  }
  return trimmed;
}

// clock64() compiles to CS2R reading SR_CLOCKLO; spec-07 section 2 names
// SR_GLOBALTIMERLO alongside it because %globaltimer reaches the same
// instruction with a different source register. Both are accepted and the
// opcode is required as well as the source, because CS2R with SRZ is how this
// compiler zeroes a register pair and that is not a clock read.
bool is_clock_read(const std::string& text) {
  if (text.find("CS2R") == std::string::npos) {
    return false;
  }
  return text.find("SR_CLOCKLO") != std::string::npos ||
         text.find("SR_GLOBALTIMERLO") != std::string::npos;
}

// The opcode word, with any predicate prefix removed. "@!P0 BRA 0x160" and
// "BRA 0x160" are the same branch.
std::string opcode_of(const std::string& text) {
  std::string::size_type start = 0;
  if (!text.empty() && text[0] == '@') {
    const std::string::size_type space = text.find(' ');
    if (space == std::string::npos) {
      return std::string();
    }
    start = space + 1;
    while (start < text.size() && text[start] == ' ') {
      ++start;
    }
  }
  const std::string::size_type end = text.find(' ', start);
  return text.substr(start, end == std::string::npos ? std::string::npos : end - start);
}

// The last hexadecimal operand of a branch, which is where it goes.
bool branch_target(const std::string& text, std::uint64_t* out) {
  const std::string opcode = opcode_of(text);
  if (opcode.compare(0, 3, "BRA") != 0) {
    return false;
  }
  const std::string::size_type marker = text.rfind("0x");
  if (marker == std::string::npos) {
    return false;
  }
  *out = std::strtoull(text.c_str() + marker, nullptr, 16);
  return true;
}

trace::RawWord raw_word_of(const SassInstruction& instruction) {
  trace::RawWord word;
  for (unsigned i = 0; i < 8; ++i) {
    word.byte[i] = static_cast<std::uint8_t>((instruction.encoding_low >> (8u * i)) & 0xffu);
    word.byte[8u + i] = static_cast<std::uint8_t>((instruction.encoding_high >> (8u * i)) & 0xffu);
  }
  return word;
}

}  // namespace

support::Status extract_sass_region(const std::string& listing, const std::string& architecture,
                                    const std::string& symbol, SassRegion* out) {
  std::istringstream input(listing);
  std::string line;
  std::size_t number = 0;

  std::string current_architecture;
  std::string current_function;
  bool architecture_seen = false;

  // Collected per matching function, so that a second match is an error rather
  // than an override of the first.
  std::vector<std::string> matched_functions;
  std::vector<SassInstruction> matched_instructions;
  std::vector<std::size_t> clock_reads;  // indices into matched_instructions

  while (std::getline(input, line)) {
    ++number;
    const std::string trimmed = trim(line);
    if (trimmed.empty()) {
      continue;
    }
    std::string found;
    if (architecture_line(trimmed, &found)) {
      current_architecture = found;
      current_function.clear();
      if (found == architecture) {
        architecture_seen = true;
      }
      continue;
    }
    if (function_line(trimmed, &found)) {
      current_function = found;
      if (current_architecture == architecture && found.find(symbol) != std::string::npos) {
        matched_functions.push_back(found);
      }
      continue;
    }
    if (current_architecture != architecture || current_function.empty() ||
        matched_functions.empty() || current_function != matched_functions.back()) {
      continue;
    }

    std::string comment;
    std::string rest;
    if (!split_leading_comment(trimmed, &comment, &rest)) {
      continue;
    }
    if (rest.empty()) {
      // The second encoding word of the instruction above.
      if (!matched_instructions.empty() && !matched_instructions.back().encoded) {
        matched_instructions.back().encoding_high = std::strtoull(comment.c_str(), nullptr, 0);
        matched_instructions.back().encoded = true;
      }
      continue;
    }
    SassInstruction instruction;
    instruction.address = comment;
    instruction.encoding_low = 0;
    instruction.encoding_high = 0;
    instruction.encoded = false;
    instruction.line = number;
    std::string body;
    std::uint64_t low = 0;
    if (trailing_encoding(rest, &low, &body)) {
      instruction.encoding_low = low;
    }
    instruction.text = strip_semicolon(body);
    if (instruction.text.empty()) {
      continue;
    }
    if (is_clock_read(instruction.text)) {
      clock_reads.push_back(matched_instructions.size());
    }
    matched_instructions.push_back(instruction);
  }

  if (!architecture_seen) {
    std::ostringstream detail;
    detail << "the listing holds no section for " << architecture;
    return support::Status::error(support::diagnostic_id::kRegionNotDelimited, detail.str());
  }
  if (matched_functions.empty()) {
    std::ostringstream detail;
    detail << "no function in the " << architecture << " section has a name containing \"" << symbol
           << "\"";
    return support::Status::error(support::diagnostic_id::kRegionNotDelimited, detail.str());
  }
  if (matched_functions.size() > 1) {
    std::ostringstream detail;
    detail << matched_functions.size() << " functions in the " << architecture
           << " section have names containing \"" << symbol << "\":";
    for (std::size_t i = 0; i < matched_functions.size(); ++i) {
      detail << " " << matched_functions[i];
    }
    return support::Status::error(support::diagnostic_id::kRegionNotDelimited, detail.str());
  }
  if (clock_reads.size() != 2) {
    std::ostringstream detail;
    detail << matched_functions[0] << " in the " << architecture << " section holds "
           << clock_reads.size()
           << " clock reads; the measured region is delimited by exactly two, so a region cannot "
              "be taken from it";
    return support::Status::error(support::diagnostic_id::kRegionNotDelimited, detail.str());
  }

  out->architecture = architecture;
  out->function = matched_functions[0];
  out->begin_line = matched_instructions[clock_reads[0]].line;
  out->end_line = matched_instructions[clock_reads[1]].line;
  out->begin_address = matched_instructions[clock_reads[0]].address;
  out->end_address = matched_instructions[clock_reads[1]].address;
  out->instructions.clear();
  for (std::size_t i = clock_reads[0] + 1; i < clock_reads[1]; ++i) {
    out->instructions.push_back(matched_instructions[i]);
  }
  return support::Status::ok();
}

support::Status check_region_instructions(const SassRegion& region, std::size_t declared) {
  if (region.instructions.size() == declared) {
    return support::Status::ok();
  }
  std::ostringstream detail;
  detail << region.function << " on " << region.architecture << " holds "
         << region.instructions.size() << " instructions between its two clock reads (lines "
         << region.begin_line << " and " << region.end_line << "); the manifest records "
         << declared
         << ". A value measured through a region that is not the recorded one is not a "
            "measurement of the recorded mechanism";
  return support::Status::error(support::diagnostic_id::kRegionInstructionsChanged, detail.str());
}

support::Status region_predicted_cycles(const SassRegion& region, std::uint64_t* out) {
  // One pass is one pass through the repeated part, not through the listing.
  // A region that holds a loop lists its setup once and its body once, and the
  // machine runs the setup once and the body as many times as the kernel
  // counted. The repeated part is read out of the listing -- the one backward
  // branch and everything from its target -- so a compiler that rotated or
  // peeled the loop moves the answer rather than leaving the old one standing.
  std::size_t first = 0;
  std::size_t last = region.instructions.size();
  std::size_t backward_branches = 0;
  for (std::size_t i = 0; i < region.instructions.size(); ++i) {
    std::uint64_t target = 0;
    if (!branch_target(region.instructions[i].text, &target)) {
      continue;
    }
    for (std::size_t j = 0; j < i; ++j) {
      if (std::strtoull(region.instructions[j].address.c_str(), nullptr, 16) == target) {
        ++backward_branches;
        first = j;
        last = i + 1;
        break;
      }
    }
  }
  if (backward_branches > 1) {
    std::ostringstream detail;
    detail << region.function << " on " << region.architecture << " holds " << backward_branches
           << " backward branches between its two clock reads, so the listing does not say what "
              "one pass through it is";
    return support::Status::error(support::diagnostic_id::kRegionNotDelimited, detail.str());
  }

  std::uint64_t total = 0;
  for (std::size_t i = first; i < last; ++i) {
    const SassInstruction& instruction = region.instructions[i];
    if (!instruction.encoded) {
      std::ostringstream detail;
      detail << region.function << " on " << region.architecture << " line " << instruction.line
             << " carries no encoding words, so its control bits cannot be read";
      return support::Status::error(support::diagnostic_id::kRegionNotDelimited, detail.str());
    }
    const trace::ControlFields fields =
        trace::decode_sm89_control(trace::control_region_of(raw_word_of(instruction)));
    trace::StaticInstruction row = trace::StaticInstruction();
    row.stall_count = fields.stall_count;
    row.yield_encoded = fields.yield_encoded;
    total += model::effective_stall(row);
  }
  *out = total;
  return support::Status::ok();
}

}  // namespace validate
}  // namespace nvarchsim
