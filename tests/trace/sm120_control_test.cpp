#include <cstdint>
#include <cstring>
#include <string>

#include "check.h"
#include "trace/sm120_control.h"
#include "trace/target.h"

namespace {

using nvarchsim::test::Failures;
using nvarchsim::trace::ControlFields;
using nvarchsim::trace::RawWord;

RawWord word_of(std::uint64_t low, std::uint64_t high) {
  RawWord word = {};
  for (unsigned i = 0; i < 8; ++i) {
    word.byte[i] = static_cast<std::uint8_t>((low >> (8 * i)) & 0xFFu);
    word.byte[8 + i] = static_cast<std::uint8_t>((high >> (8 * i)) & 0xFFu);
  }
  return word;
}

void check_cuda_13_3_cubin(Failures& failures) {
  struct Row {
    const char* opcode;
    std::uint64_t low;
    std::uint64_t high;
    std::uint8_t stall;
    std::uint8_t yield;
    std::uint8_t write_barrier;
    std::uint8_t read_barrier;
    std::uint8_t wait_mask;
  };
  // nvdisasm 13.3 --print-instruction-encoding over an sm_120 cubin compiled
  // on RTX 5090. The raw words are evidence inputs, not composed by this test.
  const Row rows[] = {
      {"LDC", 0x0000df00ff017b82ull, 0x000fe20000000800ull, 1, 1, 7, 7, 0},
      {"LDCU", 0x00006b00ff0477acull, 0x000e2e0008000a00ull, 7, 1, 0, 7, 0},
      {"LDC.64", 0x0000e000ff027b82ull, 0x000e220000000a00ull, 1, 1, 0, 7, 0},
      {"HFMA2", 0x00000001ff057431ull, 0x000fca00000001ffull, 5, 0, 7, 7, 0},
      {"STG", 0x0000000502007986ull, 0x001fe2000c101904ull, 1, 1, 7, 7, 1},
      {"EXIT", 0x000000000000794dull, 0x000fea0003800000ull, 5, 1, 7, 7, 0},
      {"BRA", 0xfffffffc00fc7947ull, 0x000fc0000383ffffull, 0, 0, 7, 7, 0},
      {"NOP", 0x0000000000007918ull, 0x000fc00000000000ull, 0, 0, 7, 7, 0},
  };
  for (const Row& row : rows) {
    const RawWord word = word_of(row.low, row.high);
    const std::uint32_t region = nvarchsim::trace::sm120_control_region_of(word);
    const ControlFields decoded = nvarchsim::trace::decode_sm120_control(region);
    const bool agrees = decoded.stall_count == row.stall &&
                        decoded.yield_encoded == row.yield &&
                        decoded.write_barrier == row.write_barrier &&
                        decoded.read_barrier == row.read_barrier &&
                        decoded.wait_mask == row.wait_mask &&
                        decoded.reuse_mask == 0;
    NVARCHSIM_CHECK_MSG(failures, agrees, std::string(row.opcode) + " control mismatch");
    NVARCHSIM_CHECK(failures,
                    nvarchsim::trace::encode_sm120_control(decoded) == region);
    NVARCHSIM_CHECK(failures,
                    nvarchsim::trace::sm120_control_reserved_of(word) == 0);
  }
}

void check_registry(Failures& failures) {
  const nvarchsim::trace::TraceTargetDescriptor* by_id =
      nvarchsim::trace::trace_target_by_id(nvarchsim::trace::kTargetSm120);
  const nvarchsim::trace::TraceTargetDescriptor* by_sm =
      nvarchsim::trace::trace_target_by_sm_version(120);
  NVARCHSIM_CHECK(failures, by_id != nullptr && by_id == by_sm);
  if (by_id != nullptr) {
    NVARCHSIM_CHECK(failures, by_id->sm_version == 120);
    NVARCHSIM_CHECK(failures, std::string(by_id->name) == "sm_120");
    NVARCHSIM_CHECK(failures,
                    by_id->control_encoding ==
                        nvarchsim::trace::ControlEncoding::Blackwell);
  }
  NVARCHSIM_CHECK(failures,
                  nvarchsim::trace::has_control_decoder(
                      nvarchsim::trace::kTargetSm120));
  NVARCHSIM_CHECK(failures,
                  nvarchsim::trace::trace_target_by_id(5) == nullptr);
}

}  // namespace

int main() {
  Failures failures;
  check_cuda_13_3_cubin(failures);
  check_registry(failures);
  return failures.report("trace-sm120-control");
}
