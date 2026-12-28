// The tensor opcode taxonomy, against the two shipped disassembly censuses.
//
// spec-06 sections 2 and 4. What is checked is the property the taxonomy exists
// to hold: every matrix-unit instruction a real image contains is identified as
// the shape and accumulate class its own name states, and an instruction
// outside the measured set is reported as outside it rather than given some
// other shape's identity. The shapes differ by a factor of eight in throughput,
// so a misassignment is invisible in every output except a timing residual.
//
// The subject is the shipped fixture and not a copy of its rows. The strings
// come from cuobjdump over a shipped cuBLASLt, and the identity each one must
// decode to is derived from the string itself -- the shape token is compared
// against the decimal M, N and K of the decoded row -- so this file states no
// second copy of the table it is checking.

#include <cstdio>
#include <string>
#include <vector>

#include "check.h"
#include "model/sm_pipes.h"
#include "model/tensor_opcode.h"
#include "tensor_test_support.h"

namespace {

using nvarchsim::model::ExecPipe;
using nvarchsim::model::TensorAccumulate;
using nvarchsim::model::TensorDatatype;
using nvarchsim::model::TensorDecode;
using nvarchsim::model::TensorDecodeResult;
using nvarchsim::model::TensorOpcode;
using nvarchsim::model::TensorOpInfo;
using nvarchsim::model::TensorTarget;
using nvarchsim::model::classify_tensor_row;
using nvarchsim::model::decode_tensor_opcode;
using nvarchsim::model::kTensorOpcodeCount;
using nvarchsim::model::pipe_of;
using nvarchsim::model::tensor_op_info;
using nvarchsim::model::tensor_opcode_name;
using nvarchsim::model::tensor_target_implements;
using nvarchsim::model_test::ProbeOpcodeCount;
using nvarchsim::model_test::kProbeBaseOpcodeDmma;
using nvarchsim::model_test::kProbeBaseOpcodeHmma;
using nvarchsim::model_test::kProbeBaseOpcodeImma;
using nvarchsim::model_test::kProbeBaseOpcodeLdsm;
using nvarchsim::model_test::kProbeBaseOpcodeQmma;
using nvarchsim::model_test::mma_row;
using nvarchsim::model_test::read_probe_opcode_counts;
using nvarchsim::test::Failures;
using nvarchsim::trace::OperandKind;
using nvarchsim::trace::StaticInstruction;

bool has_token(const std::string& text, const char* token) {
  std::size_t at = 0;
  while (at <= text.size()) {
    const std::size_t dot = text.find('.', at);
    const std::size_t end = dot == std::string::npos ? text.size() : dot;
    if (text.compare(at, end - at, token) == 0) {
      return true;
    }
    if (dot == std::string::npos) {
      break;
    }
    at = dot + 1;
  }
  return false;
}

std::string family_of(const std::string& text) {
  const std::size_t dot = text.find('.');
  return dot == std::string::npos ? text : text.substr(0, dot);
}

// The decimal shape token a disassembly prints, rebuilt from the identity the
// decoder produced. This is the inverse of the decode and not a second table.
std::string shape_token_of(const TensorOpInfo& info) {
  return std::to_string(info.m) + std::to_string(info.n) + std::to_string(info.k);
}

// Every string in the census, checked against what its own name says.
void check_census(Failures& failures, const std::string& path) {
  std::vector<ProbeOpcodeCount> rows;
  if (!read_probe_opcode_counts(path, &rows)) {
    failures.record(__FILE__, __LINE__, "read_probe_opcode_counts", path);
    return;
  }
  NVARCHSIM_CHECK_MSG(failures, !rows.empty(), path);

  for (std::size_t i = 0; i < rows.size(); ++i) {
    const std::string& text = rows[i].opcode;
    const TensorDecode decode = decode_tensor_opcode(text);
    const std::string family = family_of(text);

    if (family == "LDSM") {
      NVARCHSIM_CHECK_MSG(failures, decode.result == TensorDecodeResult::FragmentLoad, text);
      // The transposed form is a different shared-memory access pattern and the
      // same non-operation of the matrix unit. Losing the distinction would
      // make an LDSM census unable to say which one a kernel uses.
      NVARCHSIM_CHECK_MSG(failures, decode.transposed == has_token(text, "MT88"), text);
      continue;
    }

    NVARCHSIM_CHECK_MSG(failures, decode.result == TensorDecodeResult::Mma, text);
    if (decode.result != TensorDecodeResult::Mma) {
      continue;
    }
    const TensorOpInfo& info = tensor_op_info(decode.opcode);

    // The shape the name states is the shape the identity carries.
    NVARCHSIM_CHECK_MSG(failures, has_token(text, shape_token_of(info).c_str()),
                        text + " decoded as " + tensor_opcode_name(decode.opcode));

    // The accumulate class, which is the axis Ada halves the rate on and the
    // one a name is most easily read past.
    if (family == "IMMA") {
      NVARCHSIM_CHECK_MSG(failures, info.accumulate == TensorAccumulate::Int32, text);
      NVARCHSIM_CHECK_MSG(failures, info.inputs == TensorDatatype::Int8, text);
    } else if (has_token(text, "F32")) {
      NVARCHSIM_CHECK_MSG(failures, info.accumulate == TensorAccumulate::Fp32, text);
    } else if (has_token(text, "F16")) {
      NVARCHSIM_CHECK_MSG(failures, info.accumulate == TensorAccumulate::Fp16, text);
    } else {
      failures.record(__FILE__, __LINE__, "census row states no accumulate class", text);
    }

    if (family == "QMMA") {
      NVARCHSIM_CHECK_MSG(failures, info.inputs == TensorDatatype::Fp8, text);
      NVARCHSIM_CHECK_MSG(failures, has_token(text, "E4M3") || has_token(text, "E5M2"), text);
    }
    if (family == "HMMA") {
      const bool tf32 = has_token(text, "TF32");
      NVARCHSIM_CHECK_MSG(
          failures,
          info.inputs == (tf32 ? TensorDatatype::Tf32 : TensorDatatype::Fp16Bf16), text);
    }
  }
}

// One canonical string per enumerator, so an identity that no string reaches is
// a failure here rather than a row of the rate table that never fires.
void check_every_identity_is_reachable(Failures& failures) {
  struct Canonical {
    const char* text;
    TensorOpcode opcode;
  };
  const Canonical canonical[] = {
      {"HMMA.16816.F32", TensorOpcode::HmmaM16N8K16Fp32},
      {"HMMA.16816.F32.BF16", TensorOpcode::HmmaM16N8K16Fp32},
      {"HMMA.16816.F16", TensorOpcode::HmmaM16N8K16Fp16},
      {"HMMA.1688.F32", TensorOpcode::HmmaM16N8K8Fp32},
      {"HMMA.1688.F32.BF16", TensorOpcode::HmmaM16N8K8Fp32},
      {"HMMA.1688.F16", TensorOpcode::HmmaM16N8K8Fp16},
      {"HMMA.1688.F32.TF32", TensorOpcode::HmmaM16N8K8Tf32},
      {"IMMA.8816.S8.S8.SAT", TensorOpcode::ImmaM8N8K16Int32},
      {"IMMA.16832.S8.S8.SAT", TensorOpcode::ImmaM16N8K32Int32},
      {"QMMA.16832.F32.E4M3.E4M3", TensorOpcode::QmmaM16N8K32Fp32},
      {"QMMA.16832.F32.E5M2.E4M3", TensorOpcode::QmmaM16N8K32Fp32},
      {"QMMA.16832.F16.E4M3", TensorOpcode::QmmaM16N8K32Fp16},
  };
  const std::size_t count = sizeof(canonical) / sizeof(canonical[0]);

  bool reached[kTensorOpcodeCount];
  for (std::uint8_t i = 0; i < kTensorOpcodeCount; ++i) {
    reached[i] = false;
  }
  for (std::size_t i = 0; i < count; ++i) {
    const TensorDecode decode = decode_tensor_opcode(canonical[i].text);
    NVARCHSIM_CHECK_MSG(failures, decode.result == TensorDecodeResult::Mma, canonical[i].text);
    NVARCHSIM_CHECK_MSG(failures, decode.opcode == canonical[i].opcode, canonical[i].text);
    if (decode.result == TensorDecodeResult::Mma) {
      reached[static_cast<std::uint8_t>(decode.opcode)] = true;
    }
  }
  for (std::uint8_t i = 0; i < kTensorOpcodeCount; ++i) {
    NVARCHSIM_CHECK_MSG(failures, reached[i],
                        std::string("no string decodes to ") +
                            tensor_opcode_name(static_cast<TensorOpcode>(i)));
  }
}

// The three failing outcomes are distinct, and the distinction is the point: an
// unmodelled MMA must never be reported as another pipe's instruction, because
// that would put it on the wrong unit as well as give it the wrong interval.
void check_rejections(Failures& failures) {
  struct Case {
    const char* text;
    TensorDecodeResult expected;
  };
  const Case cases[] = {
      // Matrix-unit instructions this project has not measured.
      {"DMMA.884", TensorDecodeResult::Unsupported},
      {"BMMA.88128.AND.POPC", TensorDecodeResult::Unsupported},
      {"HMMA.16832.F32", TensorDecodeResult::Unsupported},   // shape the family does not have
      {"HMMA.884.F32", TensorDecodeResult::Unsupported},     // shape token outside the set
      {"HMMA.16816", TensorDecodeResult::Unsupported},       // no accumulate class stated
      {"HMMA.16816.F64", TensorDecodeResult::Unsupported},   // modifier outside the set
      {"IMMA.16832.S4.S4", TensorDecodeResult::Unsupported}, // sub-byte, not measured
      {"QMMA.16832.E4M3.E4M3", TensorDecodeResult::Unsupported},  // no accumulate class
      {"HMMA", TensorDecodeResult::Unsupported},
      {"LDSM.16.X88.4", TensorDecodeResult::Unsupported},

      // Instructions of other pipes. These are not this layer's business and
      // must not be reported as tensor work of any kind.
      {"IADD3", TensorDecodeResult::NotTensor},
      {"FFMA", TensorDecodeResult::NotTensor},
      {"LDS.128", TensorDecodeResult::NotTensor},
      {"LDGSTS.E.BYPASS.LTC128B.128", TensorDecodeResult::NotTensor},
      {"", TensorDecodeResult::NotTensor},

      {"LDSM.16.M88.4", TensorDecodeResult::FragmentLoad},
      {"LDSM.16.MT88.4", TensorDecodeResult::FragmentLoad},
  };
  const std::size_t count = sizeof(cases) / sizeof(cases[0]);

  for (std::size_t i = 0; i < count; ++i) {
    const TensorDecode decode = decode_tensor_opcode(cases[i].text);
    NVARCHSIM_CHECK_MSG(failures, decode.result == cases[i].expected,
                        std::string(cases[i].text) + " decoded as " +
                            nvarchsim::model::tensor_decode_result_name(decode.result));
  }
}

// The run-time path. The trace carries the short opcode with no modifiers, so
// the shape and the accumulate class are recovered from the operand group
// widths, and this is where that recovery is checked.
void check_row_classification(Failures& failures) {
  for (std::uint8_t i = 0; i < kTensorOpcodeCount; ++i) {
    const TensorOpcode opcode = static_cast<TensorOpcode>(i);
    const TensorOpInfo& info = tensor_op_info(opcode);
    std::uint32_t base = kProbeBaseOpcodeHmma;
    if (info.inputs == TensorDatatype::Int8) {
      base = kProbeBaseOpcodeImma;
    } else if (info.inputs == TensorDatatype::Fp8) {
      base = kProbeBaseOpcodeQmma;
    }
    const StaticInstruction row = mma_row(opcode, base, 8, 100, 106, 8);

    TensorOpcode got = TensorOpcode::HmmaM16N8K16Fp32;
    const TensorDecodeResult result = classify_tensor_row(row, &got);
    NVARCHSIM_CHECK_MSG(failures, result == TensorDecodeResult::Mma, tensor_opcode_name(opcode));

    // TF32 m16n8k8 presents the same family and the same 4, 2, 4 widths as FP16
    // m16n8k16 and is reported as the latter. The two agree in interval and in
    // fixed latency on both measured parts, so nothing downstream differs. This
    // is asserted rather than left in a comment: a part on which they diverge
    // needs the trace to carry the modifier, and this check is what says so.
    const TensorOpcode expected =
        opcode == TensorOpcode::HmmaM16N8K8Tf32 ? TensorOpcode::HmmaM16N8K16Fp32 : opcode;
    NVARCHSIM_CHECK_MSG(failures, got == expected,
                        std::string(tensor_opcode_name(opcode)) + " classified as " +
                            tensor_opcode_name(got));

    // The taxonomy's copy of spec-01 section 6's identifiers against the SM
    // layer's copy. Two plans wrote them independently and a divergence would
    // route an MMA to the integer pipe at the integer pipe's interval.
    NVARCHSIM_CHECK_MSG(failures, pipe_of(row) == ExecPipe::Tensor, tensor_opcode_name(opcode));
  }

  // A width triple the taxonomy has no identity for. It is a matrix-unit row,
  // so it is Unsupported and never NotTensor.
  StaticInstruction odd = mma_row(TensorOpcode::HmmaM16N8K16Fp32, kProbeBaseOpcodeHmma,
                                         8, 100, 106, 8);
  odd.src[1].width_regs = 3;
  NVARCHSIM_CHECK(failures, classify_tensor_row(odd, nullptr) == TensorDecodeResult::Unsupported);

  // An MMA whose B operand is an immediate cannot be identified by width and is
  // not approximated by the nearest shape.
  StaticInstruction not_reg = mma_row(TensorOpcode::HmmaM16N8K16Fp32, kProbeBaseOpcodeHmma,
                                             8, 100, 106, 8);
  not_reg.src[1].kind = OperandKind::Immediate;
  NVARCHSIM_CHECK(failures,
                  classify_tensor_row(not_reg, nullptr) == TensorDecodeResult::Unsupported);

  StaticInstruction truncated = mma_row(TensorOpcode::HmmaM16N8K16Fp32,
                                               kProbeBaseOpcodeHmma, 8, 100, 106, 8);
  truncated.src_count = 2;
  NVARCHSIM_CHECK(failures,
                  classify_tensor_row(truncated, nullptr) == TensorDecodeResult::Unsupported);

  StaticInstruction dmma = mma_row(TensorOpcode::HmmaM16N8K16Fp32, kProbeBaseOpcodeDmma,
                                          8, 100, 106, 8);
  NVARCHSIM_CHECK(failures, classify_tensor_row(dmma, nullptr) == TensorDecodeResult::Unsupported);
  NVARCHSIM_CHECK(failures, pipe_of(dmma) == ExecPipe::Tensor);

  StaticInstruction ldsm = mma_row(TensorOpcode::HmmaM16N8K16Fp32, kProbeBaseOpcodeLdsm,
                                          8, 100, 106, 8);
  NVARCHSIM_CHECK(failures, classify_tensor_row(ldsm, nullptr) == TensorDecodeResult::FragmentLoad);

  StaticInstruction iadd3 = mma_row(TensorOpcode::HmmaM16N8K16Fp32, 45, 8, 100, 106, 8);
  NVARCHSIM_CHECK(failures, classify_tensor_row(iadd3, nullptr) == TensorDecodeResult::NotTensor);
}

// Which measured forms a target model implements. sm_120 is registered but
// implements none until its Blackwell tensor taxonomy and rates are measured.
void check_target_coverage(Failures& failures) {
  for (std::uint8_t i = 0; i < kTensorOpcodeCount; ++i) {
    const TensorOpcode opcode = static_cast<TensorOpcode>(i);
    const bool fp8 = tensor_op_info(opcode).inputs == TensorDatatype::Fp8;
    NVARCHSIM_CHECK_MSG(failures, tensor_target_implements(TensorTarget::Sm89, opcode),
                        tensor_opcode_name(opcode));
    NVARCHSIM_CHECK_MSG(failures,
                        tensor_target_implements(TensorTarget::Sm80, opcode) == !fp8,
                        tensor_opcode_name(opcode));
    NVARCHSIM_CHECK_MSG(failures,
                        !tensor_target_implements(TensorTarget::Sm120, opcode),
                        tensor_opcode_name(opcode));
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: %s <tests/fixtures/probe>\n", argv[0]);
    return 2;
  }
  const std::string fixtures(argv[1]);

  Failures failures;
  check_census(failures, fixtures + "/mma_cublas80.txt");
  check_census(failures, fixtures + "/mma_cublas89.txt");
  check_every_identity_is_reachable(failures);
  check_rejections(failures);
  check_row_classification(failures);
  check_target_coverage(failures);
  return failures.report("model-tensor-taxonomy");
}
