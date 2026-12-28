#include "model/tensor_opcode.h"

#include <cstddef>
#include <vector>

namespace nvarchsim {
namespace model {
namespace {

// spec-01 section 6 owns these identifiers. They are named here for the same
// reason src/model/sm_pipes.cpp names them: the trace seam carries base_opcode
// as an integer and exposes no constants, and the producer's table lives in
// tracer/, which this layer does not depend on.
constexpr std::uint32_t kBaseOpcodeDmma = 19;
constexpr std::uint32_t kBaseOpcodeHmma = 38;
constexpr std::uint32_t kBaseOpcodeImma = 48;
constexpr std::uint32_t kBaseOpcodeLdsm = 58;
constexpr std::uint32_t kBaseOpcodeQmma = 72;

// Ordered by the enumerator, so the enumerator subscripts it.
constexpr TensorOpInfo kOpInfo[] = {
    {TensorOpcode::HmmaM16N8K16Fp32, "hmma.m16n8k16.fp32", 16, 8, 16, TensorDatatype::Fp16Bf16,
     TensorAccumulate::Fp32, 4, 2, 4},
    {TensorOpcode::HmmaM16N8K16Fp16, "hmma.m16n8k16.fp16", 16, 8, 16, TensorDatatype::Fp16Bf16,
     TensorAccumulate::Fp16, 4, 2, 2},
    {TensorOpcode::HmmaM16N8K8Fp32, "hmma.m16n8k8.fp32", 16, 8, 8, TensorDatatype::Fp16Bf16,
     TensorAccumulate::Fp32, 2, 1, 4},
    {TensorOpcode::HmmaM16N8K8Fp16, "hmma.m16n8k8.fp16", 16, 8, 8, TensorDatatype::Fp16Bf16,
     TensorAccumulate::Fp16, 2, 1, 2},
    {TensorOpcode::HmmaM16N8K8Tf32, "hmma.m16n8k8.tf32", 16, 8, 8, TensorDatatype::Tf32,
     TensorAccumulate::Fp32, 4, 2, 4},
    {TensorOpcode::ImmaM8N8K16Int32, "imma.m8n8k16.int32", 8, 8, 16, TensorDatatype::Int8,
     TensorAccumulate::Int32, 1, 1, 2},
    {TensorOpcode::ImmaM16N8K32Int32, "imma.m16n8k32.int32", 16, 8, 32, TensorDatatype::Int8,
     TensorAccumulate::Int32, 4, 2, 4},
    {TensorOpcode::QmmaM16N8K32Fp32, "qmma.m16n8k32.fp32", 16, 8, 32, TensorDatatype::Fp8,
     TensorAccumulate::Fp32, 4, 2, 4},
    {TensorOpcode::QmmaM16N8K32Fp16, "qmma.m16n8k32.fp16", 16, 8, 32, TensorDatatype::Fp8,
     TensorAccumulate::Fp16, 4, 2, 2},
};

constexpr std::size_t kOpInfoCount = sizeof(kOpInfo) / sizeof(kOpInfo[0]);

// The shape token a disassembly prints between the family and the modifiers.
// It is decimal M, N and K run together, so it is a table and not a parse: the
// digit string alone does not say where one dimension ends and the next begins.
struct ShapeToken {
  const char* text;
  std::uint32_t m;
  std::uint32_t n;
  std::uint32_t k;
};

constexpr ShapeToken kShapeTokens[] = {
    {"8816", 8, 8, 16},
    {"1688", 16, 8, 8},
    {"16816", 16, 8, 16},
    {"16832", 16, 8, 32},
};

constexpr std::size_t kShapeTokenCount = sizeof(kShapeTokens) / sizeof(kShapeTokens[0]);

std::uint32_t base_opcode_of(TensorOpcode opcode) {
  switch (opcode) {
    case TensorOpcode::HmmaM16N8K16Fp32:
    case TensorOpcode::HmmaM16N8K16Fp16:
    case TensorOpcode::HmmaM16N8K8Fp32:
    case TensorOpcode::HmmaM16N8K8Fp16:
    case TensorOpcode::HmmaM16N8K8Tf32:
      return kBaseOpcodeHmma;
    case TensorOpcode::ImmaM8N8K16Int32:
    case TensorOpcode::ImmaM16N8K32Int32:
      return kBaseOpcodeImma;
    case TensorOpcode::QmmaM16N8K32Fp32:
    case TensorOpcode::QmmaM16N8K32Fp16:
      return kBaseOpcodeQmma;
  }
  return 0;
}

std::vector<std::string> split_on_dots(const std::string& text) {
  std::vector<std::string> parts;
  std::string current;
  for (std::size_t i = 0; i < text.size(); ++i) {
    if (text[i] == '.') {
      parts.push_back(current);
      current.clear();
      continue;
    }
    current.push_back(text[i]);
  }
  parts.push_back(current);
  return parts;
}

bool ends_with_mma(const std::string& text) {
  return text.size() >= 3 && text.compare(text.size() - 3, 3, "MMA") == 0;
}

bool all_digits(const std::string& text) {
  if (text.empty()) {
    return false;
  }
  for (std::size_t i = 0; i < text.size(); ++i) {
    if (text[i] < '0' || text[i] > '9') {
      return false;
    }
  }
  return true;
}

const ShapeToken* find_shape(const std::string& text) {
  for (std::size_t i = 0; i < kShapeTokenCount; ++i) {
    if (text == kShapeTokens[i].text) {
      return &kShapeTokens[i];
    }
  }
  return nullptr;
}

bool find_opcode(const ShapeToken& shape, TensorDatatype inputs, TensorAccumulate accumulate,
                 TensorOpcode* out) {
  for (std::size_t i = 0; i < kOpInfoCount; ++i) {
    const TensorOpInfo& info = kOpInfo[i];
    if (info.m == shape.m && info.n == shape.n && info.k == shape.k && info.inputs == inputs &&
        info.accumulate == accumulate) {
      *out = info.opcode;
      return true;
    }
  }
  return false;
}

TensorDecode unsupported() {
  TensorDecode decode;
  decode.result = TensorDecodeResult::Unsupported;
  return decode;
}

// LDSM.<element bits>.<M88|MT88>.<fragments>. It reaches shared memory and its
// timing is spec-05's; what this layer states about it is that it is not an
// operation of the tensor unit, so a kernel's LDSM count is not an MMA count.
TensorDecode decode_fragment_load(const std::vector<std::string>& parts) {
  if (parts.size() < 3) {
    return unsupported();
  }
  if (!all_digits(parts[1])) {
    return unsupported();
  }
  bool transposed = false;
  if (parts[2] == "M88") {
    transposed = false;
  } else if (parts[2] == "MT88") {
    transposed = true;
  } else {
    return unsupported();
  }
  for (std::size_t i = 3; i < parts.size(); ++i) {
    if (!all_digits(parts[i])) {
      return unsupported();
    }
  }
  TensorDecode decode;
  decode.result = TensorDecodeResult::FragmentLoad;
  decode.transposed = transposed;
  return decode;
}

TensorDecode decode_hmma(const std::vector<std::string>& parts, const ShapeToken& shape) {
  TensorDatatype inputs = TensorDatatype::Fp16Bf16;
  TensorAccumulate accumulate = TensorAccumulate::Fp32;
  bool accumulate_seen = false;
  for (std::size_t i = 2; i < parts.size(); ++i) {
    const std::string& token = parts[i];
    if (token == "F32") {
      accumulate = TensorAccumulate::Fp32;
      accumulate_seen = true;
    } else if (token == "F16") {
      accumulate = TensorAccumulate::Fp16;
      accumulate_seen = true;
    } else if (token == "BF16") {
      inputs = TensorDatatype::Fp16Bf16;
    } else if (token == "TF32") {
      // No scanned image emits this string; the shape is reached from PTX by
      // the section 3 microbenchmark, which is where its measurement comes
      // from. It is decoded rather than rejected so that a scan that does
      // produce it lands on the row that was measured.
      inputs = TensorDatatype::Tf32;
    } else {
      return unsupported();
    }
  }
  if (!accumulate_seen) {
    return unsupported();
  }
  TensorDecode decode;
  if (!find_opcode(shape, inputs, accumulate, &decode.opcode)) {
    return unsupported();
  }
  decode.result = TensorDecodeResult::Mma;
  return decode;
}

TensorDecode decode_imma(const std::vector<std::string>& parts, const ShapeToken& shape) {
  // The accumulate class is not spelled: an integer MMA accumulates in S32 and
  // the encoding carries no other choice. The two type tokens are the A and B
  // operand types and SAT is the saturating destination form, which changes no
  // timing.
  bool type_seen = false;
  for (std::size_t i = 2; i < parts.size(); ++i) {
    const std::string& token = parts[i];
    if (token == "S8" || token == "U8") {
      type_seen = true;
    } else if (token == "SAT") {
      continue;
    } else {
      return unsupported();
    }
  }
  if (!type_seen) {
    return unsupported();
  }
  TensorDecode decode;
  if (!find_opcode(shape, TensorDatatype::Int8, TensorAccumulate::Int32, &decode.opcode)) {
    return unsupported();
  }
  decode.result = TensorDecodeResult::Mma;
  return decode;
}

TensorDecode decode_qmma(const std::vector<std::string>& parts, const ShapeToken& shape) {
  TensorAccumulate accumulate = TensorAccumulate::Fp32;
  bool accumulate_seen = false;
  bool type_seen = false;
  for (std::size_t i = 2; i < parts.size(); ++i) {
    const std::string& token = parts[i];
    if (token == "F32") {
      accumulate = TensorAccumulate::Fp32;
      accumulate_seen = true;
    } else if (token == "F16") {
      accumulate = TensorAccumulate::Fp16;
      accumulate_seen = true;
    } else if (token == "E4M3" || token == "E5M2") {
      // The two FP8 encodings and their mixed forms measure the same interval;
      // section 3 timed all three combinations and they agree to 0.01 cycles.
      type_seen = true;
    } else {
      return unsupported();
    }
  }
  if (!accumulate_seen || !type_seen) {
    return unsupported();
  }
  TensorDecode decode;
  if (!find_opcode(shape, TensorDatatype::Fp8, accumulate, &decode.opcode)) {
    return unsupported();
  }
  decode.result = TensorDecodeResult::Mma;
  return decode;
}

}  // namespace

const char* tensor_target_name(TensorTarget target) {
  switch (target) {
    case TensorTarget::Sm80:
      return "sm80";
    case TensorTarget::Sm89:
      return "sm89";
    case TensorTarget::Sm120:
      return "sm120";
  }
  return "sm89";
}

bool tensor_target_implements(TensorTarget target, TensorOpcode opcode) {
  if (target == TensorTarget::Sm120) {
    return false;
  }
  if (target == TensorTarget::Sm80) {
    return tensor_op_info(opcode).inputs != TensorDatatype::Fp8;
  }
  return true;
}

const TensorOpInfo& tensor_op_info(TensorOpcode opcode) {
  const std::size_t index = static_cast<std::size_t>(opcode);
  return kOpInfo[index < kOpInfoCount ? index : 0];
}

std::uint32_t tensor_operations(TensorOpcode opcode) {
  const TensorOpInfo& info = tensor_op_info(opcode);
  return 2u * info.m * info.n * info.k;
}

std::uint32_t tensor_source_regs(TensorOpcode opcode) {
  const TensorOpInfo& info = tensor_op_info(opcode);
  return static_cast<std::uint32_t>(info.a_regs) + static_cast<std::uint32_t>(info.b_regs);
}

const char* tensor_datatype_name(TensorDatatype datatype) {
  switch (datatype) {
    case TensorDatatype::Fp16Bf16:
      return "fp16_bf16";
    case TensorDatatype::Tf32:
      return "tf32";
    case TensorDatatype::Fp8:
      return "fp8";
    case TensorDatatype::Int8:
      return "int8";
  }
  return "fp16_bf16";
}

const char* tensor_accumulate_name(TensorAccumulate accumulate) {
  switch (accumulate) {
    case TensorAccumulate::Fp32:
      return "fp32";
    case TensorAccumulate::Fp16:
      return "fp16";
    case TensorAccumulate::Int32:
      return "int32";
  }
  return "fp32";
}

const char* tensor_opcode_name(TensorOpcode opcode) { return tensor_op_info(opcode).name; }

const char* tensor_decode_result_name(TensorDecodeResult result) {
  switch (result) {
    case TensorDecodeResult::Mma:
      return "mma";
    case TensorDecodeResult::FragmentLoad:
      return "fragment_load";
    case TensorDecodeResult::NotTensor:
      return "not_tensor";
    case TensorDecodeResult::Unsupported:
      return "unsupported";
  }
  return "not_tensor";
}

TensorDecode decode_tensor_opcode(const std::string& text) {
  const std::vector<std::string> parts = split_on_dots(text);
  const std::string& family = parts[0];

  if (family == "LDSM") {
    return decode_fragment_load(parts);
  }
  if (!ends_with_mma(family)) {
    TensorDecode decode;
    decode.result = TensorDecodeResult::NotTensor;
    return decode;
  }
  // Everything from here is an instruction of the matrix unit. A form outside
  // the measured taxonomy is Unsupported and never falls back to NotTensor:
  // treating an unmodelled MMA as some other pipe's work would put it on the
  // wrong unit as well as give it the wrong interval.
  if (parts.size() < 2) {
    return unsupported();
  }
  const ShapeToken* shape = find_shape(parts[1]);
  if (shape == nullptr) {
    return unsupported();
  }
  if (family == "HMMA") {
    return decode_hmma(parts, *shape);
  }
  if (family == "IMMA") {
    return decode_imma(parts, *shape);
  }
  if (family == "QMMA") {
    return decode_qmma(parts, *shape);
  }
  return unsupported();
}

TensorDecodeResult classify_tensor_row(const trace::StaticInstruction& row, TensorOpcode* out) {
  if (row.base_opcode == kBaseOpcodeLdsm) {
    return TensorDecodeResult::FragmentLoad;
  }
  if (row.base_opcode == kBaseOpcodeDmma) {
    return TensorDecodeResult::Unsupported;
  }
  if (row.base_opcode != kBaseOpcodeHmma && row.base_opcode != kBaseOpcodeImma &&
      row.base_opcode != kBaseOpcodeQmma) {
    return TensorDecodeResult::NotTensor;
  }
  if (row.src_count < 3) {
    return TensorDecodeResult::Unsupported;
  }
  for (std::uint8_t i = 0; i < 3; ++i) {
    if (row.src[i].kind != trace::OperandKind::Reg) {
      return TensorDecodeResult::Unsupported;
    }
  }
  for (std::size_t i = 0; i < kOpInfoCount; ++i) {
    const TensorOpInfo& info = kOpInfo[i];
    if (base_opcode_of(info.opcode) != row.base_opcode) {
      continue;
    }
    if (info.a_regs != row.src[0].width_regs || info.b_regs != row.src[1].width_regs ||
        info.c_regs != row.src[2].width_regs) {
      continue;
    }
    if (out != nullptr) {
      *out = info.opcode;
    }
    return TensorDecodeResult::Mma;
  }
  return TensorDecodeResult::Unsupported;
}

}  // namespace model
}  // namespace nvarchsim
