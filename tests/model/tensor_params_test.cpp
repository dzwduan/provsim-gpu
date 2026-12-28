// The shipped tensor rates against the twenty-one measurements they replace.
//
// spec-06 section 5. The model ships six rates per part and one floor, and
// derives every interval from them. This file is the check that the derivation
// reproduces what the silicon did: for each of the twenty-one rows of
// docs/evidence/evidence-mma-measured.md sections 2 and 3, the whole-cycle
// interval the shipped configuration produces is the floor of the measured
// interval, and the dependent-chain latency is the floor of the measured
// latency once the one documented and unmodelled residual is removed.
//
// The measurements are transcribed here and are not loaded from the
// configuration, which contains none of them. That is the point of the
// arrangement: a model configured from its own validation data validates
// nothing, and the rate rule is falsifiable only against numbers it did not
// come from.
//
// The rejection cases at the end are the other half of AC-3. A rate that does
// not divide the shape's operation count exactly is refused rather than
// rounded, and a shape whose source register count has no latency row is named
// rather than given the nearest one.

#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "check.h"
#include "model/tensor_opcode.h"
#include "model/tensor_params.h"
#include "support/config_tree.h"
#include "support/diagnostic.h"
#include "support/status.h"
#include "tensor_test_support.h"

namespace {

using nvarchsim::model::TensorAccumulate;
using nvarchsim::model::TensorDatatype;
using nvarchsim::model::TensorDecode;
using nvarchsim::model::TensorDecodeResult;
using nvarchsim::model::TensorOpcode;
using nvarchsim::model::TensorPipeParams;
using nvarchsim::model::TensorTarget;
using nvarchsim::model::decode_tensor_opcode;
using nvarchsim::model::kTensorOpcodeCount;
using nvarchsim::model::kTensorSubCoresPerSm;
using nvarchsim::model::parse_tensor_target;
using nvarchsim::model::tensor_op_info;
using nvarchsim::model::tensor_opcode_name;
using nvarchsim::model::tensor_operations;
using nvarchsim::model::tensor_target_implements;
using nvarchsim::model::tensor_target_name;
using nvarchsim::support::ConfigTree;
using nvarchsim::support::Status;
using nvarchsim::model_test::compose_tensor_config;
using nvarchsim::test::Failures;

typedef std::vector<std::pair<std::string, std::string> > KeyValues;

bool identifier_is(const Status& status, const char* expected) {
  return !status.is_ok() && std::string(status.identifier()) == std::string(expected);
}

// The shipped file plus the one selection it deliberately does not carry.
Status build_params(const std::string& shipped, const std::string& scratch, const std::string& name,
                    TensorTarget target, const std::vector<std::string>& dropped,
                    const KeyValues& stated, std::unique_ptr<TensorPipeParams>* out) {
  ConfigTree tree;
  const Status loaded =
      compose_tensor_config(shipped, scratch, name, dropped, stated, &tree);
  if (!loaded.is_ok()) {
    return loaded;
  }
  return TensorPipeParams::build(tree, target, out);
}

// docs/evidence/evidence-mma-measured.md sections 2 and 3, in milli-cycles.
//
// latency_residual_milli is the part of the measured latency this model does
// not claim to explain. It is non-zero once, for HMMA.1688.F32 on sm_89, which
// reads three source registers and therefore has a base of 17 and measures
// 18.34. The residual is carried here rather than absorbed into a constant,
// because the same adjustment would move the eight rows that already agree.
struct Measured {
  TensorTarget target;
  const char* opcode;  // as the disassembly prints it; decoded, not tabulated
  std::uint32_t interval_milli;
  std::uint32_t latency_milli;
  std::uint32_t latency_residual_milli;
};

const Measured kMeasured[] = {
    // A800, A100 silicon, 108 SM at 1.41 GHz.
    {TensorTarget::Sm80, "HMMA.16816.F32", 8050, 24040, 0},
    {TensorTarget::Sm80, "HMMA.16816.F32.BF16", 8050, 24040, 0},
    {TensorTarget::Sm80, "HMMA.16816.F16", 8030, 24020, 0},
    {TensorTarget::Sm80, "HMMA.1688.F32", 4070, 17010, 0},
    {TensorTarget::Sm80, "HMMA.1688.F32.BF16", 4070, 17010, 0},
    {TensorTarget::Sm80, "HMMA.1688.F16", 4060, 17010, 0},
    {TensorTarget::Sm80, "IMMA.16832.S8.S8", 8060, 24050, 0},
    {TensorTarget::Sm80, "IMMA.8816.S8.S8", 4080, 14020, 0},
    {TensorTarget::Sm80, "HMMA.1688.F32.TF32", 8050, 24040, 0},

    // 4090 D, 114 SM at 2.52 GHz.
    {TensorTarget::Sm89, "HMMA.16816.F32", 32020, 32910, 0},
    {TensorTarget::Sm89, "HMMA.16816.F32.BF16", 32020, 32910, 0},
    {TensorTarget::Sm89, "HMMA.16816.F16", 16000, 24030, 0},
    {TensorTarget::Sm89, "HMMA.1688.F32", 16020, 18340, 1340},
    {TensorTarget::Sm89, "HMMA.1688.F32.BF16", 16020, 18340, 1340},
    {TensorTarget::Sm89, "HMMA.1688.F16", 8020, 17020, 0},
    {TensorTarget::Sm89, "IMMA.16832.S8.S8", 16030, 24030, 0},
    {TensorTarget::Sm89, "IMMA.8816.S8.S8", 4080, 14030, 0},
    {TensorTarget::Sm89, "HMMA.1688.F32.TF32", 32020, 32910, 0},
    {TensorTarget::Sm89, "QMMA.16832.F32.E4M3.E4M3", 32020, 32910, 0},
    {TensorTarget::Sm89, "QMMA.16832.F32.E5M2.E4M3", 32020, 32910, 0},
    {TensorTarget::Sm89, "QMMA.16832.F16.E4M3", 16990, 24030, 0},
};

const std::size_t kMeasuredCount = sizeof(kMeasured) / sizeof(kMeasured[0]);

std::string milli(std::uint32_t value) {
  const std::uint32_t whole = value / 1000;
  const std::uint32_t fraction = value % 1000;
  std::string text = std::to_string(whole) + ".";
  if (fraction < 100) {
    text += "0";
  }
  if (fraction < 10) {
    text += "0";
  }
  return text + std::to_string(fraction);
}

void check_measured_table(Failures& failures, const TensorPipeParams& sm80,
                          const TensorPipeParams& sm89) {
  // Nine shapes on one part and twelve on the other. A table shorter than this
  // is not the evidence it claims to be.
  NVARCHSIM_CHECK(failures, kMeasuredCount == 21u);

  for (std::size_t i = 0; i < kMeasuredCount; ++i) {
    const Measured& row = kMeasured[i];
    const TensorPipeParams& params = row.target == TensorTarget::Sm80 ? sm80 : sm89;
    const std::string where =
        std::string(tensor_target_name(row.target)) + " " + row.opcode;

    const TensorDecode decode = decode_tensor_opcode(row.opcode);
    NVARCHSIM_CHECK_MSG(failures, decode.result == TensorDecodeResult::Mma, where);
    if (decode.result != TensorDecodeResult::Mma) {
      continue;
    }
    NVARCHSIM_CHECK_MSG(failures, params.implements(decode.opcode), where);
    if (!params.implements(decode.opcode)) {
      continue;
    }

    // The model's interval is the whole-cycle floor of the measurement. Every
    // measured interval sits between 0.00 and 0.08 above it except
    // QMMA.16832.F16 at 16.99, whose extra cycle the evidence attributes to a
    // bank conflict in the benchmark's own register allocation.
    const std::uint64_t interval = params.interval(decode.opcode);
    NVARCHSIM_CHECK_MSG(failures,
                        interval * 1000 <= row.interval_milli &&
                            row.interval_milli < (interval + 1) * 1000,
                        where + ": model interval " + std::to_string(interval) + ", measured " +
                            milli(row.interval_milli));

    // The dependent chain runs at the larger of the fixed latency and the
    // interval, which is what makes the sm_89 HMMA.16816.F32 chain 32 and not
    // its 24-cycle base.
    const std::uint64_t chain = params.chain_latency(decode.opcode);
    const std::uint32_t explained = row.latency_milli - row.latency_residual_milli;
    NVARCHSIM_CHECK_MSG(failures,
                        chain * 1000 <= explained && explained < (chain + 1) * 1000,
                        where + ": model chain " + std::to_string(chain) + ", measured " +
                            milli(row.latency_milli) + ", unexplained residual " +
                            milli(row.latency_residual_milli));
    NVARCHSIM_CHECK_MSG(failures, chain >= params.base_latency(decode.opcode), where);
    NVARCHSIM_CHECK_MSG(failures, chain >= interval, where);
  }
}

// Every interval the model can produce, not only the twenty-one that were
// measured, follows the rule. This is what the shipped file states and it is
// checkable from the exposed rate: if any interval were a tabulated constant
// rather than a quotient, it would disagree here.
void check_rate_rule(Failures& failures, const TensorPipeParams& params) {
  const std::uint32_t configured_floor = params.interval_floor();
  NVARCHSIM_CHECK(failures, configured_floor != 0);

  std::uint32_t bound_by_floor = 0;
  for (std::uint8_t i = 0; i < kTensorOpcodeCount; ++i) {
    const TensorOpcode opcode = static_cast<TensorOpcode>(i);
    if (!params.implements(opcode)) {
      NVARCHSIM_CHECK_MSG(failures, !tensor_target_implements(params.target(), opcode),
                          tensor_opcode_name(opcode));
      continue;
    }
    const nvarchsim::model::TensorOpInfo& info = tensor_op_info(opcode);
    const std::uint32_t rate = params.rate_per_clk_per_sm(info.inputs, info.accumulate);
    NVARCHSIM_CHECK_MSG(failures, rate != 0, tensor_opcode_name(opcode));
    if (rate == 0) {
      continue;
    }
    const std::uint32_t work = kTensorSubCoresPerSm * tensor_operations(opcode);
    NVARCHSIM_CHECK_MSG(failures, work % rate == 0, tensor_opcode_name(opcode));
    const std::uint32_t derived = work / rate;
    if (derived < configured_floor) {
      bound_by_floor += 1;
    }
    NVARCHSIM_CHECK_MSG(failures,
                        params.interval(opcode) == (derived < configured_floor ? configured_floor : derived),
                        std::string(tensor_opcode_name(opcode)) + ": interval " +
                            std::to_string(params.interval(opcode)) + ", rate " +
                            std::to_string(rate));
  }

  // The floor rests on one shape per part and on nothing else. sm_80's
  // IMMA.8816.S8 would reach the INT8 rate at an interval of 2 and measures
  // 4.08; on sm_89 the same shape's quotient is already 4 and the floor changes
  // nothing. A part on which the floor lifted a second shape would be a part
  // whose issue path needs measuring, and this is where that shows up.
  const std::uint32_t expected_bound = params.target() == TensorTarget::Sm80 ? 1u : 0u;
  NVARCHSIM_CHECK_MSG(failures, bound_by_floor == expected_bound,
                      std::string(tensor_target_name(params.target())) + ": " +
                          std::to_string(bound_by_floor) + " shapes lifted by the floor");
}

// The vendor's published dense throughput, from the same six numbers. Each
// figure is the rate times the SM count times the boost clock, and the check is
// arranged so that an edit to any rate in the shipped file lands here.
void check_published_rates(Failures& failures, const TensorPipeParams& sm80,
                           const TensorPipeParams& sm89) {
  struct Published {
    TensorTarget target;
    TensorDatatype datatype;
    TensorAccumulate accumulate;
    std::uint64_t mflops;  // dense FLOP/s or OP/s in units of 1e6
    const char* what;
  };
  // sm_80 is the A100 80 GB, 108 SM at 1.41 GHz, which is the part measured.
  // sm_89 is the 128-SM RTX 4090, which is the part the vendor publishes for;
  // the 4090 D measured has 114 SM at the same clock and the same per-SM rate,
  // so the rate is what crosses between them and the SM count is not.
  const Published published[] = {
      {TensorTarget::Sm80, TensorDatatype::Fp16Bf16, TensorAccumulate::Fp32, 312000000,
       "A100 312 TFLOPS FP16"},
      {TensorTarget::Sm80, TensorDatatype::Fp16Bf16, TensorAccumulate::Fp16, 312000000,
       "A100 312 TFLOPS FP16"},
      {TensorTarget::Sm80, TensorDatatype::Tf32, TensorAccumulate::Fp32, 156000000,
       "A100 156 TFLOPS TF32"},
      {TensorTarget::Sm80, TensorDatatype::Int8, TensorAccumulate::Int32, 624000000,
       "A100 624 TOPS INT8"},
      {TensorTarget::Sm89, TensorDatatype::Fp16Bf16, TensorAccumulate::Fp32, 165200000,
       "4090 165.2 TFLOPS FP16 with FP32 accumulate"},
      {TensorTarget::Sm89, TensorDatatype::Fp16Bf16, TensorAccumulate::Fp16, 330300000,
       "4090 330.3 TFLOPS FP16 with FP16 accumulate"},
      {TensorTarget::Sm89, TensorDatatype::Tf32, TensorAccumulate::Fp32, 82600000,
       "4090 82.6 TFLOPS TF32"},
      {TensorTarget::Sm89, TensorDatatype::Fp8, TensorAccumulate::Fp32, 330300000,
       "4090 330.3 TFLOPS FP8 with FP32 accumulate"},
      {TensorTarget::Sm89, TensorDatatype::Fp8, TensorAccumulate::Fp16, 660600000,
       "4090 660.6 TFLOPS FP8 with FP16 accumulate"},
      {TensorTarget::Sm89, TensorDatatype::Int8, TensorAccumulate::Int32, 660600000,
       "4090 660.6 TOPS INT8"},
  };
  const std::size_t count = sizeof(published) / sizeof(published[0]);

  for (std::size_t i = 0; i < count; ++i) {
    const Published& row = published[i];
    const bool ampere = row.target == TensorTarget::Sm80;
    const TensorPipeParams& params = ampere ? sm80 : sm89;
    const std::uint64_t sm_count = ampere ? 108u : 128u;
    const std::uint64_t clock_mhz = ampere ? 1410u : 2520u;

    const std::uint64_t rate = params.rate_per_clk_per_sm(row.datatype, row.accumulate);
    NVARCHSIM_CHECK_MSG(failures, rate != 0, row.what);
    if (rate == 0) {
      continue;
    }
    const std::uint64_t modelled = rate * sm_count * clock_mhz;
    const std::uint64_t difference =
        modelled > row.mflops ? modelled - row.mflops : row.mflops - modelled;
    // Within 0.1%. The residual is the same 0.04% on every Ampere row and comes
    // from the published figure being quoted to three digits.
    NVARCHSIM_CHECK_MSG(failures, difference * 1000 <= row.mflops,
                        std::string(row.what) + ": model gives " + std::to_string(modelled) +
                            " MFLOP/s against " + std::to_string(row.mflops));
  }
}

void check_rejections(Failures& failures, const std::string& shipped, const std::string& scratch) {
  std::unique_ptr<TensorPipeParams> params;
  const std::vector<std::string> nothing_dropped;

  // AC-3's first refusal: a rate that does not divide 4 x 2MNK exactly. The
  // quotient is a whole number of cycles and this project rounds none of them,
  // so the configuration is refused with the key named.
  {
    const std::string key = "tensor.rate.sm89.fp16_bf16.fp32";
    KeyValues stated;
    stated.push_back(std::make_pair(key, std::string("500")));
    const Status status = build_params(shipped, scratch, "indivisible-rate.txt",
                                       TensorTarget::Sm89, nothing_dropped, stated, &params);
    NVARCHSIM_CHECK_MSG(
        failures, identifier_is(status, nvarchsim::support::diagnostic_id::kParameterDomain),
        status.detail());
    NVARCHSIM_CHECK_MSG(failures, status.detail().find(key) != std::string::npos,
                        status.detail());
  }

  {
    KeyValues stated;
    stated.push_back(
        std::make_pair(std::string("tensor.rate.sm80.int8.int32"), std::string("0")));
    const Status status = build_params(shipped, scratch, "zero-rate.txt", TensorTarget::Sm80,
                                       nothing_dropped, stated, &params);
    NVARCHSIM_CHECK_MSG(
        failures, identifier_is(status, nvarchsim::support::diagnostic_id::kParameterDomain),
        status.detail());
  }

  {
    KeyValues stated;
    stated.push_back(std::make_pair(std::string("tensor.interval_floor"), std::string("0")));
    const Status status = build_params(shipped, scratch, "zero-floor.txt", TensorTarget::Sm89,
                                       nothing_dropped, stated, &params);
    NVARCHSIM_CHECK_MSG(
        failures, identifier_is(status, nvarchsim::support::diagnostic_id::kParameterDomain),
        status.detail());
  }

  // AC-3's second refusal: a shape whose source register count the latency
  // table has no row for is named, and does not take the nearest row. Three
  // registers is HMMA.1688, which both parts have.
  {
    const std::string key = "tensor.latency.by_source_regs.3";
    std::vector<std::string> dropped;
    dropped.push_back(key);
    const Status status = build_params(shipped, scratch, "missing-latency.txt",
                                       TensorTarget::Sm80, dropped, KeyValues(), &params);
    NVARCHSIM_CHECK_MSG(
        failures, identifier_is(status, nvarchsim::support::diagnostic_id::kConfigKeyMissing),
        status.detail());
    NVARCHSIM_CHECK_MSG(failures, status.detail().find(key) != std::string::npos,
                        status.detail());
  }

  // A rate is required for every form the part implements and for no other. The
  // same file with the FP8 rate removed is a complete sm_80 configuration and
  // an incomplete sm_89 one, which is the whole of what "implements" means
  // here.
  {
    std::vector<std::string> dropped;
    dropped.push_back("tensor.rate.sm89.fp8.fp16");
    const Status refused = build_params(shipped, scratch, "no-fp8-rate.txt", TensorTarget::Sm89,
                                        dropped, KeyValues(), &params);
    NVARCHSIM_CHECK_MSG(
        failures, identifier_is(refused, nvarchsim::support::diagnostic_id::kConfigKeyMissing),
        refused.detail());

    const Status accepted = build_params(shipped, scratch, "no-fp8-rate-sm80.txt",
                                         TensorTarget::Sm80, dropped, KeyValues(), &params);
    NVARCHSIM_CHECK_MSG(failures, accepted.is_ok(), accepted.detail());
    if (accepted.is_ok()) {
      NVARCHSIM_CHECK(failures, !params->implements(TensorOpcode::QmmaM16N8K32Fp32));
      NVARCHSIM_CHECK(failures, params->implements(TensorOpcode::ImmaM8N8K16Int32));
      NVARCHSIM_CHECK(failures, params->interval(TensorOpcode::QmmaM16N8K32Fp32) == 0);
    }
  }

  // An unregistered part has no rate to inherit. sm120 is registered and
  // deliberately implements no measured tensor form yet.
  {
    TensorTarget target = TensorTarget::Sm89;
    NVARCHSIM_CHECK(failures, !parse_tensor_target("sm90", &target).is_ok());
    NVARCHSIM_CHECK(failures, !parse_tensor_target("sm86", &target).is_ok());
    NVARCHSIM_CHECK(failures, parse_tensor_target("sm80", &target).is_ok());
    NVARCHSIM_CHECK(failures, target == TensorTarget::Sm80);
    NVARCHSIM_CHECK(failures, parse_tensor_target("sm120", &target).is_ok());
    NVARCHSIM_CHECK(failures, target == TensorTarget::Sm120);
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) {
    std::fprintf(stderr, "usage: %s <config/tensor_pipe.txt> <scratch-directory>\n", argv[0]);
    return 2;
  }
  const std::string shipped(argv[1]);
  const std::string scratch(argv[2]);

  Failures failures;
  const std::vector<std::string> nothing_dropped;

  std::unique_ptr<TensorPipeParams> sm80;
  std::unique_ptr<TensorPipeParams> sm89;
  std::unique_ptr<TensorPipeParams> sm120;
  const Status ampere = build_params(shipped, scratch, "shipped-sm80.txt", TensorTarget::Sm80,
                                     nothing_dropped, KeyValues(), &sm80);
  const Status ada = build_params(shipped, scratch, "shipped-sm89.txt", TensorTarget::Sm89,
                                  nothing_dropped, KeyValues(), &sm89);
  const Status blackwell = build_params(shipped, scratch, "shipped-sm120.txt",
                                        TensorTarget::Sm120, nothing_dropped,
                                        KeyValues(), &sm120);
  NVARCHSIM_CHECK_MSG(failures, ampere.is_ok(), ampere.detail());
  NVARCHSIM_CHECK_MSG(failures, ada.is_ok(), ada.detail());
  NVARCHSIM_CHECK_MSG(failures, blackwell.is_ok(), blackwell.detail());
  if (blackwell.is_ok()) {
    for (std::uint8_t i = 0; i < kTensorOpcodeCount; ++i) {
      NVARCHSIM_CHECK(failures,
                      !sm120->implements(static_cast<TensorOpcode>(i)));
    }
  }

  if (ampere.is_ok() && ada.is_ok()) {
    check_measured_table(failures, *sm80, *sm89);
    check_rate_rule(failures, *sm80);
    check_rate_rule(failures, *sm89);
    check_published_rates(failures, *sm80, *sm89);
  }
  check_rejections(failures, shipped, scratch);
  return failures.report("model-tensor-params");
}
