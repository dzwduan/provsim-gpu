// The tensor pipe: completion and operand supply. spec-06 sections 6 and 7.
//
// Two claims are checked here, each of which the model would otherwise be free
// to get wrong without any output disagreeing.
//
// An MMA completes at its chain latency and at nothing else. The encoding's
// write barrier is counted and not consulted, so a row that arms one and a row
// that does not complete at the same cycle. The model does not assert that no
// MMA arms a barrier -- across 165,432 traced instances almost none does, but
// that is a property of the compiler's output and not of this pipe.
//
// An MMA's operands are register groups and are charged at their real width. A
// model that charged one register per operand would ask the file for 24
// registers where probe/seq80.txt's eight HMMA rows need 80.

#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "check.h"
#include "engine/engine_seam.h"
#include "model/sm_parameters.h"
#include "model/sm_pipes.h"
#include "model/sm_register_file.h"
#include "model/sm_stats.h"
#include "model/tensor_opcode.h"
#include "model/tensor_params.h"
#include "model/tensor_pipe.h"
#include "tensor_test_support.h"

namespace {

using nvarchsim::engine::Cycle;
using nvarchsim::model::BankedRegisterFile;
using nvarchsim::model::OperandRead;
using nvarchsim::model::SmParameters;
using nvarchsim::model::SmStats;
using nvarchsim::model::TensorDecode;
using nvarchsim::model::TensorDecodeResult;
using nvarchsim::model::TensorOpcode;
using nvarchsim::model::TensorOperandCharge;
using nvarchsim::model::TensorPipe;
using nvarchsim::model::TensorPipeParams;
using nvarchsim::model::TensorTarget;
using nvarchsim::model::collect_operand_reads;
using nvarchsim::model::decode_tensor_opcode;
using nvarchsim::model::kMaxOperandReads;
using nvarchsim::model::tensor_operand_charge;
using nvarchsim::model_test::ProbeRow;
using nvarchsim::model_test::compose_tensor_config;
using nvarchsim::model_test::kProbeBaseOpcodeHmma;
using nvarchsim::model_test::mma_row;
using nvarchsim::model_test::probe_mma_row;
using nvarchsim::model_test::read_probe_sequence;
using nvarchsim::support::ConfigTree;
using nvarchsim::support::Status;
using nvarchsim::test::Failures;
using nvarchsim::trace::StaticInstruction;

typedef std::vector<std::pair<std::string, std::string> > KeyValues;

const std::uint32_t kFullWarp = 0xFFFFFFFFu;

Status build_params(const std::string& shipped, const std::string& scratch, TensorTarget target,
                    std::unique_ptr<TensorPipeParams>* out) {
  ConfigTree tree;
  const std::string name = std::string("pipe-") + tensor_target_name(target) + ".txt";
  const Status loaded =
      compose_tensor_config(shipped, scratch, name, std::vector<std::string>(), KeyValues(), &tree);
  if (!loaded.is_ok()) {
    return loaded;
  }
  return TensorPipeParams::build(tree, target, out);
}

// spec-04 section 7's geometry, stated here rather than read from that layer's
// configuration file. What this file checks about the register file is that it
// charges an MMA's groups at their real width and that it has no way to honour
// a reuse flag on one, and neither depends on the bank count.
SmParameters register_file_geometry() {
  SmParameters parameters;
  parameters.rf_banks = 2;
  parameters.rf_read_ports_per_bank = 1;
  parameters.rfc_sub_entries = 3;
  parameters.operand_read_cycles = 3;
  parameters.allocate_lookahead_cycles = 3;
  return parameters;
}

void check_completion(Failures& failures, const TensorPipeParams& params) {
  TensorPipe pipe(params);

  // QMMA.16832.F32 on sm_89: interval 32, base latency 24, so the chain runs at
  // the interval. This is the row where the compiler and the hardware disagree
  // by a factor of two, which is why it is the one checked here.
  StaticInstruction armed =
      mma_row(TensorOpcode::QmmaM16N8K32Fp32, nvarchsim::model_test::kProbeBaseOpcodeQmma, 8, 40,
              44, 8);
  armed.write_barrier = 4;

  TensorOpcode opcode = TensorOpcode::HmmaM16N8K16Fp32;
  NVARCHSIM_CHECK(failures, pipe.classify(armed, &opcode) == TensorDecodeResult::Mma);
  NVARCHSIM_CHECK(failures, opcode == TensorOpcode::QmmaM16N8K32Fp32);
  NVARCHSIM_CHECK(failures, pipe.interval(opcode) == 32);
  NVARCHSIM_CHECK(failures, params.base_latency(opcode) == 24);

  const Cycle armed_ready = pipe.admit(100, opcode, armed, kFullWarp, nullptr);
  NVARCHSIM_CHECK(failures, armed_ready == 132);

  // The same instruction with no barrier armed. Completion is a function of the
  // pipe and not of a bit in the encoding, so the two agree; the counter is
  // what records that the trace contained one.
  StaticInstruction quiet = armed;
  quiet.write_barrier = 7;
  const Cycle quiet_ready = pipe.admit(100, opcode, quiet, kFullWarp, nullptr);
  NVARCHSIM_CHECK(failures, quiet_ready == armed_ready);
  NVARCHSIM_CHECK(failures, pipe.stats().mma_write_barrier_armed.value() == 1);
  NVARCHSIM_CHECK(failures, pipe.stats().mma_read_barrier_armed.value() == 0);
  NVARCHSIM_CHECK(failures, pipe.stats().mma_issued.value() == 2);

  // A partially predicated MMA is charged as a full-width instruction: the
  // operand groups are warp-wide and a predicated-off lane frees no cycle. It
  // is counted so that a kernel doing it is visible.
  const Cycle partial = pipe.admit(200, opcode, quiet, 0x0000FFFFu, nullptr);
  NVARCHSIM_CHECK(failures, partial == 232);
  NVARCHSIM_CHECK(failures, pipe.stats().mma_partial_active_mask.value() == 1);

  // An instruction of the matrix unit this taxonomy has no interval for is
  // counted and reported, never given a default. DMMA is the case that occurs:
  // the FP64 tensor form exists on both parts and is not measured here.
  StaticInstruction dmma =
      mma_row(TensorOpcode::HmmaM16N8K16Fp32, nvarchsim::model_test::kProbeBaseOpcodeDmma, 8, 100,
              106, 8);
  NVARCHSIM_CHECK(failures, pipe.classify(dmma, &opcode) == TensorDecodeResult::Unsupported);
  NVARCHSIM_CHECK(failures, pipe.stats().mma_unsupported.value() == 1);
}

// A form the taxonomy knows and the configured part does not have. An sm_80
// model asked to run an sm_89 image reports it rather than pricing it at some
// other shape's rate.
void check_unsupported_on_target(Failures& failures, const TensorPipeParams& sm80) {
  TensorPipe pipe(sm80);
  const StaticInstruction qmma =
      mma_row(TensorOpcode::QmmaM16N8K32Fp32, nvarchsim::model_test::kProbeBaseOpcodeQmma, 8, 40,
              44, 8);
  TensorOpcode opcode = TensorOpcode::HmmaM16N8K16Fp32;
  NVARCHSIM_CHECK(failures, pipe.classify(qmma, &opcode) == TensorDecodeResult::Unsupported);
  NVARCHSIM_CHECK(failures, pipe.stats().mma_unsupported.value() == 1);

  const StaticInstruction hmma =
      mma_row(TensorOpcode::HmmaM16N8K16Fp32, kProbeBaseOpcodeHmma, 8, 100, 106, 8);
  NVARCHSIM_CHECK(failures, pipe.classify(hmma, &opcode) == TensorDecodeResult::Mma);
  NVARCHSIM_CHECK(failures, pipe.interval(opcode) == 8);
}

// The decode target is a property of the image and the rate table is a property
// of the device. cuBLASLt compiles its FP16, BF16 and INT8 kernels once for
// sm_80 and reaches Ada through forward compatibility within compute capability
// 8, so every MMA the sm_80 image contains has to classify and price on an
// sm_89 model. This is the direction check_unsupported_on_target does not
// cover, and the two together are what make the target a rate table rather than
// a decoder.
void check_forward_compatible_image(Failures& failures, const TensorPipeParams& sm89,
                                    const std::string& census) {
  std::vector<nvarchsim::model_test::ProbeOpcodeCount> rows;
  if (!nvarchsim::model_test::read_probe_opcode_counts(census, &rows)) {
    failures.record(__FILE__, __LINE__, "read_probe_opcode_counts", census);
    return;
  }
  NVARCHSIM_CHECK_MSG(failures, !rows.empty(), census);

  TensorPipe pipe(sm89);
  std::uint32_t priced = 0;
  for (std::size_t i = 0; i < rows.size(); ++i) {
    const TensorDecode decode = decode_tensor_opcode(rows[i].opcode);
    if (decode.result != TensorDecodeResult::Mma) {
      continue;  // LDSM is a shared-memory load and is not this pipe's
    }
    std::uint32_t base_opcode = 0;
    NVARCHSIM_CHECK_MSG(failures,
                        nvarchsim::model_test::probe_base_opcode(rows[i].opcode, &base_opcode),
                        rows[i].opcode);
    const StaticInstruction row = mma_row(decode.opcode, base_opcode, 8, 100, 106, 8);
    TensorOpcode opcode = TensorOpcode::HmmaM16N8K16Fp32;
    NVARCHSIM_CHECK_MSG(failures, pipe.classify(row, &opcode) == TensorDecodeResult::Mma,
                        rows[i].opcode);
    NVARCHSIM_CHECK_MSG(failures, pipe.interval(opcode) != 0, rows[i].opcode);
    priced += 1;
  }
  NVARCHSIM_CHECK(failures, priced != 0);
  NVARCHSIM_CHECK(failures, pipe.stats().mma_unsupported.value() == 0);
}

// probe/seq80.txt, the sm_80 HMMA main loop: eight HMMA.16816.F32 rows, six of
// which flag the A operand for reuse while B advances.
void check_operand_supply(Failures& failures, const TensorPipeParams& sm80,
                          const std::string& fixture) {
  std::vector<ProbeRow> probe;
  if (!read_probe_sequence(fixture, &probe)) {
    failures.record(__FILE__, __LINE__, "read_probe_sequence", fixture);
    return;
  }

  // The reuse column is a mask with one bit per source operand position. Every
  // row of this fixture is printed in full, so the popcount of the column must
  // equal the number of operands cuobjdump annotated, and a parser that read
  // the wrong column would fail here rather than in the totals below. The
  // clipping check is the precondition: on a row whose operand list was cut,
  // the annotated count is short and the comparison would mean nothing.
  for (std::size_t i = 0; i < probe.size(); ++i) {
    NVARCHSIM_CHECK_MSG(failures, !probe[i].truncated, probe[i].opcode);
    std::uint8_t bits = 0;
    for (std::uint8_t bit = 0; bit < 8; ++bit) {
      bits = static_cast<std::uint8_t>(bits + ((probe[i].reuse_mask >> bit) & 1u));
    }
    NVARCHSIM_CHECK_MSG(failures, bits == probe[i].annotated_reuse_operands, probe[i].opcode);
  }

  TensorPipe pipe(sm80);
  std::vector<StaticInstruction> rows;
  std::uint32_t groups = 0;
  for (std::size_t i = 0; i < probe.size(); ++i) {
    const TensorDecode decode = decode_tensor_opcode(probe[i].opcode);
    if (decode.result != TensorDecodeResult::Mma) {
      continue;
    }
    StaticInstruction row;
    if (!probe_mma_row(probe[i], decode.opcode, &row)) {
      failures.record(__FILE__, __LINE__, "probe_mma_row", probe[i].opcode);
      continue;
    }
    // The previous MMA of the same warp, which is what the operand path holds
    // between two of them; the address arithmetic scheduled in between does not
    // pass through it.
    const StaticInstruction* previous = rows.empty() ? nullptr : &rows[rows.size() - 1];
    groups += tensor_operand_charge(row, previous).groups;
    pipe.admit(0, decode.opcode, row, kFullWarp, previous);
    rows.push_back(row);
    // rows may reallocate, so `previous` above is taken before the push and is
    // not held across it.
  }

  NVARCHSIM_CHECK(failures, rows.size() == 8);
  NVARCHSIM_CHECK(failures, pipe.stats().mma_issued.value() == 8);

  // Three source groups per MMA. A model that charged one register per operand
  // would ask the file for 24 registers.
  NVARCHSIM_CHECK(failures, groups == 24);

  // What the file must actually deliver: 4 + 2 + 4 registers per row, 80 for
  // the eight of them.
  NVARCHSIM_CHECK(failures, pipe.stats().register_reads_without_reuse.value() == 80);

  // What the compiler's reuse flags remove: the A group of the six rows that
  // follow a row flagging it, 4 registers each.
  NVARCHSIM_CHECK(failures, pipe.stats().register_reads.value() == 80 - 6 * 4);
}

// The register file this project ships cannot honour a reuse flag on an MMA's
// operand group, and the tensor layer's counters are what make the size of that
// visible. spec-04 section 7's cache holds one 1024-bit value per bank and
// position, which is one warp-wide register, so a four-register group is never
// cached and the flag on it has no effect on the ports.
void check_register_file_charge(Failures& failures) {
  BankedRegisterFile file;
  file.configure(register_file_geometry());
  SmStats stats;

  StaticInstruction row =
      mma_row(TensorOpcode::HmmaM16N8K16Fp32, kProbeBaseOpcodeHmma, 8, 100, 106, 8);
  row.reuse_mask = 1;  // the A group, as probe/seq80.txt flags it

  OperandRead reads[kMaxOperandReads];
  const std::size_t count = collect_operand_reads(row, reads, kMaxOperandReads);
  NVARCHSIM_CHECK(failures, count == 3);
  NVARCHSIM_CHECK(failures, reads[0].width_regs == 4 && reads[0].reuse);
  NVARCHSIM_CHECK(failures, reads[1].width_regs == 2);
  NVARCHSIM_CHECK(failures, reads[2].width_regs == 4);

  const std::uint32_t bubbles = file.reserve(0, 0, reads, count, &stats);
  NVARCHSIM_CHECK(failures, stats.value(SmStats::kRegisterFilePortReads) == 10);
  // Five reads on each of two banks, one port each.
  NVARCHSIM_CHECK(failures, bubbles == 4);

  // The identical row again, with the flag set on the same group. Nothing is
  // saved: the port reads double and the cache records no hit. This is the
  // model disagreeing with itself in a way a run has to be able to see, and it
  // is why TensorStats carries both operand counters.
  file.reserve(10, 0, reads, count, &stats);
  NVARCHSIM_CHECK(failures, stats.value(SmStats::kRegisterFilePortReads) == 20);
  NVARCHSIM_CHECK(failures, stats.value(SmStats::kRegisterFileCacheHits) == 0);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 4) {
    std::fprintf(stderr, "usage: %s <config/tensor_pipe.txt> <tests/fixtures/probe> <scratch>\n",
                 argv[0]);
    return 2;
  }
  const std::string shipped(argv[1]);
  const std::string fixtures(argv[2]);
  const std::string scratch(argv[3]);

  Failures failures;

  std::unique_ptr<TensorPipeParams> sm89;
  std::unique_ptr<TensorPipeParams> sm80;
  const Status ada = build_params(shipped, scratch, TensorTarget::Sm89, &sm89);
  const Status ampere = build_params(shipped, scratch, TensorTarget::Sm80, &sm80);
  NVARCHSIM_CHECK_MSG(failures, ada.is_ok(), ada.detail());
  NVARCHSIM_CHECK_MSG(failures, ampere.is_ok(), ampere.detail());
  if (!ada.is_ok() || !ampere.is_ok()) {
    return failures.report("model-tensor-pipe");
  }

  check_completion(failures, *sm89);
  check_unsupported_on_target(failures, *sm80);
  check_forward_compatible_image(failures, *sm89, fixtures + "/mma_cublas80.txt");
  check_operand_supply(failures, *sm80, fixtures + "/seq80.txt");
  check_register_file_charge(failures);
  return failures.report("model-tensor-pipe");
}
