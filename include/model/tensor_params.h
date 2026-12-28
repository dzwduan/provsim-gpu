#ifndef NVARCHSIM_MODEL_TENSOR_PARAMS_H
#define NVARCHSIM_MODEL_TENSOR_PARAMS_H

#include <cstdint>
#include <memory>
#include <string>

#include "engine/engine_seam.h"
#include "model/tensor_opcode.h"
#include "support/config_tree.h"
#include "support/status.h"

// The tensor pipe's parameters, spec-06 section 5.
//
// What is configured is six numbers per part: the rate, in multiply-accumulate
// operations per clock per SM, of each datatype and accumulate pair the part
// implements, plus one initiation-interval floor. Everything a run consumes is
// derived from those by
//
//     interval = max(floor, 4 sub-cores * 2MNK / rate)
//
// in integers. The alternative -- shipping the intervals themselves -- was
// rejected because the interval is where two independent facts meet, the
// instruction's shape and the part's throughput, and a table of intervals lets
// a wrong shape and a wrong rate cancel in the rows that were measured and
// disagree in every row that was not.
//
// The division is exact for every row this project ships. A rate that does not
// divide the product is refused at build with the key named: a fractional
// interval has no representation here -- engine::Cycle is an integer and the
// pipe counter counts whole cycles -- so rounding one would put a number in the
// model that no measurement produced and that nothing downstream could
// attribute.

namespace nvarchsim {
namespace model {

// The SM structure the rate rule divides by. It is a compile-time constant and
// not a configured key for the same reason memory_constant.h and sm_stats.h
// state it as one: nothing in this project varies it, and a run that did would
// be a different part with a different rate table.
inline constexpr std::uint32_t kTensorSubCoresPerSm = 4;

// How the tensor pipe and the other pipes of a sub-core share an issue cycle.
//
support::Status parse_tensor_target(const std::string& text, TensorTarget* out);

class TensorPipeParams {
 public:
  // The target is an argument and not a configured key. The rate table for both
  // parts is shipped in one file, and support::load_config refuses a key
  // defined twice rather than overriding it, so a target named in that file
  // could not be changed by the run that composes it. It is the device the run
  // models, which the caller knows.
  static support::Status build(const support::ConfigTree& config, TensorTarget target,
                               std::unique_ptr<TensorPipeParams>* out);

  TensorTarget target() const;

  // False for a form the part has no instruction for. interval, base_latency
  // and chain_latency return zero for one, which is not a timing: a caller
  // reaches them only after classifying a row, and a row the part cannot
  // execute does not come out of a trace the part produced.
  bool implements(TensorOpcode opcode) const;

  // Whole cycles, both. The interval is how often the pipe accepts; the base
  // latency is the issue-to-result time of an isolated instruction, a function
  // of the source register count alone.
  engine::Cycle interval(TensorOpcode opcode) const;
  engine::Cycle base_latency(TensorOpcode opcode) const;

  // max of the two. A dependent chain is limited by whichever is larger, and on
  // both measured parts each of the two is larger somewhere in the table.
  engine::Cycle chain_latency(TensorOpcode opcode) const;

  // Multiply-accumulate operations per clock per SM, as the vendor publishes
  // them and as section 3 measured them. Zero when the part implements no
  // instruction of this pair.
  std::uint32_t rate_per_clk_per_sm(TensorDatatype datatype, TensorAccumulate accumulate) const;

  std::uint32_t interval_floor() const;

 private:
  TensorPipeParams();

  TensorTarget target_;
  std::uint32_t interval_floor_;
  std::uint32_t rates_[kTensorDatatypeCount][kTensorAccumulateCount];
  bool implements_[kTensorOpcodeCount];
  std::uint32_t interval_[kTensorOpcodeCount];
  std::uint32_t base_latency_[kTensorOpcodeCount];
};

}  // namespace model
}  // namespace nvarchsim

#endif  // NVARCHSIM_MODEL_TENSOR_PARAMS_H
