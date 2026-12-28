#ifndef NVARCHSIM_TESTS_MODEL_SM_TEST_SUPPORT_H
#define NVARCHSIM_TESTS_MODEL_SM_TEST_SUPPORT_H

#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#include "engine/engine_seam.h"
#include "model/model_seam.h"
#include "model/sm_core.h"
#include "support/config_tree.h"
#include "support/diagnostic.h"
#include "support/status.h"
#include "trace/trace_seam.h"

// Row construction for the hand-built sequences the SM mechanisms are checked
// against. Steps of the SM model are checked without a reader on purpose: it
// keeps each mechanism's fixture independent of the container, so a container
// defect shows up in the driver's checks and nowhere else.

namespace nvarchsim {
namespace model_test {

// Every field zeroed and then the ones with a meaningful "none" set to it. A
// row left at all-zero would name dependence counter 0 twice and read as a
// DEPBAR on counter 0, which is the shape a fixture is least likely to want.
inline trace::StaticInstruction blank_row() {
  trace::StaticInstruction row;
  std::memset(&row, 0, sizeof(row));
  row.klass = trace::InstructionClass::FixedLatency;
  row.yield_encoded = 1;  // do not yield
  row.write_barrier = 7;
  row.read_barrier = 7;
  row.depbar_barrier = 7;
  row.space = trace::MemorySpace::None;
  row.access = trace::AccessKind::None;
  row.predicate_register = 8;
  row.branch_target_pc = 0xFFFFFFFFu;
  row.spinloop_region = 0xFFFFu;
  row.subcore_rule = 1;
  return row;
}

inline trace::Operand reg_operand(std::uint8_t index, std::uint8_t width_regs) {
  trace::Operand operand;
  operand.kind = trace::OperandKind::Reg;
  operand.index = index;
  operand.width_regs = width_regs;
  operand.value = 0;
  return operand;
}

// The layer's own parameter file plus what a run states, as one tree.
//
// The base file is read rather than restated so that a parameter added to the
// loader and forgotten in config/sm_core.txt fails here. A key the caller
// overrides is dropped from the copy first: load_config rejects a key defined
// twice rather than taking the later one, which is what keeps a run from
// shadowing a layer default, and it applies to a fixture as much as to a run.
inline support::Status compose_sm_config(
    const std::vector<std::string>& base_paths, const std::string& scratch_dir,
    const std::string& name, const std::vector<std::pair<std::string, std::string> >& stated,
    support::ConfigTree* out) {
  const std::string composed_path = scratch_dir + "/" + name;
  std::ofstream composed(composed_path.c_str());
  if (!composed) {
    return support::Status::error(support::diagnostic_id::kFileUnwritable, composed_path);
  }

  for (std::size_t at = 0; at < base_paths.size(); ++at) {
    std::ifstream base(base_paths[at].c_str());
    if (!base) {
      return support::Status::error(support::diagnostic_id::kFileUnreadable, base_paths[at]);
    }
    std::string line;
    while (std::getline(base, line)) {
      const std::size_t equals = line.find('=');
      bool overridden = false;
      if (equals != std::string::npos) {
        std::size_t first = line.find_first_not_of(" \t");
        std::size_t last = line.find_last_not_of(" \t", equals == 0 ? 0 : equals - 1);
        if (first != std::string::npos && last != std::string::npos && first <= last) {
          const std::string key = line.substr(first, last - first + 1);
          for (std::size_t i = 0; i < stated.size(); ++i) {
            if (stated[i].first == key) {
              overridden = true;
              break;
            }
          }
        }
      }
      if (!overridden) {
        composed << line << "\n";
      }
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

inline support::Status compose_sm_config(
    const std::string& base_path, const std::string& scratch_dir, const std::string& name,
    const std::vector<std::pair<std::string, std::string> >& stated, support::ConfigTree* out) {
  std::vector<std::string> bases;
  bases.push_back(base_path);
  return compose_sm_config(bases, scratch_dir, name, stated, out);
}

// One function holding every row, laid out at the configured instruction size.
// The rows are addressed by pointer once the vector stops growing, which is why
// a fixture builds its whole program before it configures anything.
class Program {
 public:
  Program() : rows_(), regions_(), function_(), tables_() {}

  std::uint32_t add(const trace::StaticInstruction& row) {
    trace::StaticInstruction copy = row;
    copy.function_id = 0;
    copy.pc_offset = static_cast<std::uint32_t>(rows_.size()) * 16;
    rows_.push_back(copy);
    return static_cast<std::uint32_t>(rows_.size() - 1);
  }

  // One spinloop region of the container's table. The rows that belong to it
  // carry its index in spinloop_region, which is what the model reads; the
  // region row itself is what tells the model how many operands the exit test
  // has, and a region declared without them is a container that recorded the
  // loop but not what it waits on.
  std::uint16_t add_region(const trace::SpinloopRegion& region) {
    regions_.push_back(region);
    return static_cast<std::uint16_t>(regions_.size() - 1);
  }

  const trace::StaticTables& tables() {
    tables_.target_id = trace::kTargetSm89;
    function_.function_id = 0;
    function_.name = "fixture";
    function_.instruction_first = 0;
    function_.instruction_count = static_cast<std::uint32_t>(rows_.size());
    function_.register_count = 64;
    function_.shared_bytes = 0;
    function_.target_id = trace::kTargetSm89;
    tables_.functions = &function_;
    tables_.function_count = 1;
    tables_.allocations = nullptr;
    tables_.allocation_count = 0;
    tables_.instructions = rows_.empty() ? nullptr : &rows_[0];
    tables_.instruction_count = rows_.size();
    tables_.spinloop_regions = regions_.empty() ? nullptr : &regions_[0];
    tables_.spinloop_region_count = regions_.size();
    return tables_;
  }

  const trace::StaticInstruction* row(std::uint32_t id) const { return &rows_[id]; }

 private:
  std::vector<trace::StaticInstruction> rows_;
  std::vector<trace::SpinloopRegion> regions_;
  trace::FunctionRow function_;
  trace::StaticTables tables_;
};

inline model::WarpInstruction dynamic_row(const trace::StaticInstruction* row, std::uint32_t id,
                                          std::uint32_t ordinal) {
  model::WarpInstruction instruction;
  instruction.row = row;
  instruction.static_id = id;
  instruction.warp_ordinal = ordinal;
  instruction.active_mask = 0xFFFFFFFFu;
  instruction.predicate_mask = 0xFFFFFFFFu;
  instruction.lane_first = 0;
  instruction.lane_count = 0;
  return instruction;
}

// The YIELD instruction of spec-01 section 6, which the taxonomy classes as a
// branch. Its control bit is left at "do not yield" on purpose: the instruction
// and the bit are two separate requests for the same pass-over, and a fixture
// that set both could not tell which of them the model read.
inline trace::StaticInstruction yield_instruction(std::uint8_t stall) {
  trace::StaticInstruction row = blank_row();
  row.klass = trace::InstructionClass::Branch;
  row.base_opcode = model::kOpcodeYield;
  row.stall_count = stall;
  return row;
}

inline trace::StaticInstruction arithmetic(std::uint32_t opcode, std::uint8_t stall) {
  trace::StaticInstruction row = blank_row();
  row.base_opcode = opcode;
  row.stall_count = stall;
  return row;
}

// The five selections and the two swept keys, as a run states them. A fixture
// that forgot one would fail at load rather than inherit a constant.
inline std::vector<std::pair<std::string, std::string> > sm_run_keys(
    const char* register_file_kind) {
  std::vector<std::pair<std::string, std::string> > stated;
  stated.push_back(std::make_pair(std::string("sm.icache.stream_buffer.entries"), std::string("8")));
  stated.push_back(std::make_pair(std::string("sm.rf.read_ports_per_bank"), std::string("1")));
  stated.push_back(std::make_pair(std::string("sm.arbiter.kind"), std::string("cggty")));
  stated.push_back(std::make_pair(std::string("sm.dependence.kind"), std::string("control_bits")));
  stated.push_back(
      std::make_pair(std::string("sm.register_file.kind"), std::string(register_file_kind)));
  stated.push_back(std::make_pair(std::string("sm.divergence.kind"), std::string("traced")));
  stated.push_back(
      std::make_pair(std::string("sm.spinloop.kind"), std::string("replay_traced_count")));
  return stated;
}

// sm_run_keys with the caller's keys replacing the ones of the same name, since
// a duplicate is a load failure and not an override.
inline std::vector<std::pair<std::string, std::string> > with_overrides(
    const std::vector<std::pair<std::string, std::string> >& base,
    const std::vector<std::pair<std::string, std::string> >& extra) {
  std::vector<std::pair<std::string, std::string> > stated = base;
  for (std::size_t i = 0; i < extra.size(); ++i) {
    for (std::size_t k = 0; k < stated.size(); ++k) {
      if (stated[k].first == extra[i].first) {
        stated.erase(stated.begin() + static_cast<std::ptrdiff_t>(k));
        break;
      }
    }
    stated.push_back(extra[i]);
  }
  return stated;
}

// A memory hierarchy of one constant. Every access completes a fixed number of
// cycles after it was submitted and at most a stated number are accepted at
// once.
//
// This is a fixture and not a second memory model: SingleClientEnvironment is
// the implementation and it is checked in its own plan's rows. What the SM's
// own rows need is a completion cycle they can state, so that a row about the
// address calculation rate or about the queue depth reads only the mechanism it
// names. Completions are pumped by the fixture rather than by the engine,
// because these rows drive SmPipeline::tick directly and have no engine.
class FixedLatencyEnvironment : public model::SmEnvironment {
 public:
  FixedLatencyEnvironment(engine::Cycle latency, std::uint32_t in_flight_limit)
      : latency_(latency),
        limit_(in_flight_limit),
        sink_(nullptr),
        sm_id_(0),
        live_(),
        releases_(),
        submitted_(0),
        invalidations_(0),
        cta_slots_(0),
        now_(0) {}

  void attach(std::uint32_t sm_id, model::MemoryCompletionSink* sink) override {
    sm_id_ = sm_id;
    sink_ = sink;
  }

  model::MemoryAdmission admission(std::uint32_t) const override {
    const bool accepted = live_.size() < limit_;
    return model::MemoryAdmission{
        accepted,
        accepted ? model::MemoryAdmissionBlock::None
                 : model::MemoryAdmissionBlock::PrtFull,
        false, 0};
  }
  void account_admission_wait(model::MemoryAdmissionBlock,
                              engine::Cycle) override {}

  support::Status submit(const model::MemoryAccess& access) override {
    if (access.lane_count > 32) {
      return support::Status::error(support::diagnostic_id::kAccessMalformed, "lane count");
    }
    Live entry;
    entry.token = access.token;
    entry.due = now_ + latency_;
    live_.push_back(entry);
    submitted_ += 1;
    return support::Status::ok();
  }

  void invalidate_l1(engine::Cycle, std::uint32_t) override {
    invalidations_ += 1;
  }

  bool acquire_cta_slot(const model::CtaDescriptor&, model::CtaSlot* out) override {
    if (cta_slots_ != 0) {
      return false;
    }
    cta_slots_ = 1;
    out->sm_id = sm_id_;
    out->slot_index = 0;
    return true;
  }

  void release_cta_slot(const model::CtaSlot&) override { cta_slots_ = 0; }

  // A release map of the smallest shape the seam describes: unbounded here,
  // never evicting, and visible from the cycle it was published. The bound and
  // its NVSIM-E-RELEASE-MAP-FULL belong to the implementation class.
  void publish_release(engine::Cycle now, std::uint32_t allocation_id, std::uint64_t offset,
                       std::uint64_t value) override {
    Release entry;
    entry.allocation_id = allocation_id;
    entry.offset = offset;
    entry.value = value;
    entry.visible_at = now;
    releases_.push_back(entry);
  }

  bool observe_release(engine::Cycle now, std::uint32_t allocation_id, std::uint64_t offset,
                       std::uint64_t* out) const override {
    for (std::size_t i = 0; i < releases_.size(); ++i) {
      const Release& entry = releases_[i];
      if (entry.allocation_id == allocation_id && entry.offset == offset &&
          entry.visible_at <= now) {
        *out = entry.value;
        return true;
      }
    }
    return false;
  }

  // Called around each tick: the first before it, so a submit made during the
  // tick is dated by that cycle, and the second after it.
  void set_now(engine::Cycle now) { now_ = now; }

  void deliver(engine::Cycle now) {
    std::size_t keep = 0;
    for (std::size_t i = 0; i < live_.size(); ++i) {
      if (live_[i].due > now) {
        live_[keep] = live_[i];
        keep += 1;
        continue;
      }
      model::MemoryCompletion completion;
      completion.token = live_[i].token;
      completion.lines = 1;
      completion.issued = live_[i].due > latency_ ? live_[i].due - latency_ : 0;
      sink_->on_memory_complete(now, completion);
    }
    live_.resize(keep);
  }

  std::uint64_t submitted() const { return submitted_; }
  std::uint64_t invalidations() const { return invalidations_; }
  std::size_t in_flight() const { return live_.size(); }

 private:
  struct Live {
    model::RequestToken token;
    engine::Cycle due;
  };

  struct Release {
    std::uint32_t allocation_id;
    std::uint64_t offset;
    std::uint64_t value;
    engine::Cycle visible_at;
  };

  engine::Cycle latency_;
  std::uint32_t limit_;
  model::MemoryCompletionSink* sink_;
  std::uint32_t sm_id_;
  std::vector<Live> live_;
  std::vector<Release> releases_;
  std::uint64_t submitted_;
  std::uint64_t invalidations_;
  std::uint32_t cta_slots_;
  engine::Cycle now_;
};

// The seam's completion sink is SmCore, which the driver owns. A fixture that
// drives SmPipeline directly needs the same forwarding, and this is it.
class PipelineSink : public model::MemoryCompletionSink {
 public:
  explicit PipelineSink(model::SmPipeline* pipeline) : pipeline_(pipeline) {}

  void on_memory_complete(engine::Cycle now, const model::MemoryCompletion& completion) override {
    pipeline_->on_memory_complete(now, completion);
  }

 private:
  model::SmPipeline* pipeline_;
};

// One cycle of a pipeline against a fixture environment, in the order the
// driver uses: the environment learns the cycle, the SM runs it, and the
// completions due at its end are delivered.
inline void step(model::SmPipeline* pipeline, FixedLatencyEnvironment* environment,
                 engine::Cycle now) {
  environment->set_now(now);
  pipeline->tick(now);
  environment->deliver(now);
}

}  // namespace model_test
}  // namespace nvarchsim

#endif  // NVARCHSIM_TESTS_MODEL_SM_TEST_SUPPORT_H
