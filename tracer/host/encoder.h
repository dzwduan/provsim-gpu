#ifndef NVARCHSIM_TRACER_ENCODER_H
#define NVARCHSIM_TRACER_ENCODER_H

#include <cstdint>
#include <string>
#include <vector>

#include "support/status.h"
#include "trace/v1_writer.h"
#include "trace/v2_writer.h"
#include "tracer/host/capture.h"
#include "tracer/host/spinloop.h"

// The encode stage, spec-02 section 6: the captured program plus the spool
// produce the containers this run was asked for, each in one of the two
// encodings.
//
// A run and an output are separate things here. The run is the spool, the
// target, the producer identity and the narrowing of spec-02 section 7, and it
// produces one event stream. An output is one container: an encoding, and for
// v2 the stage selection of spec-01 s.7.2. One run writes as many containers as
// it is asked for, all of them from that one stream.
//
// They were one struct while the tool wrote one container per process, and that
// made "two encodings of one trace" mean "two traced runs". The conformance
// procedure of spec-01 s.7.5 requires no such thing: it compares two encodings,
// and where the instruction stream is a property of the run rather than of the
// program -- a warp waiting on a release store runs as many iterations as it
// takes to observe it -- two runs are two traces, and two containers holding two
// streams decide nothing about an encoding.
//
// It calls trace::write_v1_container or trace::write_v2_container and does not
// encode anything itself. That is the point of the stage boundary: there is one
// v1 encoder and one v2 encoder in this project, and a tool that wrote its own
// would be a second opinion about the format that the reader's own fixtures
// could not test. The same sentence covers the encoding stages of spec-01
// section 7: the compressor and the three byte-changing stages are reached
// through write_v2_container and are not bound a second time here, because a
// stage whose obligation is an exact inverse cannot have the writer and the
// reader on different code.
//
// The order of the event stream is fixed here and is not arrival order.
// Arrival order across warps is whatever the channel delivered and is not
// reproducible, so DR-0017's determinism obligation is met by re-imposing an
// order that is a function of content alone: launches in launch order, and
// within a launch the warps in the canonical warp-key order, each warp's events
// in program order. Two runs of a program whose data does not change therefore
// produce containers that are equal byte for byte, which is stronger than the
// per-warp equality plan-t-tracer AC-4 asks for and is checked the same way.
//
// Nothing here depends on CUDA or on NVBit.

namespace nvarchsim {
namespace tracer {

// One container this run writes.
struct EncodeOutput {
  // Which encoding family it is written in: 1 for v1, 2 for the indexed v2
  // family. A v2-family container uses schema 3 when an interior memcpy needs
  // the extended record. Anything else is refused.
  //
  // It is one call and not two entry points because the two encodings take the
  // same event seam and differ in records and bytes. Everything above the
  // writer -- the spool read, the allocation layout, the warp ordering, the
  // narrowing of spec-02 section 7 -- is decided identically and would have to
  // be duplicated or factored out to say the same thing twice.
  std::uint32_t container_version = 1;

  // The stage selection of spec-01 s.7.2 and the warp runs per block, read only
  // when container_version is 2. They come from a configuration file through
  // trace::load_v2_write_options, which is the same function every other v2
  // writer in this project loads them with, so a selection this tool can
  // produce is one that file can state and no other.
  trace::V2StageSelection stages = {0, 0, 0, 0};
  std::uint32_t warps_per_block = 0;
};

struct EncodeOptions {
  std::string spool_path;
  std::uint32_t sm_version;  // EF_CUDA_SM of the instrumented module
  std::uint64_t producer_id;
  std::uint64_t producer_version;

  // The dynamic half of spec-02 section 7's rule, run over this spool.
  SpinloopOptions spinloop;

  // The containers this run writes, in the order they are written and returned.
  // An empty list is refused: a run that encodes nothing has read a spool and
  // produced no artefact, which is a configuration fault and not an encoding.
  std::vector<EncodeOutput> outputs;
};

// The figures spec-00 section 10 requires a stored-byte claim to be reported
// with. instruction_events is the denominator: it is the number of dynamic
// warp-level instruction records in the container, counted as they are emitted,
// and it is what "X bytes over N dynamic warp-level instruction records" means.
//
// The stored bytes themselves are not a field here. Every figure below is the
// run's and is shared by all of its containers; a length belongs to one
// container and is the size of the byte vector this call filled for it, so
// carrying it here would mean one report per output whose other twenty fields
// were copies.
//
// The three record counts are the encode stage's own view of the spool and are
// not the independent count plan-t-tracer AC-3 asks for. That count comes from
// a separate instrumentation pass that shares no code with this one; these are
// here so the two can be compared.
struct EncodeReport {
  std::uint64_t spool_bytes;
  std::uint64_t block_entry_records;
  std::uint64_t predicate_records;
  std::uint64_t memory_records;
  std::uint64_t instruction_events;
  std::uint64_t lane_addresses;  // reaching the container

  // Two counts and not one. Both are addresses in no allocation this run
  // observed, and they have different denominators -- lane_addresses and
  // memcpy_events -- so spec-00 s.10 does not let them be added. Reported as
  // one they were also indistinguishable, which is how a dropped memcpy stayed
  // hidden behind a figure that named lane addresses.
  std::uint64_t memcpy_events;            // memcpys the run observed
  std::uint64_t unmapped_lane_addresses;  // of lane_addresses
  std::uint64_t unmapped_memcpys;         // of memcpy_events
  std::uint64_t zero_unmapped_lane_addresses;
  bool has_first_unmapped_lane_address;
  std::uint64_t first_unmapped_lane_address;
  std::uint32_t first_unmapped_launch;
  std::uint32_t first_unmapped_static_id;
  std::uint32_t first_unmapped_capture_instruction;
  trace::MemorySpace first_unmapped_space;

  std::uint64_t warp_count;

  // spec-02 section 7. The two decline causes the addresses settle are separate
  // numbers from each other and from the producer's unmatched-loop count, and
  // none of the three is added to another: they name different failures of the
  // same rule and a sum would say only that something declined.
  std::uint64_t declared_regions;
  std::uint64_t declined_empty_release_set;
  std::uint64_t declined_address_overflow;

  // The declared spinloop fraction of plan-t-tracer AC-5 is region_events over
  // instruction_events. A region event is a dynamic instruction inside a
  // declared region, which is roles 1 to 4; a release site is at role 5 and is
  // outside the loop it releases, so it is not one.
  std::uint64_t region_events;

  // Operand records read from the spool, the events they became, and the ones
  // discarded because the region their instruction belongs to was not declared.
  // A discarded record was still read: the encode stage consumes a row's
  // operand records positionally whether or not it keeps them, because the
  // capture stage pushed them without knowing what the narrowing would decide.
  std::uint64_t operand_records;
  std::uint64_t operand_events;
  std::uint64_t discarded_operand_records;
};

// One container per output, in the order options.outputs names them, and one
// report for the run.
//
// The event stream is built once and every output is written from it. It is
// built in the v2 shape -- each SpinloopOperand event directly after the
// instruction event it belongs to -- and a v1 output is written from the same
// stream with those events removed. That removal is DR-0016 and not a choice:
// spec-01 s.4.4 gives v1 the framing for the record and v1's validation rejects
// it, so a v1 encoder that emitted one would produce a file its own reader
// refuses. The consequence is stated rather than repaired: where a run captured
// operands its v1 container is short by exactly those events, so the two are not
// two encodings of one trace and the s.7.5 procedure would decide they differ.
// plan-l1-v2-stages AC-5 does not form that pair, and writing both from one run
// does not change that -- it changes only which runs the pair is drawn from.
//
// spinloop_operands, when it is not null, receives the SpinloopOperand events of
// the declared regions in the same order the stream holds them. It is a property
// of the run and not of any output, so it is handed back once whatever the
// outputs are.
//
// The placement of an operand event is here and not in a caller because only
// this loop knows it: spec-01 s.7.5 step 6 compares each warp's own subsequence
// in order, so an operand event that arrived after its warp's last instruction
// rather than after its own would be a different trace, and a caller holding two
// lists has no field that says where each one goes.
support::Status encode_containers(const CaptureProgram& program, const EncodeOptions& options,
                                  std::vector<std::vector<std::uint8_t> >* out,
                                  EncodeReport* report,
                                  std::vector<trace::V1Event>* spinloop_operands = nullptr);

// The warp identity behind a spool record's two identity fields, spec-02
// section 6. Exposed because the inversion is the one part of the encode stage
// that has to agree exactly with a piece of device code written in another
// file, and an agreement that is only asserted in comments is not checked.
//
// Returns false when the slot is not a warp of that launch, which is a
// corrupted or misattributed record rather than a program property.
bool warp_key_of_slot(const CaptureLaunch& launch, std::uint32_t launch_seq,
                      std::uint32_t warp_slot, trace::WarpKey* out);

// The linearisation the device computes, stated once here so that the device
// code and the inversion above are written against the same expression.
std::uint32_t warp_slot_of_key(const CaptureLaunch& launch, const std::uint32_t cta[3],
                               std::uint32_t warp_in_cta);

}  // namespace tracer
}  // namespace nvarchsim

#endif  // NVARCHSIM_TRACER_ENCODER_H
