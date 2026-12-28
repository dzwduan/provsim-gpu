#include "sample_program.h"

namespace nvarchsim {
namespace test {

namespace {

using trace::AccessKind;
using trace::InstructionClass;
using trace::MemorySpace;
using trace::Operand;
using trace::OperandKind;
using trace::StaticInstruction;

Operand none_operand() {
  Operand operand;
  operand.kind = OperandKind::None;
  operand.index = 0;
  operand.width_regs = 0;
  operand.value = 0;
  return operand;
}

Operand reg(std::uint8_t index, std::uint8_t width_regs) {
  Operand operand = none_operand();
  operand.kind = OperandKind::Reg;
  operand.index = index;
  operand.width_regs = width_regs;
  return operand;
}

Operand ureg(std::uint8_t index) {
  Operand operand = none_operand();
  operand.kind = OperandKind::UniformReg;
  operand.index = index;
  operand.width_regs = 1;
  return operand;
}

Operand preg(std::uint8_t index) {
  Operand operand = none_operand();
  operand.kind = OperandKind::PredReg;
  operand.index = index;
  operand.width_regs = 1;
  return operand;
}

Operand imm(std::int64_t value) {
  Operand operand = none_operand();
  operand.kind = OperandKind::Immediate;
  operand.width_regs = 1;
  operand.value = value;
  return operand;
}

Operand cbank(std::uint8_t bank, std::int64_t byte_offset) {
  Operand operand = none_operand();
  operand.kind = OperandKind::ConstBank;
  operand.index = bank;
  operand.width_regs = 1;
  operand.value = byte_offset;
  return operand;
}

Operand barrier(std::uint8_t index) {
  Operand operand = none_operand();
  operand.kind = OperandKind::BarrierIndex;
  operand.index = index;
  operand.width_regs = 1;
  return operand;
}

Operand label(std::int64_t pc_offset) {
  Operand operand = none_operand();
  operand.kind = OperandKind::Label;
  operand.width_regs = 1;
  operand.value = pc_offset;
  return operand;
}

// A row with every field at the value that means "this row does not use it".
// Each row below then writes only what distinguishes it, so a field that no row
// sets is visibly unset rather than accidentally plausible.
StaticInstruction quiet_row(std::uint32_t pc_offset, std::uint32_t base_opcode,
                            InstructionClass klass) {
  StaticInstruction row;
  row.function_id = 0;  // the builder writes this from the handle
  row.pc_offset = pc_offset;
  row.base_opcode = base_opcode;
  row.klass = klass;
  row.stall_count = 1;
  row.yield_encoded = 1;  // 1 means do not yield, DR-0023
  row.write_barrier = 7;  // 7 means none
  row.read_barrier = 7;
  row.wait_mask = 0;
  row.reuse_mask = 0;
  row.depbar_barrier = 7;  // 7 means this is not a DEPBAR
  row.depbar_threshold = 0;
  row.space = MemorySpace::None;
  row.access = AccessKind::None;
  row.access_width_log2 = 0;
  row.async_group_op = 0;
  row.predicate_register = 8;  // 8 means unpredicated
  row.predicate_negate = 0;
  row.predicate_uniform = 0;
  row.dst_count = 0;
  row.src_count = 0;
  for (std::size_t i = 0; i < 2; ++i) {
    row.dst[i] = none_operand();
  }
  for (std::size_t i = 0; i < 6; ++i) {
    row.src[i] = none_operand();
  }
  row.branch_target_pc = trace::kNoBranchTarget;
  row.spinloop_region = trace::kNoSpinloopRegion;  // the builder writes this too
  row.spinloop_role = 0;
  row.subcore_rule = 1;
  return row;
}

SampleInstruction plain(std::size_t function, const StaticInstruction& row) {
  SampleInstruction instruction;
  instruction.function = function;
  instruction.region = kNoSampleRegion;
  instruction.row = row;
  return instruction;
}

SampleInstruction in_region(std::size_t function, std::size_t region, std::uint8_t role,
                            const StaticInstruction& row) {
  SampleInstruction instruction = plain(function, row);
  instruction.region = region;
  instruction.row.spinloop_role = role;
  return instruction;
}

SampleProgram make_program() {
  SampleProgram program;

  // Listed in an order that is not their canonical one: by name the tables come
  // out reduce_sum, spin_consumer, vector_add.
  trace::FunctionInput vector_add;
  vector_add.name = "vector_add";
  vector_add.register_count = 24;
  vector_add.shared_bytes = 0;
  trace::FunctionInput spin_consumer;
  spin_consumer.name = "spin_consumer";
  spin_consumer.register_count = 40;
  spin_consumer.shared_bytes = 2048;
  trace::FunctionInput reduce_sum;
  reduce_sum.name = "reduce_sum";
  reduce_sum.register_count = 32;
  reduce_sum.shared_bytes = 1024;
  program.functions.push_back(vector_add);     // 0
  program.functions.push_back(spin_consumer);  // 1
  program.functions.push_back(reduce_sum);     // 2

  // Two spaces and three bases, listed neither by space nor by base.
  trace::AllocationInput second_global;
  second_global.space = MemorySpace::Global;
  second_global.logical_base = 0x20000;
  second_global.length = 8192;
  trace::AllocationInput staging;
  staging.space = MemorySpace::Shared;
  staging.logical_base = 0;
  staging.length = 1024;
  trace::AllocationInput first_global;
  first_global.space = MemorySpace::Global;
  first_global.logical_base = 0x10000;
  first_global.length = 4096;
  program.allocations.push_back(second_global);
  program.allocations.push_back(staging);
  program.allocations.push_back(first_global);

  SampleRegion poll;
  poll.function = 1;  // spin_consumer
  poll.entry_pc = 0x30;
  poll.exit_test_pc = 0x40;
  poll.back_edge_pc = 0x50;
  poll.operand_count = 2;
  program.regions.push_back(poll);  // 0

  // vector_add: address arithmetic, two loads, a fused multiply-add that waits
  // on both, and a wide store.
  StaticInstruction row = quiet_row(0x00, 0x21, InstructionClass::FixedLatency);
  row.stall_count = 2;
  row.dst_count = 1;
  row.dst[0] = reg(2, 2);
  row.src_count = 3;
  row.src[0] = reg(0, 1);
  row.src[1] = imm(4);
  row.src[2] = cbank(0, 0x160);
  row.reuse_mask = 0x1;
  program.instructions.push_back(plain(0, row));

  row = quiet_row(0x10, 0x0A, InstructionClass::Memory);
  row.space = MemorySpace::Global;
  row.access = AccessKind::Load;
  row.access_width_log2 = 2;
  row.write_barrier = 0;
  row.dst_count = 1;
  row.dst[0] = reg(4, 1);
  row.src_count = 1;
  row.src[0] = reg(2, 2);
  row.reuse_mask = 0x1;
  program.instructions.push_back(plain(0, row));

  row = quiet_row(0x20, 0x0A, InstructionClass::Memory);
  row.space = MemorySpace::Global;
  row.access = AccessKind::Load;
  row.access_width_log2 = 2;
  row.write_barrier = 1;
  row.dst_count = 1;
  row.dst[0] = reg(6, 1);
  row.src_count = 1;
  row.src[0] = reg(2, 2);
  program.instructions.push_back(plain(0, row));

  row = quiet_row(0x30, 0x23, InstructionClass::FixedLatency);
  row.stall_count = 4;
  row.yield_encoded = 0;  // this row may yield
  row.wait_mask = 0x03;
  row.dst_count = 1;
  row.dst[0] = reg(8, 1);
  row.src_count = 3;
  row.src[0] = reg(4, 1);
  row.src[1] = reg(6, 1);
  row.src[2] = reg(8, 1);
  program.instructions.push_back(plain(0, row));

  row = quiet_row(0x40, 0x0C, InstructionClass::Memory);
  row.space = MemorySpace::Global;
  row.access = AccessKind::Store;
  row.access_width_log2 = 4;
  row.read_barrier = 0;
  row.predicate_register = 0;
  row.src_count = 2;
  row.src[0] = reg(2, 2);
  row.src[1] = reg(12, 4);
  program.instructions.push_back(plain(0, row));

  // spin_consumer: a release site, then a loop that polls a flag.
  row = quiet_row(0x00, 0x01, InstructionClass::FixedLatency);
  row.dst_count = 1;
  row.dst[0] = reg(0, 1);
  row.src_count = 1;
  row.src[0] = ureg(4);
  program.instructions.push_back(plain(1, row));

  row = quiet_row(0x10, 0x0C, InstructionClass::Memory);
  row.stall_count = 2;
  row.space = MemorySpace::Global;
  row.access = AccessKind::Store;
  row.access_width_log2 = 2;
  row.read_barrier = 0;
  row.src_count = 2;
  row.src[0] = reg(2, 2);
  row.src[1] = reg(0, 1);
  // A release site names no region: spec-01 s.4.3 requires spinloop_region to
  // be 0xFFFF at role 5, because the binding is through the address written at
  // run time and not through a declaration.
  row.spinloop_role = 5;
  program.instructions.push_back(plain(1, row));

  row = quiet_row(0x20, 0x01, InstructionClass::FixedLatency);
  row.dst_count = 1;
  row.dst[0] = reg(6, 1);
  row.src_count = 1;
  row.src[0] = imm(0);
  program.instructions.push_back(plain(1, row));

  row = quiet_row(0x30, 0x0A, InstructionClass::Memory);
  row.space = MemorySpace::Global;
  row.access = AccessKind::Load;
  row.access_width_log2 = 2;
  row.write_barrier = 0;
  row.dst_count = 1;
  row.dst[0] = reg(4, 1);
  row.src_count = 1;
  row.src[0] = reg(8, 2);
  program.instructions.push_back(in_region(1, 0, 4, row));

  row = quiet_row(0x40, 0x30, InstructionClass::FixedLatency);
  row.stall_count = 2;
  row.wait_mask = 0x01;
  row.dst_count = 1;
  row.dst[0] = preg(1);
  row.src_count = 2;
  row.src[0] = reg(4, 1);
  row.src[1] = imm(0);
  program.instructions.push_back(in_region(1, 0, 2, row));

  row = quiet_row(0x50, 0x40, InstructionClass::Branch);
  row.predicate_register = 1;
  row.predicate_negate = 1;
  row.branch_target_pc = 0x30;
  row.src_count = 1;
  row.src[0] = label(0x30);
  program.instructions.push_back(in_region(1, 0, 3, row));

  row = quiet_row(0x60, 0x4F, InstructionClass::Branch);
  program.instructions.push_back(plain(1, row));

  // reduce_sum: a shared load, an add with a carry-out predicate, a DEPBAR and
  // an exit.
  row = quiet_row(0x00, 0x0B, InstructionClass::Memory);
  row.space = MemorySpace::Shared;
  row.access = AccessKind::Load;
  row.access_width_log2 = 2;
  row.write_barrier = 2;
  row.dst_count = 1;
  row.dst[0] = reg(2, 1);
  row.src_count = 1;
  row.src[0] = reg(0, 1);
  program.instructions.push_back(plain(2, row));

  row = quiet_row(0x10, 0x24, InstructionClass::FixedLatency);
  row.stall_count = 4;
  row.wait_mask = 0x04;
  row.dst_count = 2;
  row.dst[0] = reg(4, 1);
  row.dst[1] = preg(2);
  row.src_count = 2;
  row.src[0] = reg(2, 1);
  row.src[1] = reg(3, 1);
  program.instructions.push_back(plain(2, row));

  row = quiet_row(0x20, 0x50, InstructionClass::Barrier);
  row.depbar_barrier = 0;
  row.depbar_threshold = 1;
  row.src_count = 2;
  row.src[0] = barrier(0);
  row.src[1] = imm(1);
  program.instructions.push_back(plain(2, row));

  row = quiet_row(0x30, 0x4F, InstructionClass::Branch);
  program.instructions.push_back(plain(2, row));

  return program;
}

void set_bit(trace::RawWord* word, unsigned bit) {
  word->byte[bit / 8] = static_cast<std::uint8_t>(word->byte[bit / 8] | (1u << (bit % 8)));
}

// The six absolute positions of DR-0023, one bit at a time. This function knows
// only "set bit n of the 128-bit word", which is what keeps the container's raw
// words independent of the extractor that reads them.
void place(trace::RawWord* word, unsigned first_bit, unsigned width, std::uint32_t value) {
  for (unsigned i = 0; i < width; ++i) {
    if (((value >> i) & 1u) != 0) {
      set_bit(word, first_bit + i);
    }
  }
}

}  // namespace

const SampleProgram& sample_program() {
  // Built on first use and returned by reference. It is a function-local static
  // and not a namespace-scope object: DR-0002 rules out the latter, and this one
  // is const after construction, so it is not mutable simulation state.
  static const SampleProgram program = make_program();
  return program;
}

std::uint64_t sample_raw_payload(std::size_t instruction_index) {
  // Anything unrelated to the control fields will do; this is a sequence with
  // bits set across the whole width so that a word truncated or byte-swapped on
  // the way to the file does not go unnoticed.
  return 0x0123456789ABCDEFull + static_cast<std::uint64_t>(instruction_index) * 0x1111111111111ull;
}

trace::RawWord sample_raw_word(const trace::StaticInstruction& row, std::uint64_t payload) {
  trace::RawWord word;
  for (std::size_t i = 0; i < sizeof(word.byte); ++i) {
    word.byte[i] = 0;
  }
  for (unsigned i = 0; i < 8; ++i) {
    word.byte[i] = static_cast<std::uint8_t>((payload >> (8 * i)) & 0xFFu);
  }
  const std::uint64_t upper = payload * 0x9E3779B97F4A7C15ull;
  for (unsigned i = 0; i < 5; ++i) {
    word.byte[8 + i] = static_cast<std::uint8_t>((upper >> (8 * i)) & 0xFFu);
  }
  // Bit 104 is the last bit below the control region, and it is set from the
  // pattern rather than left clear: an extractor reading the region one bit low
  // would otherwise see a zero where the pattern is.
  word.byte[13] = static_cast<std::uint8_t>((upper >> 40) & 0x01u);

  place(&word, 105, 4, row.stall_count);
  place(&word, 109, 1, row.yield_encoded);
  place(&word, 110, 3, row.write_barrier);
  place(&word, 113, 3, row.read_barrier);
  place(&word, 116, 6, row.wait_mask);
  place(&word, 122, 3, row.reuse_mask);
  // Bits 127-125 stay zero. spec-01 s.6.3 checks them separately.
  return word;
}

std::vector<std::size_t> sample_permutation(std::size_t count, unsigned seed) {
  std::vector<std::size_t> order(count);
  for (std::size_t i = 0; i < count; ++i) {
    order[i] = i;
  }
  if (seed == 0) {
    return order;
  }
  std::uint32_t state = seed * 2654435761u + 1u;
  for (std::size_t i = count; i > 1; --i) {
    state = state * 1664525u + 1013904223u;
    const std::size_t j = static_cast<std::size_t>(state >> 16) % i;
    const std::size_t held = order[i - 1];
    order[i - 1] = order[j];
    order[j] = held;
  }
  return order;
}

support::Status build_statics(const SampleProgram& program, unsigned seed,
                              trace::StaticTableStorage* out,
                              std::uint32_t target_id) {
  trace::StaticTableBuilder builder;

  // Each table is visited in its own order, and the instruction rows are added
  // after the functions and regions they name only because a handle has to
  // exist before it can be used. Nothing else about the order is fixed, which is
  // the property under test.
  const std::vector<std::size_t> function_order =
      sample_permutation(program.functions.size(), seed);
  std::vector<trace::FunctionHandle> function_handle(program.functions.size(), 0);
  for (std::size_t i = 0; i < function_order.size(); ++i) {
    const std::size_t which = function_order[i];
    function_handle[which] = builder.add_function(program.functions[which]);
  }

  const std::vector<std::size_t> region_order = sample_permutation(program.regions.size(), seed);
  std::vector<trace::RegionHandle> region_handle(program.regions.size(), 0);
  for (std::size_t i = 0; i < region_order.size(); ++i) {
    const std::size_t which = region_order[i];
    const SampleRegion& source = program.regions[which];
    trace::RegionInput region;
    region.function = function_handle[source.function];
    region.entry_pc = source.entry_pc;
    region.exit_test_pc = source.exit_test_pc;
    region.back_edge_pc = source.back_edge_pc;
    region.operand_count = source.operand_count;
    region_handle[which] = builder.add_region(region);
  }

  const std::vector<std::size_t> allocation_order =
      sample_permutation(program.allocations.size(), seed);
  for (std::size_t i = 0; i < allocation_order.size(); ++i) {
    builder.add_allocation(program.allocations[allocation_order[i]]);
  }

  const std::vector<std::size_t> instruction_order =
      sample_permutation(program.instructions.size(), seed);
  for (std::size_t i = 0; i < instruction_order.size(); ++i) {
    const std::size_t which = instruction_order[i];
    const SampleInstruction& source = program.instructions[which];
    trace::InstructionInput input;
    input.function = function_handle[source.function];
    input.region = source.region == kNoSampleRegion ? trace::kNoRegionHandle
                                                    : region_handle[source.region];
    input.row = source.row;
    // The payload is keyed to the row's position in the description and not to
    // the order it was added, so the same row carries the same raw word under
    // every seed.
    input.raw = sample_raw_word(source.row, sample_raw_payload(which));
    builder.add_instruction(input);
  }

  return builder.build(out, target_id);
}

support::Status build_sample_statics(unsigned seed, trace::StaticTableStorage* out,
                                     std::uint32_t target_id) {
  return build_statics(sample_program(), seed, out, target_id);
}

std::uint32_t sample_static_id(const trace::StaticTables& tables, const char* function_name,
                               std::uint32_t pc_offset) {
  for (std::size_t f = 0; f < tables.function_count; ++f) {
    if (tables.functions[f].name != function_name) {
      continue;
    }
    const trace::FunctionRow& function = tables.functions[f];
    for (std::uint32_t i = 0; i < function.instruction_count; ++i) {
      const std::uint32_t row = function.instruction_first + i;
      if (tables.instructions[row].pc_offset == pc_offset) {
        return row;
      }
    }
  }
  // No such row. Returning the row count makes the writer reject the event that
  // names it, which is where a mistyped program counter should surface.
  return static_cast<std::uint32_t>(tables.instruction_count);
}

namespace {

trace::LaneAddress lane_address(std::uint8_t lane, std::uint16_t allocation_id,
                                std::uint64_t offset) {
  trace::LaneAddress address;
  address.lane = lane;
  address.allocation_id = allocation_id;
  address.offset = offset;
  return address;
}

void push_instruction(std::vector<trace::V1Event>* events, std::vector<std::uint32_t>* ordinals,
                      trace::WarpHandle warp, std::uint32_t static_id, std::uint32_t active_mask,
                      std::uint32_t predicate_mask,
                      const std::vector<trace::LaneAddress>& addrs) {
  trace::V1Event held;
  held.event.kind = trace::EventKind::Instruction;
  held.event.instruction.warp = warp;
  held.event.instruction.static_id = static_id;
  held.event.instruction.warp_ordinal = (*ordinals)[warp]++;
  held.event.instruction.active_mask = active_mask;
  held.event.instruction.predicate_mask = predicate_mask;
  held.event.instruction.addr_first = 0;
  held.event.instruction.addr_count = static_cast<std::uint16_t>(addrs.size());
  held.addrs = addrs;
  events->push_back(held);
}

void push_launch_begin(std::vector<trace::V1Event>* events, std::uint32_t function_id,
                       std::uint32_t launch_seq, std::uint32_t grid_x, std::uint32_t block_x,
                       std::uint32_t shared_bytes) {
  trace::V1Event held;
  held.event.kind = trace::EventKind::LaunchBegin;
  held.event.launch_begin.function_id = function_id;
  held.event.launch_begin.launch_seq = launch_seq;
  held.event.launch_begin.grid[0] = grid_x;
  held.event.launch_begin.grid[1] = 1;
  held.event.launch_begin.grid[2] = 1;
  held.event.launch_begin.block[0] = block_x;
  held.event.launch_begin.block[1] = 1;
  held.event.launch_begin.block[2] = 1;
  held.event.launch_begin.shared_bytes = shared_bytes;
  held.event.launch_begin.stream = 3;
  events->push_back(held);
}

void push_launch_end(std::vector<trace::V1Event>* events, std::uint32_t launch_seq) {
  trace::V1Event held;
  held.event.kind = trace::EventKind::LaunchEnd;
  held.event.launch_end.launch_seq = launch_seq;
  events->push_back(held);
}

void push_memcpy(std::vector<trace::V1Event>* events, trace::EventKind kind,
                 std::uint32_t allocation_id, std::uint64_t length) {
  trace::V1Event held;
  held.event.kind = kind;
  held.event.memcpy.allocation_id = allocation_id;
  held.event.memcpy.offset = 0;
  held.event.memcpy.length = length;
  events->push_back(held);
}

trace::WarpKey warp_key(std::uint32_t launch_seq, std::uint32_t cta_x, std::uint16_t warp_in_cta) {
  trace::WarpKey key;
  key.launch_seq = launch_seq;
  key.cta[0] = cta_x;
  key.cta[1] = 0;
  key.cta[2] = 0;
  key.warp_in_cta = warp_in_cta;
  return key;
}

}  // namespace

std::vector<trace::V1Event> sample_events(const trace::StaticTables& tables,
                                          std::vector<trace::WarpKey>* warp_keys) {
  warp_keys->clear();
  warp_keys->push_back(warp_key(1, 0, 0));  // handle 0
  warp_keys->push_back(warp_key(1, 0, 1));  // handle 1
  warp_keys->push_back(warp_key(1, 1, 0));  // handle 2
  warp_keys->push_back(warp_key(2, 0, 0));  // handle 3

  const std::uint32_t reduce_load = sample_static_id(tables, "reduce_sum", 0x00);
  const std::uint32_t reduce_add = sample_static_id(tables, "reduce_sum", 0x10);
  const std::uint32_t reduce_depbar = sample_static_id(tables, "reduce_sum", 0x20);
  const std::uint32_t reduce_exit = sample_static_id(tables, "reduce_sum", 0x30);
  const std::uint32_t spin_move = sample_static_id(tables, "spin_consumer", 0x00);
  const std::uint32_t spin_release = sample_static_id(tables, "spin_consumer", 0x10);
  const std::uint32_t spin_poll = sample_static_id(tables, "spin_consumer", 0x30);
  const std::uint32_t spin_test = sample_static_id(tables, "spin_consumer", 0x40);
  const std::uint32_t spin_branch = sample_static_id(tables, "spin_consumer", 0x50);
  const std::uint32_t spin_exit = sample_static_id(tables, "spin_consumer", 0x60);

  std::vector<trace::LaneAddress> shared_read;
  for (std::uint8_t lane = 0; lane < 4; ++lane) {
    shared_read.push_back(lane_address(lane, 2, static_cast<std::uint64_t>(lane) * 4));
  }
  std::vector<trace::LaneAddress> flag_read;
  flag_read.push_back(lane_address(0, 0, 0x40));
  std::vector<trace::LaneAddress> flag_write;
  flag_write.push_back(lane_address(0, 0, 0x40));
  const std::vector<trace::LaneAddress> no_addresses;

  std::vector<std::uint32_t> ordinals(warp_keys->size(), 0);
  std::vector<trace::V1Event> events;

  push_memcpy(&events, trace::EventKind::MemcpyHtoD, 0, 4096);
  push_memcpy(&events, trace::EventKind::MemcpyHtoD, 1, 8192);

  push_launch_begin(&events, 0, 1, 2, 64, 1024);
  // Three warps of the first launch, interleaved: identity has to be carried
  // from one record to the next, and a reader that attributed events to the
  // last warp it saw a record for would produce a different bucketing here.
  push_instruction(&events, &ordinals, 0, reduce_load, 0xFFFFFFFFu, 0xFFFFFFFFu, shared_read);
  push_instruction(&events, &ordinals, 1, reduce_load, 0xFFFFFFFFu, 0xFFFFFFFFu, shared_read);
  push_instruction(&events, &ordinals, 0, reduce_add, 0xFFFFFFFFu, 0x0000FFFFu, no_addresses);
  push_instruction(&events, &ordinals, 2, reduce_load, 0x0000FFFFu, 0x0000FFFFu, shared_read);
  push_instruction(&events, &ordinals, 1, reduce_add, 0xFFFFFFFFu, 0x0000FFFFu, no_addresses);
  push_instruction(&events, &ordinals, 0, reduce_depbar, 0xFFFFFFFFu, 0xFFFFFFFFu, no_addresses);
  push_instruction(&events, &ordinals, 2, reduce_add, 0x0000FFFFu, 0x0000FFFFu, no_addresses);
  push_instruction(&events, &ordinals, 1, reduce_depbar, 0xFFFFFFFFu, 0xFFFFFFFFu, no_addresses);
  push_instruction(&events, &ordinals, 0, reduce_exit, 0xFFFFFFFFu, 0xFFFFFFFFu, no_addresses);
  push_instruction(&events, &ordinals, 2, reduce_depbar, 0x0000FFFFu, 0x0000FFFFu, no_addresses);
  push_instruction(&events, &ordinals, 1, reduce_exit, 0xFFFFFFFFu, 0xFFFFFFFFu, no_addresses);
  push_instruction(&events, &ordinals, 2, reduce_exit, 0x0000FFFFu, 0x0000FFFFu, no_addresses);
  push_launch_end(&events, 1);

  push_launch_begin(&events, 1, 2, 1, 32, 2048);
  // One warp that spins twice and then releases, so the region's four roles all
  // appear in the stream.
  push_instruction(&events, &ordinals, 3, spin_move, 0xFFFFFFFFu, 0xFFFFFFFFu, no_addresses);
  push_instruction(&events, &ordinals, 3, spin_poll, 0x00000001u, 0x00000001u, flag_read);
  push_instruction(&events, &ordinals, 3, spin_test, 0x00000001u, 0x00000001u, no_addresses);
  push_instruction(&events, &ordinals, 3, spin_branch, 0x00000001u, 0x00000001u, no_addresses);
  push_instruction(&events, &ordinals, 3, spin_poll, 0x00000001u, 0x00000001u, flag_read);
  push_instruction(&events, &ordinals, 3, spin_test, 0x00000001u, 0x00000001u, no_addresses);
  push_instruction(&events, &ordinals, 3, spin_branch, 0x00000001u, 0x00000000u, no_addresses);
  push_instruction(&events, &ordinals, 3, spin_release, 0x00000001u, 0x00000001u, flag_write);
  push_instruction(&events, &ordinals, 3, spin_exit, 0xFFFFFFFFu, 0xFFFFFFFFu, no_addresses);
  push_launch_end(&events, 2);

  push_memcpy(&events, trace::EventKind::MemcpyDtoH, 0, 4096);
  return events;
}

support::Status build_sample_request(unsigned seed, trace::StaticTableStorage* statics,
                                     trace::V1WriteRequest* request,
                                     std::uint32_t target_id) {
  const support::Status built = build_sample_statics(seed, statics, target_id);
  if (!built.is_ok()) {
    return built;
  }
  request->statics = statics;
  request->producer_id = 0x6E76747263736D70ull;  // "nvtrcsmp"
  request->producer_version = 1;
  request->events = sample_events(statics->tables(), &request->warp_keys);
  return support::Status::ok();
}

}  // namespace test
}  // namespace nvarchsim
