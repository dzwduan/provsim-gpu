// The allocation table's canonical order and the address lookup built from it.
//
// Committed for two reasons that are both about a number nobody would notice
// was wrong. plan-t-tracer AC-4 requires two runs of the same program to
// produce the same container, and the allocation table is the only static table
// whose rows come from the run rather than from the module: if its order
// depended on the order the driver happened to hand addresses back in, every
// allocation identifier in the dynamic section would shift between two runs of
// the same program and nothing would report it. And the lookup is what turns a
// device virtual address into the (allocation, offset) pair spec-05 divides by a
// cache line, so an address attributed to the wrong row moves a reference to a
// different set without failing anything.
//
// The third case is a program that frees a buffer and allocates another that
// the driver puts at the same address. That is ordinary CUDA rather than a
// corner: the two are different allocations, and only the launch they are live
// in tells them apart.

#include <cstdint>
#include <string>
#include <vector>

#include "check.h"
#include "trace/static_tables.h"
#include "tracer/host/capture.h"

namespace {

using nvarchsim::test::Failures;
using nvarchsim::trace::MemorySpace;
using nvarchsim::tracer::AddressTime;
using nvarchsim::tracer::AllocationLayout;
using nvarchsim::tracer::CaptureAllocation;
using nvarchsim::tracer::kAlwaysLive;
using nvarchsim::tracer::locate_address;

CaptureAllocation observation(MemorySpace space, std::uint64_t base, std::uint64_t length) {
  CaptureAllocation entry;
  entry.space = space;
  entry.device_base = base;
  entry.length = length;
  entry.live_from = 0;
  entry.live_to = kAlwaysLive;
  return entry;
}

std::string describe(const nvarchsim::support::Status& status) {
  if (status.is_ok()) {
    return "ok";
  }
  return std::string(status.identifier()) + ": " + status.detail();
}

// The table as a string, so that two orderings are compared as one value.
std::string table_text(const AllocationLayout& layout) {
  std::string text;
  for (std::size_t i = 0; i < layout.rows.size(); ++i) {
    text += std::to_string(static_cast<int>(layout.rows[i].space)) + ":" +
            std::to_string(layout.rows[i].logical_base) + ":" +
            std::to_string(layout.rows[i].length) + ":" +
            std::to_string(static_cast<int>(layout.rows[i].mapping_kind)) + ":" +
            std::to_string(static_cast<int>(layout.rows[i].page_class)) + " ";
  }
  return text;
}

void check_order_is_content(Failures& failures) {
  std::vector<CaptureAllocation> forward;
  forward.push_back(observation(MemorySpace::Global, 0x7f0000000000ull, 4096));
  forward.push_back(observation(MemorySpace::Global, 0x7f0000100000ull, 256));
  forward.push_back(observation(MemorySpace::Shared, 0x7f0000200000ull, 1024));
  forward.push_back(observation(MemorySpace::Global, 0x7f0000300000ull, 1024));
  // A second allocation with the same space and length. The metadata assigned
  // below makes the pair distinct and pins mapping kind/page class as canonical
  // key terms rather than observation-order fields.
  forward.push_back(observation(MemorySpace::Global, 0x7f0000400000ull, 256));
  forward[1].mapping_kind = nvarchsim::trace::AllocationMappingKind::Device;
  forward[1].page_class = nvarchsim::trace::AllocationPageClass::Page2MiB;
  forward[4].mapping_kind = nvarchsim::trace::AllocationMappingKind::Managed;

  std::vector<CaptureAllocation> reverse(forward.rbegin(), forward.rend());

  const AllocationLayout a = nvarchsim::tracer::assign_allocation_layout(forward);
  const AllocationLayout b = nvarchsim::tracer::assign_allocation_layout(reverse);
  NVARCHSIM_CHECK_MSG(failures, table_text(a) == table_text(b),
                      table_text(a) + "vs " + table_text(b));

  // Ascending, disjoint and aligned, which is what makes an identifier and an
  // offset name one byte of one row.
  for (std::size_t i = 0; i < a.rows.size(); ++i) {
    NVARCHSIM_CHECK(failures, a.rows[i].logical_base % 4096 == 0);
    NVARCHSIM_CHECK(failures, a.rows[i].logical_base != 0);
    if (i > 0) {
      NVARCHSIM_CHECK_MSG(
          failures,
          a.rows[i].logical_base >= a.rows[i - 1].logical_base + a.rows[i - 1].length,
          "row " + std::to_string(i) + " overlaps the one before it");
    }
  }

  // The builder sorts by (space, logical_base, length) and rejects a repeated
  // key. This is where the assignment above is held to producing an order the
  // builder agrees with, rather than one that only looks canonical here.
  nvarchsim::trace::StaticTableBuilder builder;
  nvarchsim::trace::FunctionInput function;
  function.name = "kernel";
  function.register_count = 32;
  function.shared_bytes = 0;
  builder.add_function(function);
  for (std::size_t i = 0; i < a.rows.size(); ++i) {
    builder.add_allocation(a.rows[i]);
  }
  nvarchsim::trace::StaticTableStorage storage;
  const nvarchsim::support::Status built =
      builder.build(&storage, nvarchsim::trace::kTargetSm89);
  NVARCHSIM_CHECK_MSG(failures, built.is_ok(), describe(built));
  if (built.is_ok()) {
    const nvarchsim::trace::StaticTables& tables = storage.tables();
    NVARCHSIM_CHECK(failures, tables.allocation_count == a.rows.size());
    for (std::size_t i = 0; i < tables.allocation_count && i < a.rows.size(); ++i) {
      NVARCHSIM_CHECK_MSG(failures,
                          tables.allocations[i].logical_base == a.rows[i].logical_base &&
                              tables.allocations[i].length == a.rows[i].length &&
                              tables.allocations[i].space == a.rows[i].space &&
                              tables.allocations[i].mapping_kind == a.rows[i].mapping_kind &&
                              tables.allocations[i].page_class == a.rows[i].page_class,
                          "row " + std::to_string(i) + " is not where the layout put it");
    }
  }
}

void check_lookup(Failures& failures) {
  std::vector<CaptureAllocation> observed;
  observed.push_back(observation(MemorySpace::Global, 0x1000, 512));
  observed.push_back(observation(MemorySpace::Global, 0x4000, 4096));
  const AllocationLayout layout = nvarchsim::tracer::assign_allocation_layout(observed);

  std::uint32_t id = 0xFFFFFFFFu;
  std::uint64_t offset = 0;

  const AddressTime during = AddressTime::DuringLaunch;
  NVARCHSIM_CHECK(failures, locate_address(layout, 0, during, 0x1000, &id, &offset));
  NVARCHSIM_CHECK(failures, offset == 0);
  const std::uint32_t small = id;
  NVARCHSIM_CHECK(failures, locate_address(layout, 0, during, 0x11FF, &id, &offset));
  NVARCHSIM_CHECK(failures, id == small && offset == 0x1FF);

  NVARCHSIM_CHECK(failures, locate_address(layout, 0, during, 0x4008, &id, &offset));
  NVARCHSIM_CHECK(failures, id != small && offset == 8);

  // One past the end of the first, and below the first.
  NVARCHSIM_CHECK(failures, !locate_address(layout, 0, during, 0x1200, &id, &offset));
  NVARCHSIM_CHECK(failures, !locate_address(layout, 0, during, 0x0FFF, &id, &offset));
  NVARCHSIM_CHECK(failures, !locate_address(layout, 0, during, 0x5000, &id, &offset));
}

// The shape every program in this tool's corpus has: allocate, launch, copy the
// result back, free. The copy and the free both sit after the last launch, so
// both carry the launch count, and a lookup that treats a copy like a lane
// address puts the copy outside the buffer it read. It was reaching the encode
// stage as one dropped memcpy record per container and was reported inside a
// count of lane addresses, where one in twenty thousand looks like a rounding
// artefact rather than like the whole of the run's device-to-host traffic.
void check_memcpy_in_the_gap_it_was_freed_in(Failures& failures) {
  std::vector<CaptureAllocation> observed;
  CaptureAllocation buffer = observation(MemorySpace::Global, 0x8000, 1024);
  buffer.live_from = 0;
  buffer.live_to = 1;  // freed after the single launch this run made
  observed.push_back(buffer);
  const AllocationLayout layout = nvarchsim::tracer::assign_allocation_layout(observed);

  std::uint32_t id = 0;
  std::uint64_t offset = 0;

  // The copy that follows launch 0 is positioned at launch 1, which is the
  // index the free carries as well, and it is inside the buffer.
  NVARCHSIM_CHECK_MSG(
      failures, locate_address(layout, 1, AddressTime::BetweenLaunches, 0x8010, &id, &offset),
      "the copy made between the last launch and the free was placed in no allocation");
  NVARCHSIM_CHECK(failures, offset == 0x10);

  // A launch at that index is a different matter: the free came before it.
  NVARCHSIM_CHECK(failures,
                  !locate_address(layout, 1, AddressTime::DuringLaunch, 0x8010, &id, &offset));

  // And a copy in a later gap is past the free either way.
  NVARCHSIM_CHECK(failures,
                  !locate_address(layout, 2, AddressTime::BetweenLaunches, 0x8010, &id, &offset));
}

void check_reallocated_address(Failures& failures) {
  // The driver returns 0x8000 twice: once for a 1024-byte buffer live before
  // launch 2, and once for a 2048-byte buffer live from launch 2 on.
  std::vector<CaptureAllocation> observed;
  CaptureAllocation first = observation(MemorySpace::Global, 0x8000, 1024);
  first.live_from = 0;
  first.live_to = 2;
  CaptureAllocation second = observation(MemorySpace::Global, 0x8000, 2048);
  second.live_from = 2;
  second.live_to = kAlwaysLive;
  observed.push_back(first);
  observed.push_back(second);

  const AllocationLayout layout = nvarchsim::tracer::assign_allocation_layout(observed);
  NVARCHSIM_CHECK(failures, layout.rows.size() == 2);

  std::uint32_t early = 0;
  std::uint32_t late = 0;
  std::uint64_t offset = 0;
  const AddressTime during = AddressTime::DuringLaunch;
  NVARCHSIM_CHECK(failures, locate_address(layout, 1, during, 0x8010, &early, &offset));
  NVARCHSIM_CHECK(failures, offset == 0x10);
  NVARCHSIM_CHECK(failures, locate_address(layout, 3, during, 0x8010, &late, &offset));
  NVARCHSIM_CHECK(failures, offset == 0x10);
  NVARCHSIM_CHECK_MSG(failures, early != late,
                      "the two allocations at one address were given one identifier");

  // An address only the longer of the two covers, in the launch where only the
  // shorter one was live.
  std::uint32_t unused = 0;
  NVARCHSIM_CHECK(failures, !locate_address(layout, 1, during, 0x8500, &unused, &offset));
  NVARCHSIM_CHECK(failures, locate_address(layout, 3, during, 0x8500, &unused, &offset));
}

}  // namespace

int main() {
  Failures failures;
  check_order_is_content(failures);
  check_lookup(failures);
  check_memcpy_in_the_gap_it_was_freed_in(failures);
  check_reallocated_address(failures);
  return failures.report("tracer-allocation-layout");
}
