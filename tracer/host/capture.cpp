#include "tracer/host/capture.h"

#include <algorithm>

namespace nvarchsim {
namespace tracer {

namespace {

// Logical bases are separated to this granularity. Nothing in spec-01 requires
// it; spec-05 divides an address by a cache line, and a granularity coarser
// than any line size keeps two rows from sharing a line they do not share on
// the device.
constexpr std::uint64_t kBaseAlignment = 4096;

// The first base. Zero is left outside every allocation so that a logical
// address of zero is not a valid one in any container this tool writes.
constexpr std::uint64_t kFirstBase = kBaseAlignment;

std::uint64_t round_up(std::uint64_t value, std::uint64_t alignment) {
  const std::uint64_t remainder = value % alignment;
  return remainder == 0 ? value : value + (alignment - remainder);
}

std::uint64_t allocation_alignment(trace::AllocationPageClass page_class) {
  switch (page_class) {
    case trace::AllocationPageClass::Page4KiB: return 4ull * 1024ull;
    case trace::AllocationPageClass::Page64KiB: return 64ull * 1024ull;
    case trace::AllocationPageClass::Page2MiB: return 2ull * 1024ull * 1024ull;
    case trace::AllocationPageClass::Page512MiB: return 512ull * 1024ull * 1024ull;
    case trace::AllocationPageClass::Unknown: return kBaseAlignment;
  }
  return kBaseAlignment;
}

struct Keyed {
  std::uint32_t ordinal;
  const CaptureAllocation* observation;
};

bool keyed_before(const Keyed& a, const Keyed& b) {
  if (a.observation->space != b.observation->space) {
    return a.observation->space < b.observation->space;
  }
  if (a.observation->length != b.observation->length) {
    return a.observation->length < b.observation->length;
  }
  if (a.observation->mapping_kind != b.observation->mapping_kind) {
    return a.observation->mapping_kind < b.observation->mapping_kind;
  }
  if (a.observation->page_class != b.observation->page_class) {
    return a.observation->page_class < b.observation->page_class;
  }
  return a.ordinal < b.ordinal;
}

bool range_before(const AllocationLayout::Range& a, const AllocationLayout::Range& b) {
  if (a.device_base != b.device_base) {
    return a.device_base < b.device_base;
  }
  return a.live_from < b.live_from;
}

}  // namespace

AllocationLayout assign_allocation_layout(const std::vector<CaptureAllocation>& observed) {
  AllocationLayout layout;
  layout.longest = 0;

  std::vector<Keyed> keyed;
  keyed.reserve(observed.size());
  for (std::size_t i = 0; i < observed.size(); ++i) {
    Keyed entry;
    entry.ordinal = static_cast<std::uint32_t>(i);
    entry.observation = &observed[i];
    keyed.push_back(entry);
  }
  std::sort(keyed.begin(), keyed.end(), keyed_before);

  layout.rows.reserve(keyed.size());
  layout.ranges.reserve(keyed.size());
  std::uint64_t next = kFirstBase;
  for (std::size_t i = 0; i < keyed.size(); ++i) {
    const CaptureAllocation& observation = *keyed[i].observation;
    const std::uint64_t base = round_up(
        next, allocation_alignment(observation.page_class));

    trace::AllocationInput row;
    row.space = observation.space;
    row.logical_base = base;
    row.length = observation.length;
    row.mapping_kind = observation.mapping_kind;
    row.page_class = observation.page_class;
    layout.rows.push_back(row);

    AllocationLayout::Range range;
    range.device_base = observation.device_base;
    range.length = observation.length;
    range.live_from = observation.live_from;
    range.live_to = observation.live_to;
    // The identifier is the row index here and stays the row index in the
    // container: the builder sorts allocations by (space, logical_base, length,
    // mapping kind, page class). The unique logical bases were assigned in
    // ascending order within ascending space, so that sort is the order the rows
    // are already in. This is the
    // one place the two orders are asserted to agree, and it holds because the
    // assignment above was written to make it hold rather than by coincidence.
    range.allocation_id = static_cast<std::uint32_t>(i);
    layout.ranges.push_back(range);

    if (observation.length > layout.longest) {
      layout.longest = observation.length;
    }
    next = base + observation.length;
  }

  std::sort(layout.ranges.begin(), layout.ranges.end(), range_before);
  return layout;
}

bool locate_address(const AllocationLayout& layout, std::uint32_t launch_index, AddressTime when,
                    std::uint64_t device_address, std::uint32_t* allocation_id,
                    std::uint64_t* offset) {
  if (layout.ranges.empty()) {
    return false;
  }

  AllocationLayout::Range probe;
  probe.device_base = device_address;
  probe.length = 0;
  probe.live_from = 0;
  probe.live_to = 0;
  probe.allocation_id = 0;
  // The first range that begins past the address; every candidate is before it.
  std::size_t index = static_cast<std::size_t>(
      std::upper_bound(layout.ranges.begin(), layout.ranges.end(), probe,
                       [](const AllocationLayout::Range& a, const AllocationLayout::Range& b) {
                         return a.device_base < b.device_base;
                       }) -
      layout.ranges.begin());

  while (index > 0) {
    --index;
    const AllocationLayout::Range& range = layout.ranges[index];
    if (device_address - range.device_base >= layout.longest) {
      // Every earlier range begins at least this far below the address and is
      // at most this long, so none of them can contain it.
      return false;
    }
    const bool contains = device_address - range.device_base < range.length;
    const bool freed_before = when == AddressTime::DuringLaunch
                                  ? launch_index >= range.live_to
                                  : launch_index > range.live_to;
    const bool live =
        launch_index >= range.live_from && (range.live_to == kAlwaysLive || !freed_before);
    if (contains && live) {
      if (allocation_id != nullptr) {
        *allocation_id = range.allocation_id;
      }
      if (offset != nullptr) {
        *offset = device_address - range.device_base;
      }
      return true;
    }
  }
  return false;
}

}  // namespace tracer
}  // namespace nvarchsim
