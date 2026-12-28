#include "model/memory_coalescer.h"

namespace nvarchsim {
namespace model {

namespace {

bool line_precedes(const CoalescedLine& line, const CoalescedLine& other) {
  if (line.allocation_id != other.allocation_id) {
    return line.allocation_id < other.allocation_id;
  }
  return line.offset < other.offset;
}

bool line_equals(const CoalescedLine& line, const CoalescedLine& other) {
  return line.allocation_id == other.allocation_id && line.offset == other.offset;
}

}  // namespace

std::size_t coalesce_lines(std::uint32_t line_bytes, std::uint32_t sector_bytes,
                           std::uint32_t access_bytes, const trace::LaneAddress* lanes,
                           std::size_t lane_count, CoalescedLine* out) {
  std::size_t written = 0;
  for (std::size_t i = 0; i < lane_count; ++i) {
    const std::uint64_t first_line = (lanes[i].offset / line_bytes) * line_bytes;
    const std::uint64_t last_byte = lanes[i].offset + access_bytes - 1u;
    const std::uint64_t last_line = (last_byte / line_bytes) * line_bytes;
    for (std::uint64_t line_offset = first_line; line_offset <= last_line;
         line_offset += line_bytes) {
      CoalescedLine line;
      line.allocation_id = lanes[i].allocation_id;
      line.offset = line_offset;
      line.sector_mask = 0;
      const std::uint64_t covered_first =
          lanes[i].offset > line_offset ? lanes[i].offset : line_offset;
      const std::uint64_t line_end = line_offset + line_bytes - 1u;
      const std::uint64_t covered_last = last_byte < line_end ? last_byte : line_end;
      const std::uint32_t first_sector =
          static_cast<std::uint32_t>((covered_first - line_offset) / sector_bytes);
      const std::uint32_t last_sector =
          static_cast<std::uint32_t>((covered_last - line_offset) / sector_bytes);
      for (std::uint32_t sector = first_sector; sector <= last_sector; ++sector) {
        line.sector_mask = static_cast<std::uint8_t>(line.sector_mask | (1u << sector));
      }

      std::size_t at = 0;
      while (at < written && line_precedes(out[at], line)) {
        ++at;
      }
      if (at < written && line_equals(out[at], line)) {
        out[at].sector_mask =
            static_cast<std::uint8_t>(out[at].sector_mask | line.sector_mask);
        continue;
      }
      for (std::size_t back = written; back > at; --back) {
        out[back] = out[back - 1];
      }
      out[at] = line;
      ++written;
    }
  }
  return written;
}

std::uint32_t shared_conflict_degree(std::uint32_t bank_count, std::uint32_t bank_bytes,
                                     const trace::LaneAddress* lanes, std::size_t lane_count) {
  std::uint32_t degree = 0;

  // One pass per distinct bank. The outer loop enters its body only for the
  // first lane of a bank, and the inner loops visit only lanes of that bank, so
  // the total work is the sum over banks of the square of the lanes in each,
  // which for a 32-lane warp is at most 1024 comparisons and is reached only by
  // the 32-way conflict.
  for (std::size_t i = 0; i < lane_count; ++i) {
    const std::uint64_t bank = (lanes[i].offset / bank_bytes) % bank_count;

    bool bank_already_counted = false;
    for (std::size_t before = 0; before < i; ++before) {
      if ((lanes[before].offset / bank_bytes) % bank_count == bank) {
        bank_already_counted = true;
        break;
      }
    }
    if (bank_already_counted) {
      continue;
    }

    // The cost of this bank is the number of distinct words it must supply.
    // Lanes at one word are one supply and cost one cycle, which is the
    // broadcast exception; counting lanes instead of distinct words is the
    // implementation that loses it.
    std::uint32_t distinct_words = 0;
    for (std::size_t k = i; k < lane_count; ++k) {
      if ((lanes[k].offset / bank_bytes) % bank_count != bank) {
        continue;
      }
      const std::uint64_t word = lanes[k].offset / bank_bytes;
      bool word_already_counted = false;
      for (std::size_t before = i; before < k; ++before) {
        if ((lanes[before].offset / bank_bytes) % bank_count != bank) {
          continue;
        }
        if (lanes[before].offset / bank_bytes == word &&
            lanes[before].allocation_id == lanes[k].allocation_id) {
          word_already_counted = true;
          break;
        }
      }
      if (!word_already_counted) {
        ++distinct_words;
      }
    }

    if (distinct_words > degree) {
      degree = distinct_words;
    }
  }

  return degree;
}

}  // namespace model
}  // namespace nvarchsim
