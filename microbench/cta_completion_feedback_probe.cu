// Measures whether later CTA placement follows controlled completion feedback.
// The first entry-ticket CTA coordinates the experiment from inside the same
// launch so no host action or second kernel changes the CWD launch state.

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

struct ProbeControl {
  std::uint32_t next_entry_ticket;
  std::uint32_t ready_ctas;
  std::uint32_t next_completion_ticket;
  std::uint32_t finish;
  std::uint32_t fault;
};

struct CtaFeedbackStamp {
  std::uint32_t linear;
  std::uint32_t entry_ticket;
  std::uint32_t sm_entry;
  std::uint32_t sm_exit;
  std::uint32_t release_step;
  std::uint32_t completion_ticket;
  std::uint64_t timer_entry;
  std::uint64_t timer_exit;
};

namespace {

constexpr std::uint32_t kUnset = std::numeric_limits<std::uint32_t>::max();

// The controller reads a ticket-to-CTA entry published by another CTA and uses
// it as an index. A value outside the grid would make the release store address
// unrelated memory, so the controller stops the release schedule and reports
// this code instead of indexing with it.
constexpr std::uint32_t kFaultUnpublishedTicket = 1;

void require(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
    std::exit(1);
  }
}

__device__ __forceinline__ std::uint32_t read_smid() {
  std::uint32_t value;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(value) : : "memory");
  return value;
}

__device__ __forceinline__ std::uint64_t read_globaltimer() {
  std::uint64_t value;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(value) : : "memory");
  return value;
}

std::vector<std::uint32_t> make_release_order(const std::string& pattern,
                                              std::uint32_t first_wave,
                                              std::uint32_t steps) {
  std::vector<std::uint32_t> order;
  order.reserve(steps);
  if (pattern == "ascending") {
    for (std::uint32_t step = 0; step < steps; ++step) {
      order.push_back(step + 1);
    }
  } else if (pattern == "descending") {
    for (std::uint32_t step = 0; step < steps; ++step) {
      order.push_back(first_wave - 1 - step);
    }
  } else if (pattern == "alternating") {
    std::uint32_t low = 1;
    std::uint32_t high = first_wave - 1;
    while (order.size() < steps) {
      order.push_back(low++);
      if (order.size() < steps) {
        order.push_back(high--);
      }
    }
  } else if (pattern == "spread") {
    if (steps == 1) {
      order.push_back(first_wave / 2);
    } else {
      for (std::uint32_t step = 0; step < steps; ++step) {
        const std::uint64_t scaled =
            static_cast<std::uint64_t>(step) * (first_wave - 2);
        order.push_back(1 + static_cast<std::uint32_t>(scaled / (steps - 1)));
      }
    }
  } else {
    return {};
  }
  return order;
}

}  // namespace

extern "C" __global__ void cta_completion_feedback_probe(
    ProbeControl* control,
    CtaFeedbackStamp* stamps,
    std::uint32_t* ticket_to_linear,
    std::uint32_t* release_steps,
    const std::uint32_t* release_order,
    std::uint64_t* command_timers,
    std::uint32_t first_wave,
    std::uint32_t steps,
    std::uint32_t batch_size,
    std::uint64_t completion_delay_cycles) {
  const std::uint32_t linear = blockIdx.x;
  const bool leader = threadIdx.x == 0;
  std::uint32_t entry_ticket = 0;

  if (leader) {
    CtaFeedbackStamp stamp = {};
    stamp.linear = linear;
    stamp.entry_ticket = atomicAdd(&control->next_entry_ticket, 1u);
    stamp.sm_entry = read_smid();
    stamp.sm_exit = kUnset;
    stamp.release_step = 0;
    stamp.completion_ticket = kUnset;
    stamp.timer_entry = read_globaltimer();
    stamp.timer_exit = 0;
    entry_ticket = stamp.entry_ticket;
    stamps[linear] = stamp;
    ticket_to_linear[stamp.entry_ticket] = linear;
    __threadfence();
    atomicAdd(&control->ready_ctas, 1u);
  }
  __syncthreads();

  if (leader) {
    std::uint32_t release_step = 0;
    if (entry_ticket == 0) {
      const std::uint32_t grid_total = first_wave + steps;
      volatile std::uint32_t* ready = &control->ready_ctas;
      volatile const std::uint32_t* published_linear = ticket_to_linear;
      while (*ready < first_wave) {
      }
      // Acquire half of the entry publication. Every ready increment is
      // preceded by the publishing CTA's release fence, so this fence orders
      // the ticket table reads below after all first-wave entry stores. The
      // table itself is read through a volatile pointer because it is written
      // by other CTAs and a cacheable load may be hoisted or served locally.
      __threadfence();
      std::uint32_t fault = 0;
      for (std::uint32_t batch_begin = 0; batch_begin < steps && fault == 0;
           batch_begin += batch_size) {
        const std::uint32_t batch_end =
            batch_begin + batch_size < steps ? batch_begin + batch_size : steps;
        for (std::uint32_t step = batch_begin; step < batch_end; ++step) {
          const std::uint32_t target_ticket = release_order[step];
          const std::uint32_t target_linear = published_linear[target_ticket];
          if (target_linear >= grid_total) {
            fault = kFaultUnpublishedTicket;
            break;
          }
          command_timers[step] = read_globaltimer();
          __threadfence();
          atomicExch(&release_steps[target_linear], step + 1);
        }
        if (fault != 0) {
          break;
        }
        while (*ready < first_wave + batch_end) {
        }
      }
      // Publishing the fault before finish, and finishing unconditionally,
      // keeps every held CTA able to reach its exit barrier on this path.
      control->fault = fault;
      __threadfence();
      atomicExch(&control->finish, 1u);
    } else {
      volatile std::uint32_t* finish = &control->finish;
      volatile std::uint32_t* selected_release = &release_steps[linear];
      while ((release_step = *selected_release) == 0 && *finish == 0) {
      }
    }

    if (release_step != 0 && batch_size > 1 && completion_delay_cycles != 0) {
      const std::uint32_t rank = (release_step - 1) % batch_size;
      const std::uint64_t delay =
          static_cast<std::uint64_t>(batch_size - 1 - rank) *
          completion_delay_cycles;
      const std::uint64_t began = clock64();
      while (clock64() - began < delay) {
      }
    }

    CtaFeedbackStamp stamp = stamps[linear];
    stamp.sm_exit = read_smid();
    stamp.timer_exit = read_globaltimer();
    if (release_step != 0) {
      stamp.release_step = release_step;
      stamp.completion_ticket =
          atomicAdd(&control->next_completion_ticket, 1u);
    }
    stamps[linear] = stamp;
    __threadfence();
  }
  __syncthreads();
}

int main(int argc, char** argv) {
  if (argc != 6) {
    std::fprintf(
        stderr,
        "usage: cta-completion-feedback-probe <resident-capacity> <steps> "
        "<batch-size> <ascending|descending|alternating|spread> "
        "<completion-delay-cycles>\n");
    return 2;
  }

  const std::uint32_t requested_capacity =
      static_cast<std::uint32_t>(std::strtoul(argv[1], nullptr, 10));
  const std::uint32_t steps =
      static_cast<std::uint32_t>(std::strtoul(argv[2], nullptr, 10));
  const std::uint32_t batch_size =
      static_cast<std::uint32_t>(std::strtoul(argv[3], nullptr, 10));
  const std::string pattern = argv[4];
  const std::uint64_t completion_delay_cycles = std::strtoull(argv[5], nullptr, 10);
  if (requested_capacity == 0 || steps == 0 || batch_size == 0 ||
      batch_size > steps) {
    std::fprintf(stderr, "capacity, steps and batch size must be positive\n");
    return 2;
  }

  cudaDeviceProp properties = {};
  require(cudaGetDeviceProperties(&properties, 0), "cudaGetDeviceProperties");
  require(cudaFuncSetAttribute(
              cta_completion_feedback_probe,
              cudaFuncAttributeMaxDynamicSharedMemorySize,
              static_cast<int>(properties.sharedMemPerBlockOptin)),
          "cudaFuncSetAttribute max dynamic shared");

  constexpr std::uint32_t kThreads = 128;
  std::size_t dynamic_shared_bytes = 0;
  int resident_capacity = 0;
  bool capacity_found = false;
  for (std::size_t bytes = 0;
       bytes <= static_cast<std::size_t>(properties.sharedMemPerBlockOptin);
       bytes += 128) {
    int capacity = 0;
    require(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &capacity, cta_completion_feedback_probe, kThreads, bytes),
            "cudaOccupancyMaxActiveBlocksPerMultiprocessor");
    if (capacity == static_cast<int>(requested_capacity)) {
      dynamic_shared_bytes = bytes;
      resident_capacity = capacity;
      capacity_found = true;
      break;
    }
  }
  if (!capacity_found) {
    std::fprintf(stderr, "cannot realize requested resident capacity %u\n",
                 requested_capacity);
    return 2;
  }

  const std::uint64_t first_wave64 =
      static_cast<std::uint64_t>(properties.multiProcessorCount) *
      static_cast<std::uint32_t>(resident_capacity);
  if (first_wave64 > std::numeric_limits<std::uint32_t>::max() ||
      steps >= first_wave64) {
    std::fprintf(stderr,
                 "steps must be smaller than the first resident wave\n");
    return 2;
  }
  const std::uint32_t first_wave = static_cast<std::uint32_t>(first_wave64);
  const std::uint32_t grid_total = first_wave + steps;
  const std::vector<std::uint32_t> host_release_order =
      make_release_order(pattern, first_wave, steps);
  // Duplicates need not be adjacent in the emitted order, so uniqueness is
  // decided on a sorted copy. Ticket 0 is the controller and can never be
  // released; a target outside the first wave is not resident to release.
  std::vector<std::uint32_t> sorted_order = host_release_order;
  std::sort(sorted_order.begin(), sorted_order.end());
  if (host_release_order.size() != steps ||
      std::adjacent_find(sorted_order.begin(), sorted_order.end()) !=
          sorted_order.end() ||
      sorted_order.front() == 0 || sorted_order.back() >= first_wave) {
    std::fprintf(stderr,
                 "release pattern is unknown, repeats a target, or selects the "
                 "controller or a non-resident CTA\n");
    return 2;
  }

  ProbeControl* device_control = nullptr;
  CtaFeedbackStamp* device_stamps = nullptr;
  std::uint32_t* device_ticket_to_linear = nullptr;
  std::uint32_t* device_release_steps = nullptr;
  std::uint32_t* device_release_order = nullptr;
  std::uint64_t* device_command_timers = nullptr;
  require(cudaMalloc(&device_control, sizeof(*device_control)),
          "cudaMalloc control");
  require(cudaMalloc(&device_stamps, grid_total * sizeof(*device_stamps)),
          "cudaMalloc stamps");
  require(cudaMalloc(&device_ticket_to_linear,
                     grid_total * sizeof(*device_ticket_to_linear)),
          "cudaMalloc ticket_to_linear");
  require(cudaMalloc(&device_release_steps,
                     grid_total * sizeof(*device_release_steps)),
          "cudaMalloc release_steps");
  require(cudaMalloc(&device_release_order,
                     steps * sizeof(*device_release_order)),
          "cudaMalloc release_order");
  require(cudaMalloc(&device_command_timers,
                     steps * sizeof(*device_command_timers)),
          "cudaMalloc command_timers");
  require(cudaMemset(device_control, 0, sizeof(*device_control)),
          "cudaMemset control");
  require(cudaMemset(device_stamps, 0xff,
                     grid_total * sizeof(*device_stamps)),
          "cudaMemset stamps");
  require(cudaMemset(device_ticket_to_linear, 0xff,
                     grid_total * sizeof(*device_ticket_to_linear)),
          "cudaMemset ticket_to_linear");
  require(cudaMemset(device_release_steps, 0,
                     grid_total * sizeof(*device_release_steps)),
          "cudaMemset release_steps");
  require(cudaMemcpy(device_release_order, host_release_order.data(),
                     steps * sizeof(host_release_order[0]),
                     cudaMemcpyHostToDevice),
          "cudaMemcpy release_order");
  require(cudaMemset(device_command_timers, 0,
                     steps * sizeof(*device_command_timers)),
          "cudaMemset command_timers");

  cta_completion_feedback_probe<<<grid_total, kThreads, dynamic_shared_bytes>>>(
      device_control, device_stamps, device_ticket_to_linear,
      device_release_steps, device_release_order, device_command_timers,
      first_wave, steps, batch_size, completion_delay_cycles);
  require(cudaGetLastError(), "cta_completion_feedback_probe launch");
  require(cudaDeviceSynchronize(), "cta_completion_feedback_probe");

  ProbeControl control = {};
  std::vector<CtaFeedbackStamp> stamps(grid_total);
  std::vector<std::uint64_t> command_timers(steps);
  require(cudaMemcpy(&control, device_control, sizeof(control),
                     cudaMemcpyDeviceToHost),
          "cudaMemcpy control");
  require(cudaMemcpy(stamps.data(), device_stamps,
                     stamps.size() * sizeof(stamps[0]),
                     cudaMemcpyDeviceToHost),
          "cudaMemcpy stamps");
  require(cudaMemcpy(command_timers.data(), device_command_timers,
                     command_timers.size() * sizeof(command_timers[0]),
                     cudaMemcpyDeviceToHost),
          "cudaMemcpy command_timers");

  std::vector<const CtaFeedbackStamp*> by_ticket(grid_total, nullptr);
  std::vector<const CtaFeedbackStamp*> by_release_step(steps, nullptr);
  for (const CtaFeedbackStamp& stamp : stamps) {
    if (stamp.entry_ticket < by_ticket.size()) {
      by_ticket[stamp.entry_ticket] = &stamp;
    }
    if (stamp.release_step > 0 && stamp.release_step <= steps) {
      by_release_step[stamp.release_step - 1] = &stamp;
    }
  }

  std::printf(
      "# schema=2 requested_capacity=%u resident_capacity=%d "
      "dynamic_shared_bytes=%zu sm_count=%d first_wave_ctas=%u "
      "grid_total=%u steps=%u batch_size=%u pattern=%s "
      "completion_delay_cycles=%llu probe_fault=%u\n",
      requested_capacity, resident_capacity, dynamic_shared_bytes,
      properties.multiProcessorCount, first_wave, grid_total, steps, batch_size,
      pattern.c_str(),
      static_cast<unsigned long long>(completion_delay_cycles), control.fault);
  std::printf("# stamps\n");
  std::printf(
      "linear,entry_ticket,sm_entry,sm_exit,release_step,completion_ticket,"
      "timer_entry,timer_exit\n");
  for (const CtaFeedbackStamp& stamp : stamps) {
    std::printf("%u,%u,%u,%u,%u,%u,%llu,%llu\n", stamp.linear,
                stamp.entry_ticket, stamp.sm_entry, stamp.sm_exit,
                stamp.release_step, stamp.completion_ticket,
                static_cast<unsigned long long>(stamp.timer_entry),
                static_cast<unsigned long long>(stamp.timer_exit));
  }

  std::printf("# pairs\n");
  std::printf(
      "step,batch,command_timer,target_ticket,target_linear,target_sm_entry,"
      "target_sm_exit,target_timer_exit,target_completion_ticket,"
      "follower_ticket,follower_linear,follower_sm_entry,"
      "follower_timer_entry,reused_sm\n");
  if (control.fault != 0) {
    std::fprintf(stderr,
                 "probe stopped its release schedule with fault %u\n",
                 control.fault);
    return 1;
  }
  for (std::uint32_t step = 0; step < steps; ++step) {
    const CtaFeedbackStamp* target = by_release_step[step];
    const CtaFeedbackStamp* follower = by_ticket[first_wave + step];
    if (target == nullptr || follower == nullptr) {
      std::fprintf(stderr, "probe produced an incomplete release/admission pair\n");
      return 1;
    }
    std::printf(
        "%u,%u,%llu,%u,%u,%u,%u,%llu,%u,%u,%u,%u,%llu,%u\n",
        step + 1, step / batch_size,
        static_cast<unsigned long long>(command_timers[step]),
        target->entry_ticket, target->linear, target->sm_entry,
        target->sm_exit,
        static_cast<unsigned long long>(target->timer_exit),
        target->completion_ticket, follower->entry_ticket, follower->linear,
        follower->sm_entry,
        static_cast<unsigned long long>(follower->timer_entry),
        target->sm_exit == follower->sm_entry ? 1u : 0u);
  }

  cudaFree(device_command_timers);
  cudaFree(device_release_order);
  cudaFree(device_release_steps);
  cudaFree(device_ticket_to_linear);
  cudaFree(device_stamps);
  cudaFree(device_control);
  return 0;
}
