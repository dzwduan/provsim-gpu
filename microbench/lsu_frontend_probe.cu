// RTX 4090 Ada LSU front-end probe.
//
// The compiler's control words normally space independent memory operations
// before they reach the hardware.  The companion patch tool changes only that
// stall field in a cubin, allowing this source to measure the hardware
// absorption window and address-service cadence.  The launcher loads the cubin
// through the Driver API so a patched image is executed verbatim.

#include <climits>
#include <cstdint>

constexpr int kRepetitions = 8;

__device__ __forceinline__ long long probe_clock() {
  long long value;
  asm volatile("mov.u64 %0, %%clock64;" : "=l"(value) : : "memory");
  return value;
}

template <int Loads>
__global__ void burst_ldg(long long* output, const float* source) {
  const int lane = static_cast<int>(threadIdx.x & 31u);
  const float* base = source + lane;
  float values[Loads > 0 ? Loads : 1];
  float accumulator = 0.0f;

  // Establish the same L1-resident input for every timed repetition.  The
  // memory fence prevents the compiler from reusing the warm loads.
#pragma unroll
  for (int index = 0; index < Loads; ++index) {
    float value;
    asm volatile("ld.global.ca.f32 %0, [%1];"
                 : "=f"(value)
                 : "l"(base + 32 * index)
                 : "memory");
    values[index] = value;
    accumulator += value;
  }

  long long best = LLONG_MAX;
#pragma unroll
  for (int repetition = 0; repetition < kRepetitions; ++repetition) {
    asm volatile("membar.gl;" ::: "memory");
    const long long begin = probe_clock();
#pragma unroll
    for (int index = 0; index < Loads; ++index) {
      asm volatile("ld.global.ca.f32 %0, [%1];"
                   : "=f"(values[index])
                   : "l"(base + 32 * index)
                   : "memory");
    }
    const long long end = probe_clock();
#pragma unroll
    for (int index = 0; index < Loads; ++index) {
      accumulator += values[index];
    }
    const long long elapsed = end - begin;
    if (elapsed < best) {
      best = elapsed;
    }
  }

  if (threadIdx.x == 0) {
    output[0] = best;
    output[1] = static_cast<long long>(accumulator);
  }
}

// Explicit instantiations keep one named entry per static footprint.  The
// launcher uses nvcc's stable Itanium names and the stored SASS is the final
// authority for instruction counts and control fields.
template __global__ void burst_ldg<0>(long long*, const float*);
template __global__ void burst_ldg<1>(long long*, const float*);
template __global__ void burst_ldg<2>(long long*, const float*);
template __global__ void burst_ldg<3>(long long*, const float*);
template __global__ void burst_ldg<4>(long long*, const float*);
template __global__ void burst_ldg<5>(long long*, const float*);
template __global__ void burst_ldg<6>(long long*, const float*);
template __global__ void burst_ldg<7>(long long*, const float*);
template __global__ void burst_ldg<8>(long long*, const float*);
template __global__ void burst_ldg<9>(long long*, const float*);
template __global__ void burst_ldg<10>(long long*, const float*);
template __global__ void burst_ldg<11>(long long*, const float*);
template __global__ void burst_ldg<12>(long long*, const float*);
template __global__ void burst_ldg<13>(long long*, const float*);
template __global__ void burst_ldg<14>(long long*, const float*);
template __global__ void burst_ldg<15>(long long*, const float*);
template __global__ void burst_ldg<16>(long long*, const float*);
template __global__ void burst_ldg<17>(long long*, const float*);
template __global__ void burst_ldg<18>(long long*, const float*);
template __global__ void burst_ldg<19>(long long*, const float*);
template __global__ void burst_ldg<20>(long long*, const float*);
template __global__ void burst_ldg<21>(long long*, const float*);
template __global__ void burst_ldg<22>(long long*, const float*);
template __global__ void burst_ldg<23>(long long*, const float*);
template __global__ void burst_ldg<24>(long long*, const float*);
template __global__ void burst_ldg<25>(long long*, const float*);
template __global__ void burst_ldg<26>(long long*, const float*);
template __global__ void burst_ldg<27>(long long*, const float*);
template __global__ void burst_ldg<28>(long long*, const float*);
template __global__ void burst_ldg<29>(long long*, const float*);
template __global__ void burst_ldg<30>(long long*, const float*);
template __global__ void burst_ldg<31>(long long*, const float*);
template __global__ void burst_ldg<32>(long long*, const float*);
