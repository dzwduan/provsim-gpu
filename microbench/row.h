#ifndef NVARCHSIM_MICROBENCH_ROW_H
#define NVARCHSIM_MICROBENCH_ROW_H

#include "harness.cuh"

// The compiled half of the row contract stated in include/validate/
// bench_manifest.h. A manifest names an entry and a list of kernel symbols; this
// is what those names resolve to.
//
//     microbench/rows/<row>.cu   defines the kernels and one accessor below
//     microbench/rows.cu         collects the accessors into one table
//     microbench/main.cu         cross-checks the table against the manifests
//
// The launcher is a function per kernel rather than a kernel pointer, because
// the shared-memory reservation is set on the kernel and not on the launch: a
// kernel asking for more than 48 KB of dynamic shared memory has to be opted in
// with cudaFuncSetAttribute first, and a table of bare pointers would leave that
// step to each caller.

struct BenchLaunch {
  int blocks;
  int threads;
  unsigned dynamic_shared_bytes;  // the reservation that forces one CTA per SM
};

typedef cudaError_t (*BenchLaunchFn)(const BenchLaunch&, const RegionOutput&);

struct BenchPointCode {
  const char* symbol;  // exactly the kernel's name in the SASS listing
  BenchLaunchFn launch;
};

struct BenchRowCode {
  const char* entry;  // matches row.entry in the manifest
  const BenchPointCode* points;
  unsigned point_count;
};

// The one table. main.cu compares it with the manifests in both directions.
const BenchRowCode* microbench_row_table(unsigned* count);

template <typename KernelType>
inline cudaError_t nvarchsim_launch(KernelType kernel, const BenchLaunch& launch,
                                    const RegionOutput& out) {
  const cudaError_t opted_in = cudaFuncSetAttribute(
      kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
      static_cast<int>(launch.dynamic_shared_bytes));
  if (opted_in != cudaSuccess) {
    return opted_in;
  }
  kernel<<<launch.blocks, launch.threads, launch.dynamic_shared_bytes>>>(out);
  return cudaGetLastError();
}

#endif  // NVARCHSIM_MICROBENCH_ROW_H
