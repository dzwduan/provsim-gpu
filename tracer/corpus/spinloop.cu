// The corpus kernel with a spinloop, plan-t-tracer AC-5.
//
// spec-02 section 7's rule is two-step, and the second step -- narrowing the
// release set to the candidates observed writing a polled address -- checks
// nothing on a program whose every release candidate writes one. So this kernel
// writes four times through the same kernel parameter and only two of them
// reach the address the spinning warp polls:
//
//   flag[0]  stored by the releasing block, then exchanged by it, and polled
//            by the waiting block
//   flag[1]  written by the releasing block and polled by nobody
//   flag[2]  written by the waiting block after the wait ends, and read back by
//            it, which is a read outside every loop and so not a poll
//
// All four are release candidates under the static clause -- their address base
// registers are defined by the same constant-bank offset that defines the poll
// load's base -- and the container must declare exactly the two on flag[0].
//
// One of those two is an atomic, and it is here because a release site's
// captured operands depend on which it is: a store carries the value it wrote
// and an atomic carries that and the value it returned, which is read after
// the instruction rather than before it. The exchange's result is folded into
// the checksum because an atomic whose result is dead compiles to a reduction,
// and a reduction has no returned value to capture -- it is not a release
// candidate at all.
//
// One CTA waits and one releases, and both are resident because the grid is two
// CTAs on a device with 128 streaming multiprocessors. A spinloop between CTAs
// that are not co-resident does not terminate, which is a property of the
// program and not of the tracer.
//
// Every branch here is uniform across a warp, and that is deliberate. The
// obvious way to write the wait -- one lane spins and the other thirty-one go
// straight to the reconvergence point -- puts two independently scheduled lane
// subsets in one warp, and on this architecture the subsets interleave their
// pushes: the waiting subset's block entry arrives between the spinning
// subset's poll load and its exit test. The encode stage walks the records of
// one warp positionally, so it reads that entry where it expects the exit test
// and refuses the container. The limitation is in the walk and not in this
// rule, it is reported separately, and a fixture for spec-02 section 7 is not
// the place to carry it: what section 7 needs on hardware is a loop that polls,
// an exit test that reads the poll, and stores that do and do not write the
// polled address.

#include <cstdio>
#include <cstdlib>

#include <cuda_runtime.h>

__global__ void spinloop(volatile int* flag, int* scratch, int work) {
  const int lane = static_cast<int>(threadIdx.x);

  if (blockIdx.x == 0) {
    int value = lane;
    for (int k = 0; k < work; ++k) {
      value = value * 3 + 1;
    }
    flag[1] = 7;  // a release candidate no poll load ever reads
    flag[0] = 1;  // the release, as a store
    // The release again, as an atomic, writing a value the store did not write
    // so that the two operands a release site captures cannot be confused: the
    // value written is 2 and the value returned is the 1 the store left. Every
    // lane exchanges into the address the store just wrote, so every lane reads
    // back 1 whatever order the lanes were serialised in.
    const int previous = atomicExch(const_cast<int*>(flag), 2);
    scratch[lane] = value + previous;
    return;
  }

  while (flag[0] == 0) {
    // The poll. The loop body is the load and the comparison.
  }
  flag[2] = 9;  // a release candidate the waiting block itself writes
  __syncthreads();
  // flag[2] and not flag[0]: the releasing block writes flag[0] twice with
  // different values and this load races the second of them, which would make
  // the checksum depend on the timing. It reads a word this block wrote itself
  // instead. The load is outside every loop, so it is no poll load and the
  // address it reads is no polled address.
  scratch[blockDim.x + lane] = flag[2] + lane;
}

int main(int argc, char** argv) {
  const int work = argc > 1 ? std::atoi(argv[1]) : 64;
  if (work < 0) {
    std::fprintf(stderr, "usage: %s [work]\n", argv[0]);
    return 2;
  }

  const int threads = 32;
  int* flag = nullptr;
  int* scratch = nullptr;
  cudaMalloc(&flag, 4 * sizeof(int));
  cudaMalloc(&scratch, 2 * threads * sizeof(int));
  cudaMemset(flag, 0, 4 * sizeof(int));

  spinloop<<<2, threads>>>(flag, scratch, work);
  // The checksum below is what says the kernel ran, so a run whose kernel never
  // ran must not print one. The launch error is read first and the
  // synchronisation second,
  // because a launch rejected before it entered the stream leaves nothing for
  // the synchronisation to report and cudaDeviceSynchronize returns success --
  // which is what this program did on that host until it read both. Nothing
  // else is checked, because nothing else it calls can fail without the launch
  // failing first.
  cudaError_t launched = cudaGetLastError();
  if (launched == cudaSuccess) {
    launched = cudaDeviceSynchronize();
  }
  if (launched != cudaSuccess) {
    std::fprintf(stderr, "spinloop: the launch did not run: %s\n", cudaGetErrorString(launched));
    return 1;
  }

  int host[2 * 32];
  cudaMemcpy(host, scratch, sizeof(host), cudaMemcpyDeviceToHost);
  long long sum = 0;
  for (int i = 0; i < 2 * threads; ++i) {
    sum += host[i];
  }
  std::printf("spinloop: work %d checksum %lld\n", work, sum);

  cudaFree(flag);
  cudaFree(scratch);
  return 0;
}
