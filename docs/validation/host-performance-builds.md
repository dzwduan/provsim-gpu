# Host-performance build lanes

Status: inline statistics and explicit IPO/native/PGO lanes are implemented and
validated on `ssh 4090`.

## Hot statistics

`SmStats` now stores its fixed identifier set as:

```cpp
std::array<std::uint64_t, kIdCount>
```

`add()`, `count()`, `value()`, and `count_issue()` are header-inline integer
operations. Counter names are consulted only during final emission, where a
temporary named `engine::Counter` crosses the existing statistics sink seam.
The generic `engine::Counter` constructor/accessors are also header-inline, so
memory and engine counters no longer pay an out-of-line call per update.

The four fixed constant-cache fill records are a `std::array` rather than a
vector. This removes their allocation and makes the bound visible during LTO;
GCC 11 no longer emits the cross-unit `-Wstringop-overflow` false positive seen
with the dynamic vector.

## CMake options

All options default to `OFF`:

```text
NVARCHSIM_ENABLE_IPO
NVARCHSIM_PGO_GENERATE
NVARCHSIM_PGO_USE
NVARCHSIM_NATIVE_HOST
NVARCHSIM_PGO_DIR
```

IPO uses CMake's `CheckIPOSupported` and interprocedural-optimization property.
Native tuning selects `-march=native` on x86 and `-mcpu=native` on Arm. PGO is
currently a GCC lane. Generate and use are mutually exclusive; use requires an
existing directory containing `.gcda` data. The use flags retain untrained code
with `-fprofile-partial-training`; only the expected missing-profile warning is
disabled, while profile mismatch diagnostics remain errors.

The resolved IPO/native/PGO state, exact flags, and absolute profile directory
are written to `toolchain-identity.txt` and copied into the lane's
`provenance.txt`. The post-training profile-file count is added to provenance
after the tests run.

## Named lanes

The portable `core` lane keeps every option disabled. The host-performance
lanes disable CUDA and select:

```text
performance   IPO + native, PGO off
pgo-generate  IPO + native + profile generation
pgo-use       IPO + native + profile consumption
```

PGO generate and use run in the same build directory:

```bash
scripts/build-and-test.sh pgo-generate build-pgo
scripts/build-and-test.sh pgo-use build-pgo
```

The fixed training corpus is the complete 55-test portable CTest suite run by
`pgo-generate`. It is not selected or adjusted using workload MAPE. Partial
training is explicit because not every tool `main()` is invoked by that suite.

## Validation

The recorded `e22942c` lanes below ran on `ada-02.example` with GCC 11.4
and user-local LZ4/zstd dependencies under
`$HOME/.local/nvarchsim-deps/usr`:

| Lane | IPO | Native | PGO | Result |
|---|---|---|---|---|
| core | off | off | off | 54/54 pass |
| performance | on | `-march=native` | off | 54/54 pass |
| pgo-generate | on | `-march=native` | generate | 54/54 pass, 120 `.gcda` files |
| pgo-use | on | `-march=native` | use | 54/54 pass |

The later causality campaign added one portable test. The integrated
`601679f` performance lane and ada-01 CUDA-build lane both pass the current
55-test suite. The table remains the historical `e22942c` PGO record; its 120
`.gcda` files are not projected onto the newer corpus.

The final model compile line contains `-flto`, `-march=native`,
`-fprofile-use`, `-fprofile-correction`, and
`-fprofile-partial-training`; the final simulator link contains the LTO and PGO
use flags. Configure also rejects generate+use together and rejects use with an
empty profile directory.

After the original trace host recovered, the immutable SGEMM, SpMV, and Stencil
containers were copied to `4090` without recollection. The fixed reports are
under `$HOME/nvarchsim-cache-results-20260825/`.

Three sequential SGEMM replays on the same host isolate the build modes:

| Build | Sim cycles | Process s | Change from core |
|---|---:|---:|---:|
| portable core | 250386 | 151.13 | baseline |
| IPO + native | 250386 | 140.03 | -7.3% |
| PGO-use | 250386 | 133.82 | -11.5% |

The final portable SpMV replay takes 360.02 seconds and the PGO-use replay takes
325.24 seconds, a 9.7% reduction; both retain 1,379,559 cycles. The final
PGO-use Stencil replay takes 174.63 seconds and retains 2,976,889 cycles.

For every pair, a line-by-line report comparison is empty after removing only
container path and elapsed/rate fields. Comparisons against earlier snapshots
also remove only the explicitly documented host-work counters added since that
snapshot. No simulation, cache, memory, scheduler, or launch result changes.
These are single same-host runs, not a general performance distribution.
