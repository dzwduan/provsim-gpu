# Contributing to ProvSim

For setup instructions, see the [English](README.md) or [Chinese](README.zh-CN.md)
quick start. Source code and code comments use English. Update both READMEs
when a change affects setup, commands or supported targets.

## Check a change

Run the same portable build as CI from the repository root.

```sh
scripts/build-and-test.sh core build
git diff --check
```

During development, rebuild and run the relevant tests directly. For example,
the following commands exercise full-GPU replay.

```sh
cmake --build build --parallel
ctest --test-dir build -R '^model-gpu-replay-driver$' --output-on-failure
```

Include the commands you ran, their outcomes and any untested hardware paths
in the pull request. A useful bug report includes the revision, compiler,
target, ordered list of configuration files, command and diagnostic. A small
synthetic input helps others reproduce the issue.

## Model changes

Keep each hardware parameter beside its `.provenance` entry. Use the
[registered source tags](include/support/parameter_provenance.h) and record
the measurement or publication supporting a new value. Mark unmeasured
assumptions explicitly. Application error measures predictive performance.
Do not tune parameters to reduce workload MAPE.

For host optimizations, compare the same trace and configuration before and
after the change. Simulated cycles and non-timing counters should be identical.
For changes to simulated behavior, document the expected differences and the
independent experiment that motivates them.

## Sharing artifacts

Keep traces, profiler databases, downloaded dependencies, papers and generated
archives out of commits. Inspect reports for hostnames, account names, device
UUIDs, local paths and credentials before attaching them. Preserve the GPU
model, SM count, tool versions and source revision when anonymizing evidence.

The project uses the [Apache License 2.0](LICENSE). Include applicable license
and attribution information with any third-party material you contribute.
