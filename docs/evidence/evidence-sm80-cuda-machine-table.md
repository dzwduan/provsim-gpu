# SM80 execution rows without an independent source

The former content of this file was removed because its source is not
redistributable.

The following `config/sm_core_sm80.txt` keys therefore have no independent
documented source. Their current values are pending replacement by an A800
measurement or a public source:

```text
sm.pipe.special_function.latency
sm.pipe.double_precision.interval
sm.pipe.double_precision.latency
sm.latency.opcode_108.cycles
sm.latency.opcode_109.cycles
sm.pipe.uniform.interval
```

The A800-measured execution rows (FMA, ALU and the MUFU interval) are recorded
in `docs/validation/measurements-sm80.md`.
