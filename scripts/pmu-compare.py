#!/usr/bin/env python3
"""Compare aggregate simulator counters with an NCU kernel-counter lane.

The comparison is deliberately observational. It ranks discrepancies for the
next experiment, but never edits a simulator configuration or selects a timing
parameter from an error value.
"""

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
from typing import List, Optional, Tuple


class PmuError(RuntimeError):
    pass


@dataclass(frozen=True)
class CounterSpec:
    name: str
    unit: str
    hardware_terms: tuple[str, ...]
    simulator_alternatives: tuple[tuple[str, ...], ...]
    role: str
    note: str
    mismatch_status: Optional[str] = None


COUNTERS = (
    CounterSpec(
        "warp_instructions", "warp-instruction", ("smsp__inst_executed.sum",),
        (("gpu.sm.pmu.warp_instructions",), ("gpu.sm.instructions_issued",),
         ("sm.pmu.warp_instructions",)),
        "direct", "warp instruction count"),
    CounterSpec(
        "global_load_instructions", "warp-instruction",
        ("smsp__inst_executed_op_global_ld.sum",),
        (("gpu.sm.pmu.global_load_instructions",),
         ("sm.pmu.global_load_instructions",)),
        "direct", "LDG instruction count"),
    CounterSpec(
        "global_store_instructions", "warp-instruction",
        ("smsp__inst_executed_op_global_st.sum",),
        (("gpu.sm.pmu.global_store_instructions",),
         ("sm.pmu.global_store_instructions",)),
        "direct", "STG instruction count"),
    CounterSpec(
        "global_reduction_instructions", "warp-instruction",
        ("smsp__inst_executed_op_global_red.sum",),
        (("gpu.sm.pmu.global_reduction_instructions",),
         ("sm.pmu.global_reduction_instructions",)),
        "direct", "RED instruction count"),
    CounterSpec(
        "shared_load_instructions", "warp-instruction",
        ("smsp__inst_executed_op_shared_ld.sum",),
        (("gpu.sm.pmu.shared_load_instructions",),
         ("sm.pmu.shared_load_instructions",)),
        "direct", "LDS instruction count"),
    CounterSpec(
        "shared_store_instructions", "warp-instruction",
        ("smsp__inst_executed_op_shared_st.sum",),
        (("gpu.sm.pmu.shared_store_instructions",),
         ("sm.pmu.shared_store_instructions",)),
        "direct", "STS instruction count"),
    CounterSpec(
        "shared_atomic_instructions", "warp-instruction",
        ("smsp__inst_executed_op_shared_atom.sum",),
        (("gpu.sm.pmu.shared_atomic_instructions",),
         ("sm.pmu.shared_atomic_instructions",)),
        "direct", "ATOMS instruction count"),
    CounterSpec(
        "pipe_lsu_instructions", "warp-instruction",
        ("smsp__inst_executed_pipe_lsu.sum",),
        (("gpu.sm.pmu.pipe_lsu_instructions",),
         ("sm.pmu.pipe_lsu_instructions",)),
        "logical", "model resource bucket; NCU LSU also has a separate ADU view"),
    CounterSpec(
        "pipe_alu_instructions", "warp-instruction",
        ("smsp__inst_executed_pipe_alu.sum",),
        (("gpu.sm.pmu.pipe_alu_instructions",),
         ("sm.pmu.pipe_alu_instructions",)),
        "logical", "model resource bucket; physical IMAD placement is reported below"),
    CounterSpec(
        "pipe_fma_instructions", "warp-instruction",
        ("smsp__inst_executed_pipe_fma.sum",),
        (("gpu.sm.pmu.pipe_fma_instructions",),
         ("sm.pmu.pipe_fma_instructions",)),
        "logical", "model resource bucket; physical FMA placement is reported below"),
    CounterSpec(
        "pipe_fp64_instructions", "warp-instruction",
        ("smsp__inst_executed_pipe_fp64.sum",),
        (("gpu.sm.pmu.pipe_fp64_instructions",),
         ("sm.pmu.pipe_fp64_instructions",)),
        "logical", "model resource bucket"),
    CounterSpec(
        "pipe_tensor_instructions", "warp-instruction",
        ("smsp__inst_executed_pipe_tensor.sum",),
        (("gpu.sm.pmu.pipe_tensor_instructions",),
         ("sm.pmu.pipe_tensor_instructions",)),
        "logical", "model resource bucket"),
    CounterSpec(
        "pipe_cbu_instructions", "warp-instruction",
        ("smsp__inst_executed_pipe_cbu.sum",),
        (("gpu.sm.pmu.pipe_cbu_instructions",),
         ("sm.pmu.pipe_cbu_instructions",)),
        "logical", "model resource bucket; NCU CBU excludes some direct branches"),
    CounterSpec(
        "pipe_uniform_instructions", "warp-instruction",
        ("smsp__inst_executed_pipe_uniform.sum",),
        (("gpu.sm.pmu.pipe_uniform_instructions",),
         ("sm.pmu.pipe_uniform_instructions",)),
        "logical", "model resource bucket; NCU uniform attribution is incomplete for some opcodes"),
    CounterSpec(
        "hw_pipe_lsu_instructions", "warp-instruction",
        ("smsp__inst_executed_pipe_lsu.sum",),
        (("gpu.sm.pmu.hw_pipe_lsu_instructions",),),
        "direct", "Ada physical LSU observation taxonomy"),
    CounterSpec(
        "hw_pipe_adu_instructions", "warp-instruction",
        ("smsp__inst_executed_pipe_adu.sum",),
        (("gpu.sm.pmu.hw_pipe_adu_instructions",),),
        "direct", "Ada physical ADU observation taxonomy"),
    CounterSpec(
        "hw_pipe_alu_instructions", "warp-instruction",
        ("smsp__inst_executed_pipe_alu.sum",),
        (("gpu.sm.pmu.hw_pipe_alu_instructions",),),
        "direct", "Ada physical ALU observation taxonomy"),
    CounterSpec(
        "hw_pipe_fma_instructions", "warp-instruction",
        ("smsp__inst_executed_pipe_fma.sum",),
        (("gpu.sm.pmu.hw_pipe_fma_instructions",),),
        "direct", "Ada physical FMA observation taxonomy"),
    CounterSpec(
        "hw_pipe_fp64_instructions", "warp-instruction",
        ("smsp__inst_executed_pipe_fp64.sum",),
        (("gpu.sm.pmu.hw_pipe_fp64_instructions",),),
        "direct", "Ada physical FP64 observation taxonomy"),
    CounterSpec(
        "hw_pipe_tensor_instructions", "warp-instruction",
        ("smsp__inst_executed_pipe_tensor.sum",),
        (("gpu.sm.pmu.hw_pipe_tensor_instructions",),),
        "direct", "Ada physical tensor observation taxonomy"),
    CounterSpec(
        "hw_pipe_cbu_instructions", "warp-instruction",
        ("smsp__inst_executed_pipe_cbu.sum",),
        (("gpu.sm.pmu.hw_pipe_cbu_instructions",),),
        "direct", "NCU CBU excludes the direct-BRA count on the observed kernel",
        "attribution-gap"),
    CounterSpec(
        "hw_pipe_uniform_instructions", "warp-instruction",
        ("smsp__inst_executed_pipe_uniform.sum",),
        (("gpu.sm.pmu.hw_pipe_uniform_instructions",),),
        "direct", "NCU uniform attribution is incomplete for UIMAD on the observed kernel",
        "attribution-gap"),
    CounterSpec(
        "hw_pipe_xu_instructions", "warp-instruction",
        ("smsp__inst_executed_pipe_xu.sum",),
        (("gpu.sm.pmu.hw_pipe_xu_instructions",),),
        "direct", "Ada physical XU observation taxonomy"),
    CounterSpec(
        "l1_global_sectors", "sector",
        ("l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
         "l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum"),
        (("memory.two_level.l1-sector-hits", "memory.two_level.l1-sector-misses"),),
        "traffic", "model value is comparable only when non-global memory traffic is zero"),
    CounterSpec(
        "l2_total_sectors", "sector",
        ("lts__t_sectors_op_read.sum", "lts__t_sectors_op_write.sum"),
        (("memory.two_level.l2-sector-hits", "memory.two_level.l2-sector-misses"),),
        "scope", "NCU LTS totals include sources not represented by the data-cache model"),
    CounterSpec(
        "dram_bytes", "byte", ("dram__bytes_read.sum", "dram__bytes_write.sum"),
        (("memory.two_level.dram-bytes",),),
        "scope", "cache-state dependent; current NCU capture cannot establish a cold/warm boundary"),
    CounterSpec(
        "lg_throttle", "warp-cycle", ("smsp__warps_issue_stalled_lg_throttle.sum",),
        (("gpu.sm.blocked_memory_queue_full_warp_cycles",),),
        "diagnostic", "NCU reason attribution is not the model's sole-blocker attribution"),
    CounterSpec(
        "long_scoreboard", "warp-cycle",
        ("smsp__warps_issue_stalled_long_scoreboard.sum",),
        tuple(), "unmapped", "the simulator has no equivalent L1TEX scoreboard counter"),
    CounterSpec(
        "short_scoreboard", "warp-cycle",
        ("smsp__warps_issue_stalled_short_scoreboard.sum",),
        tuple(), "unmapped", "the simulator has no equivalent MIO scoreboard counter"),
)


def read_key_value_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        if " = " in raw and not raw.startswith("#"):
            key, value = raw.split(" = ", 1)
            values[key] = value
    return values


def number(value: object, label: str) -> float:
    if isinstance(value, bool):
        raise PmuError("%s is boolean" % label)
    try:
        parsed = float(str(value).replace(",", "").strip())
    except (TypeError, ValueError) as problem:
        raise PmuError("%s is not numeric: %r" % (label, value)) from problem
    if not math.isfinite(parsed):
        raise PmuError("%s is not finite" % label)
    return parsed


def load_ncu(path: Path) -> list[dict[str, object]]:
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as problem:
        raise PmuError("cannot load NCU JSON %s: %s" % (path, problem)) from problem
    if not isinstance(rows, list) or not rows:
        raise PmuError("NCU JSON must be a non-empty kernel array")
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or not isinstance(row.get("metrics"), dict):
            raise PmuError("NCU kernel %d has no metrics object" % index)
    return rows


def campaign_target(path: Path) -> dict[str, object]:
    try:
        campaign = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as problem:
        raise PmuError("cannot load campaign %s: %s" % (path, problem)) from problem
    target = campaign.get("target")
    if not isinstance(target, dict):
        raise PmuError("campaign has no target object")
    if not isinstance(target.get("hostname"), str) or not target["hostname"].strip():
        raise PmuError("campaign omits the measured hostname")
    if target.get("gpu") != "NVIDIA GeForce RTX 4090":
        raise PmuError("campaign target is not an RTX 4090")
    if str(target.get("compute_capability")) != "8.9" or int(target.get("sm_count", 0)) != 128:
        raise PmuError("campaign target is not CC 8.9 with 128 SMs")
    return target


def aggregate_hardware(kernels: List[dict[str, object]],
                       terms: Tuple[str, ...]) -> Tuple[Optional[float], List[str]]:
    total = 0.0
    missing: list[str] = []
    for index, kernel in enumerate(kernels):
        metrics = kernel["metrics"]
        assert isinstance(metrics, dict)
        for metric in terms:
            if metric not in metrics:
                missing.append("kernel %d: %s" % (index, metric))
                continue
            try:
                total += number(metrics[metric], "NCU %s kernel %d" % (metric, index))
            except PmuError:
                missing.append("kernel %d: %s (non-numeric)" % (index, metric))
    if missing:
        return (total if len(missing) < len(kernels) * len(terms) else None), missing
    return total, []


def simulator_value(values: dict[str, str],
                    alternatives: Tuple[Tuple[str, ...], ...]) -> Tuple[Optional[float], Optional[str]]:
    for expression in alternatives:
        if all(key in values for key in expression):
            return sum(number(values[key], "simulator %s" % key) for key in expression), \
                "+".join(expression)
    return None, None


def validate_simulator(values: dict[str, str]) -> list[str]:
    blockers: list[str] = []
    if values.get("sim.mode") != "full_gpu":
        blockers.append("simulator report is not full_gpu")
    if values.get("sim.target.sku") != "rtx4090":
        blockers.append("simulator target is not rtx4090")
    if values.get("sim.target.compute_capability") != "89":
        blockers.append("simulator target is not compute capability 89")
    if values.get("sim.target.sm_count") != "128":
        blockers.append("simulator target is not 128 SMs")
    if values.get("sim.modeled_sm_count") != "128":
        blockers.append("simulator does not model all 128 target SMs")
    if values.get("sim.finished") != "1":
        blockers.append("simulator did not finish")
    if values.get("sim.fault.identifier", "none") != "none":
        blockers.append("simulator fault: %s" % values.get("sim.fault.detail", "unknown"))
    return blockers


def compare(simulation: Path, ncu_path: Path, campaign: Path) -> dict[str, object]:
    target = campaign_target(campaign)
    simulator = read_key_value_file(simulation)
    kernels = load_ncu(ncu_path)
    blockers = validate_simulator(simulator)
    try:
        expected_launches = int(simulator.get("gpu.launches", ""))
    except ValueError:
        expected_launches = -1
    if expected_launches < 0:
        blockers.append("simulator report has no integer gpu.launches")
    elif expected_launches != len(kernels):
        blockers.append("launch count differs: simulator=%d ncu=%d" %
                        (expected_launches, len(kernels)))
    rows: list[dict[str, object]] = []
    for spec in COUNTERS:
        hardware, missing = aggregate_hardware(kernels, spec.hardware_terms)
        simulated, expression = simulator_value(simulator, spec.simulator_alternatives)
        status = "ok"
        signed_error = None
        absolute_error = None
        if hardware is None:
            status = "hardware-unavailable"
        elif missing:
            status = "hardware-partial"
        if simulated is None:
            status = "simulator-unavailable" if status == "ok" else status
        if spec.role == "unmapped":
            status = "unmapped"
        if (hardware is not None and simulated is not None and
                spec.role == "scope"):
            status = "scope-mismatch"
        if (hardware is not None and simulated is not None and
                spec.role == "diagnostic" and hardware != simulated):
            status = "diagnostic-mismatch"
        if (hardware is not None and simulated is not None and
                spec.role not in ("unmapped", "scope", "diagnostic")):
            if hardware == 0.0:
                if simulated == 0.0:
                    signed_error = 0.0
                    absolute_error = 0.0
                else:
                    status = "nonzero-simulator"
            else:
                signed_error = 100.0 * (simulated - hardware) / hardware
                absolute_error = abs(signed_error)
        if (spec.mismatch_status is not None and
                absolute_error is not None and absolute_error != 0.0):
            status = spec.mismatch_status
        if (spec.role == "logical" and absolute_error is not None and
                absolute_error != 0.0):
            status = "logical-bucket-diff"
        rows.append({
            "name": spec.name,
            "unit": spec.unit,
            "hardware_metric": "+".join(spec.hardware_terms),
            "hardware_value": int(hardware) if hardware is not None and hardware.is_integer() else hardware,
            "simulator_expression": expression,
            "simulator_value": int(simulated) if simulated is not None and simulated.is_integer() else simulated,
            "signed_error_percent": signed_error,
            "absolute_error_percent": absolute_error,
            "status": status,
            "role": spec.role,
            "note": spec.note,
            "mismatch_status": spec.mismatch_status,
            "missing_hardware": missing,
            "parameter_selector": False,
        })
    nonzero = sorted(
        (row for row in rows
         if row["status"] == "nonzero-simulator" and
         row["role"] in ("direct", "traffic")),
        key=lambda row: float(row["simulator_value"]), reverse=True)
    priority = sorted(
        (row for row in rows
         if row["absolute_error_percent"] is not None and
         row["absolute_error_percent"] > 0.0 and
         row["role"] in ("direct", "traffic") and row["status"] == "ok"),
        key=lambda row: float(row["absolute_error_percent"]), reverse=True)
    attribution_gaps = sorted(
        (row for row in rows if row["status"] == "attribution-gap"),
        key=lambda row: float(row["absolute_error_percent"]), reverse=True)
    scope_gaps = [row["name"] for row in rows if row["status"] == "scope-mismatch"]
    logical_gaps = sorted(
        (row for row in rows if row["status"] == "logical-bucket-diff"),
        key=lambda row: float(row["absolute_error_percent"]), reverse=True)
    return {
        "schema_version": 1,
        "target": target,
        "scope": "aggregate_full_gpu",
        "simulation": str(simulation),
        "ncu": str(ncu_path),
        "ncu_kernel_count": len(kernels),
        "blockers": blockers,
        "counters": rows,
        "priority_order": ([row["name"] for row in nonzero] +
                            [row["name"] for row in priority]),
        "nonzero_order": [row["name"] for row in nonzero],
        "attribution_gap_order": [row["name"] for row in attribution_gaps],
        "scope_gap_order": scope_gaps,
        "logical_gap_order": [row["name"] for row in logical_gaps],
        "parameter_transfer": False,
        "policy": "counter discrepancies rank experiments only; no config value is fitted",
    }


def write_outputs(directory: Path, report: dict[str, object]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "pmu-comparison.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    lines = [
        "# PMU comparison",
        "",
        "Target: `%s`, CC `%s`, `%s` SMs; scope: `%s`." % (
            report["target"].get("hostname"), report["target"].get("compute_capability"),
            report["target"].get("sm_count"), report["scope"]),
        "",
        "Parameter transfer: `no`. Counter error ranks the next experiment only.",
        "",
        "| Counter | Unit | Hardware | Simulator | Error % | Status | Role | Note |",
        "|---|---|---:|---:|---:|---|---|---|",
    ]
    for row in report["counters"]:
        error = "" if row["signed_error_percent"] is None else "%.3f" % row["signed_error_percent"]
        hardware = "" if row["hardware_value"] is None else str(row["hardware_value"])
        simulated = "" if row["simulator_value"] is None else str(row["simulator_value"])
        lines.append("| %s | %s | %s | %s | %s | %s | %s | %s |" %
                     (row["name"], row["unit"], hardware, simulated, error,
                      row["status"], row["role"], row["note"]))
    lines.extend(["", report["policy"], ""])
    if report["blockers"]:
        lines.extend(["Blockers:"] + ["- " + blocker for blocker in report["blockers"]] + [""])
    lines.append("Priority order: " + (", ".join(report["priority_order"]) or "none") + ".")
    lines.append("Zero-hardware nonzero-simulator: " +
                 (", ".join(report["nonzero_order"]) or "none") + ".")
    lines.append("Attribution gaps: " +
                 (", ".join(report["attribution_gap_order"]) or "none") + ".")
    lines.append("Scope gaps: " +
                 (", ".join(report["scope_gap_order"]) or "none") + ".")
    lines.append("Logical bucket differences: " +
                 (", ".join(report["logical_gap_order"]) or "none") + ".")
    (directory / "pmu-comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulation", type=Path, required=True)
    parser.add_argument("--ncu", type=Path, required=True,
                        help="workload-campaign ncu/kernels.json")
    parser.add_argument("--campaign", type=Path, required=True,
                        help="campaign.json with a recorded host and 128-SM RTX 4090")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv[1:])
    try:
        report = compare(args.simulation, args.ncu, args.campaign)
        write_outputs(args.output, report)
        print(json.dumps({"blockers": report["blockers"],
                          "priority_order": report["priority_order"],
                          "nonzero_order": report["nonzero_order"],
                          "attribution_gap_order": report["attribution_gap_order"],
                          "scope_gap_order": report["scope_gap_order"],
                          "logical_gap_order": report["logical_gap_order"]},
                         sort_keys=True))
        return 0 if not report["blockers"] else 1
    except (OSError, PmuError, ValueError, TypeError) as problem:
        sys.stderr.write("pmu-compare: %s\n" % problem)
        return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
