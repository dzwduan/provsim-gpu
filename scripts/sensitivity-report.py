#!/usr/bin/env python3
"""Sensitivity of replay accuracy to configuration variants.

Joins per-launch simulated cycles from a sensitivity sweep to the hardware
cycles of the baseline head-oracle campaign (NCU sm__cycles_elapsed.max).
The join itself is reused from scripts/workload-report.py so the numbers
match the baseline report exactly.

Inputs:
  --baseline   head-oracle root (campaign.json plus <workload>/ncu, <workload>/nsys)
  --sensitivity sweep root (manifest.json plus <variant>/<workload>/trace/simulation.txt)

Outputs (written under --output):
  variants.csv               per variant per workload accuracy rows
  sensitivity.csv            deltas of each variant against base
  envelopes.csv              signed-error envelope per group per workload
  group_contribution.csv     largest envelope width per group
  prt_mshr_robustness.csv    MSHR speedups across PRT values
  envelopes_plot.csv         range-plot ready envelope rows
  report.md                  human-readable summary including determinism

Determinism ignores only the keys that depend on host time:
sim.elapsed.open_seconds, sim.elapsed.run_seconds and
sim.rate.warp_instructions_per_second (rows divided by run_seconds,
tools/nvas-sim/replay_run.cpp). The keys actually ignored are listed in
report.md.

--exclude-group drops one envelope group (prt_mshr, addr, uniform, l0)
from the envelope and group-contribution tables, so running the script
with and without it yields a before/after table when a group becomes
measured rather than assumed.
"""

import argparse
import csv
import importlib.util
import json
import re
import sys
from pathlib import Path

ENVELOPE_GROUPS = ("prt_mshr", "addr", "uniform", "l0")
PRT_VALUES = (32, 64, 128)
MSHR_STEPS = ((32, 64), (64, 128))
SPEEDUP_THRESHOLD = 0.01  # predeclared 1% band around a speedup of 1.0
# Report keys that depend on host time; the rate is rows / run_seconds.
HOST_TIME_KEYS = frozenset((
    "sim.elapsed.open_seconds",
    "sim.elapsed.run_seconds",
    "sim.rate.warp_instructions_per_second",
))


def load_workload_report():
    path = Path(__file__).resolve().parent / "workload-report.py"
    if not path.is_file():
        raise RuntimeError("sensitivity report requires sibling module %s" % path)
    spec = importlib.util.spec_from_file_location("workload_report", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def is_host_elapsed_key(key):
    return key in HOST_TIME_KEYS


def load_json(path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def resolve_data_id(variant, variants):
    by_id = {entry["id"]: entry for entry in variants}
    seen = set()
    current = variant
    while current.get("alias_of"):
        target = current["alias_of"]
        if target in seen:
            raise RuntimeError("alias cycle at %s" % current["id"])
        seen.add(target)
        if target not in by_id:
            raise RuntimeError("variant %s aliases unknown %s" %
                               (variant["id"], target))
        current = by_id[target]
    return current["id"]


def baseline_entry(baseline_root, workload):
    return {"id": workload, "artifacts": {
        "nsys_kernels": str(baseline_root / workload / "nsys" / "kernels.json"),
        "ncu_kernels": str(baseline_root / workload / "ncu" / "kernels.json"),
    }}


def workload_metrics(comparison):
    launches = comparison.get("launches", [])
    hardware = sum(launch.get("hardware_cycles_ncu") or 0 for launch in launches)
    simulated = sum(launch.get("simulated_cycles") or 0 for launch in launches)
    signed = 100.0 * (simulated - hardware) / hardware if hardware else None
    errors = [launch["absolute_error_percent"] for launch in launches
              if launch.get("absolute_error_percent") is not None]
    return {"launches": launches, "kernels": len(launches),
            "hardware_cycles": hardware, "simulated_cycles": simulated,
            "signed_percent": signed,
            "mape_percent": sum(errors) / len(errors) if errors else None,
            "blockers": list(comparison.get("blockers", []))}


def compute_variant(wr, baseline_root, sensitivity_root, data_id, workloads):
    metrics = {}
    for workload in workloads:
        sim_path = (sensitivity_root / data_id / workload / "trace" /
                    "simulation.txt")
        if not sim_path.is_file():
            metrics[workload] = None
            continue
        entry = baseline_entry(baseline_root, workload)
        metrics[workload] = workload_metrics(wr.override_comparison(entry, sim_path))
    return metrics


def determinism_check(wr, base_path, repeat_path):
    if not base_path.is_file():
        return {"status": "missing", "ignored_keys": [], "differing_keys": [],
                "base_path": str(base_path), "repeat_path": str(repeat_path)}
    if not repeat_path.is_file():
        return {"status": "missing-repeat", "ignored_keys": [], "differing_keys": [],
                "base_path": str(base_path), "repeat_path": str(repeat_path)}
    base = wr.read_sim(base_path)
    repeat = wr.read_sim(repeat_path)
    ignored = sorted(key for key in set(base) | set(repeat)
                     if is_host_elapsed_key(key))
    differing = sorted(key for key in set(base) | set(repeat)
                       if not is_host_elapsed_key(key) and
                       base.get(key) != repeat.get(key))
    return {"status": "pass" if not differing else "fail",
            "ignored_keys": ignored, "differing_keys": differing,
            "base_path": str(base_path), "repeat_path": str(repeat_path)}


def mean(values):
    return sum(values) / len(values) if values else None


def launch_level_change(base_row, variant_row):
    base_launches = base_row["launches"]
    variant_launches = variant_row["launches"]
    if len(base_launches) != len(variant_launches):
        return None
    changes = []
    for base_launch, variant_launch in zip(base_launches, variant_launches):
        hardware = base_launch.get("hardware_cycles_ncu")
        if isinstance(hardware, (int, float)) and hardware > 0:
            changes.append(100.0 * abs(variant_launch["simulated_cycles"] -
                                       base_launch["simulated_cycles"]) /
                           hardware)
    return mean(changes)


def number(value, digits=2):
    if value is None:
        return ""
    if isinstance(value, int):
        return str(value)
    return ("%%.%df" % digits) % value


def write_csv(path, rows, fields=None):
    if not rows:
        rows = [dict.fromkeys(fields or ["empty"], "")]
    fields = fields or list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def speedup_conclusion(speedup):
    if speedup is None:
        return "missing"
    if speedup >= 1.0 + SPEEDUP_THRESHOLD:
        return "faster"
    if speedup <= 1.0 - SPEEDUP_THRESHOLD:
        return "slower"
    return "within-1%"


def build_robustness(results, variants):
    grid_ids = {}
    for variant in variants:
        match = re.fullmatch(r"prt(\d+)-mshr(\d+)", variant["id"])
        if match:
            grid_ids[(int(match.group(1)), int(match.group(2)))] = variant["id"]
    workloads = sorted(next(iter(results.values())))
    rows = []
    for workload in workloads:
        for mshr_from, mshr_to in MSHR_STEPS:
            row = {"workload": workload, "mshr_step": "%d->%d" % (mshr_from, mshr_to)}
            conclusions = set()
            for prt in PRT_VALUES:
                source = (results[grid_ids[(prt, mshr_from)]][workload]
                          if (prt, mshr_from) in grid_ids else None)
                target = (results[grid_ids[(prt, mshr_to)]][workload]
                          if (prt, mshr_to) in grid_ids else None)
                speedup = None
                if source and target and target["simulated_cycles"]:
                    speedup = source["simulated_cycles"] / target["simulated_cycles"]
                row["speedup_prt%d" % prt] = speedup
                conclusions.add(speedup_conclusion(speedup))
            # A sign change inside the band is not a different conclusion.
            row["conclusions"] = "+".join(sorted(conclusions))
            row["flag"] = "conclusion-changes" if len(conclusions) > 1 else ""
            rows.append(row)
    return rows


variant_manifest = None


def write_markdown(path, arguments, sensitivity_manifest, workloads, results,
                   variants, base_id, sensitivity_rows, envelope_rows,
                   group_rows, combined_rows, robustness_rows, determinism,
                   base_mape_mean):
    lines = [
        "# Sensitivity report",
        "",
        "Sweep: %s (commit %s, binary %s)." % (
            arguments.sensitivity, sensitivity_manifest.get("commit", "unknown"),
            sensitivity_manifest.get("binary", "unknown")),
        "Baseline hardware campaign: %s." % arguments.baseline,
        "Hardware cycles are NCU sm__cycles_elapsed.max joined to "
        "gpu.launch_N.cycles by scripts/workload-report.py.",
        "Excluded groups: %s." % (", ".join(arguments.exclude_group) or "none"),
        "",
        "## Base accuracy (self-check against head-oracle summary.md)",
        "",
        "Mean of workload MAPEs: %r" % base_mape_mean,
        "",
        "| Workload | Kernels | HW cycles | Sim cycles | Signed err % | MAPE % | Blockers |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for workload in workloads:
        row = results[base_id][workload]
        lines.append("| %s | %s | %s | %s | %s | %s | %s |" % (
            workload, row["kernels"], row["hardware_cycles"],
            row["simulated_cycles"], number(row["signed_percent"]),
            number(row["mape_percent"]),
            "; ".join(row["blockers"]).replace("|", "/")))
    lines.extend([
        "",
        "## Per variant per workload",
        "",
        "| Variant | Group | Workload | Signed err % | MAPE % | Sim cycles | Blockers |",
        "|---|---|---|---:|---:|---:|---|",
    ])
    for variant in variants:
        for workload in workloads:
            row = results[variant["id"]][workload]
            if row is None:
                lines.append("| %s | %s | %s | missing | missing | missing | "
                             "no simulation.txt |" %
                             (variant["id"], variant["group"], workload))
                continue
            lines.append("| %s | %s | %s | %s | %s | %s | %s |" % (
                variant["id"], variant["group"], workload,
                number(row["signed_percent"]), number(row["mape_percent"]),
                row["simulated_cycles"],
                "; ".join(row["blockers"]).replace("|", "/")))
    lines.extend([
        "",
        "## Sensitivity relative to base",
        "",
        "Delta columns are variant minus base in percentage points. "
        "Mean abs launch change is the mean over launches of "
        "|sim_variant - sim_base| / hardware cycles, in percent.",
        "",
        "| Variant | Group | Workload | Delta MAPE pp | Delta signed pp | "
        "Mean abs launch change % |",
        "|---|---|---|---:|---:|---:|",
    ])
    for row in sensitivity_rows:
        lines.append("| %s | %s | %s | %s | %s | %s |" % (
            row["variant"], row["group"], row["workload"],
            number(row["delta_mape_pp"]), number(row["delta_signed_pp"]),
            number(row["mean_abs_launch_change_percent"])))
    lines.extend([
        "",
        "## Signed-error envelopes per group",
        "",
        "Envelope is [min, max] of the signed aggregate error over the "
        "group's variants together with base. Width is reported next to the "
        "baseline MAPE for scale.",
        "",
        "| Group | Workload | Variants | Min signed % | Max signed % | "
        "Width pp | Base MAPE % |",
        "|---|---|---|---:|---:|---:|---:|",
    ])
    for row in envelope_rows:
        lines.append("| %s | %s | %s | %s | %s | %s | %s |" % (
            row["group"], row["workload"], row["variants"],
            number(row["min_signed_percent"]), number(row["max_signed_percent"]),
            number(row["width_pp"]), number(row["base_mape_percent"])))
    lines.extend([
        "",
        "## Group contribution",
        "",
        "| Group | Largest width pp | Workload |",
        "|---|---:|---|",
    ])
    for row in group_rows:
        lines.append("| %s | %s | %s |" % (
            row["group"], number(row["max_width_pp"]), row["max_workload"]))
    lines.extend([
        "",
        "Combined assumed-set envelope (all non-excluded groups plus base): "
        "largest width %s pp." %
        number(max((row["width_pp"] for row in combined_rows), default=None)),
        "",
        "| Workload | Min signed % | Max signed % | Width pp |",
        "|---|---:|---:|---:|",
    ])
    for row in combined_rows:
        lines.append("| %s | %s | %s | %s |" % (
            row["workload"], number(row["min_signed_percent"]),
            number(row["max_signed_percent"]), number(row["width_pp"])))
    lines.extend([
        "",
        "## PRT x MSHR design-conclusion robustness",
        "",
        "speedup_m1_m2 = total_cycles(mshr=m1) / total_cycles(mshr=m2) per PRT "
        "value. Each speedup is classed faster, slower, or within the "
        "predeclared %d%% band around 1.0; a workload is flagged when the class "
        "differs across PRT values." % (SPEEDUP_THRESHOLD * 100),
        "",
        "| Workload | MSHR step | PRT32 | PRT64 | PRT128 | Conclusions | Flag |",
        "|---|---|---:|---:|---:|---|---|",
    ])
    for row in robustness_rows:
        lines.append("| %s | %s | %s | %s | %s | %s | %s |" % (
            row["workload"], row["mshr_step"],
            number(row["speedup_prt32"], 4), number(row["speedup_prt64"], 4),
            number(row["speedup_prt128"], 4), row["conclusions"], row["flag"]))
    lines.extend([
        "",
        "## Determinism (base vs base-repeat)",
        "",
        "Status: %s." % determinism["status"],
        "Ignored host-elapsed keys: %s." %
        (", ".join(determinism["ignored_keys"]) or "none"),
        "Differing keys: %s." % (", ".join(determinism["differing_keys"]) or "none"),
        "",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


variant_manifest = None


def main(argv):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--baseline", type=Path, required=True,
                        help="baseline campaign root with campaign.json and "
                             "per-workload ncu/nsys hardware data")
    parser.add_argument("--sensitivity", type=Path, required=True,
                        help="sensitivity sweep root with manifest.json and "
                             "<variant>/<workload>/trace/simulation.txt")
    parser.add_argument("--output", type=Path,
                        help="output directory (default <sensitivity>/report)")
    parser.add_argument("--exclude-group", action="append", default=[],
                        choices=ENVELOPE_GROUPS,
                        help="drop this group from the envelope and "
                             "group-contribution tables")
    arguments = parser.parse_args(argv[1:])
    output = arguments.output or arguments.sensitivity / "report"
    output.mkdir(parents=True, exist_ok=True)

    wr = load_workload_report()
    campaign = load_json(arguments.baseline / "campaign.json")
    workloads = [entry["id"] for entry in campaign["workloads"]]

    variant_manifest = load_json(arguments.sensitivity / "manifest.json")["variants"]
    variants = []
    seen = set()
    for variant in variant_manifest:
        if variant["id"] in seen:
            raise RuntimeError("duplicate variant id %s" % variant["id"])
        seen.add(variant["id"])
        variants.append(dict(variant))
    base_id = "base"
    if base_id not in seen:
        raise RuntimeError("sensitivity manifest has no base variant")

    data_ids = {variant["id"]: resolve_data_id(variant, variants)
                for variant in variants}

    computed = {}
    results = {}
    for variant in variants:
        data_id = data_ids[variant["id"]]
        if data_id not in computed:
            computed[data_id] = compute_variant(wr, arguments.baseline,
                                                arguments.sensitivity, data_id,
                                                workloads)
        results[variant["id"]] = computed[data_id]

    base_metrics = results[base_id]
    missing = [workload for workload in workloads if base_metrics[workload] is None]
    if missing:
        raise RuntimeError("base variant is missing workloads: %s" %
                           ", ".join(missing))
    base_mapes = [base_metrics[w]["mape_percent"] for w in workloads]
    base_mape_mean = mean([value for value in base_mapes if value is not None])

    sensitivity_rows = []
    for variant in variants:
        if variant["id"] == base_id:
            continue
        for workload in workloads:
            row = results[variant["id"]][workload]
            base_row = base_metrics[workload]
            delta_mape = (row["mape_percent"] - base_row["mape_percent"]
                          if row and row["mape_percent"] is not None and
                          base_row["mape_percent"] is not None else None)
            delta_signed = (row["signed_percent"] - base_row["signed_percent"]
                            if row and row["signed_percent"] is not None and
                            base_row["signed_percent"] is not None else None)
            sensitivity_rows.append({
                "variant": variant["id"], "group": variant["group"],
                "workload": workload, "delta_mape_pp": delta_mape,
                "delta_signed_pp": delta_signed,
                "mean_abs_launch_change_percent":
                    launch_level_change(base_row, row) if row else None})

    included_groups = [group for group in ENVELOPE_GROUPS
                       if group not in arguments.exclude_group]
    envelope_rows = []
    for group in included_groups:
        group_variants = [v for v in variants if v["group"] == group]
        for workload in workloads:
            signed = [base_metrics[workload]["signed_percent"]]
            names = [base_id]
            for variant in group_variants:
                row = results[variant["id"]][workload]
                names.append(variant["id"])
                if row and row["signed_percent"] is not None:
                    signed.append(row["signed_percent"])
            if signed and any(value is None for value in signed):
                signed = [value for value in signed if value is not None]
            low = min(signed) if signed else None
            high = max(signed) if signed else None
            envelope_rows.append({
                "group": group, "workload": workload, "variants": ",".join(names),
                "min_signed_percent": low, "max_signed_percent": high,
                "width_pp": (high - low) if low is not None else None,
                "base_mape_percent": base_metrics[workload]["mape_percent"]})

    group_rows = []
    for group in included_groups:
        widths = [(row["width_pp"], row["workload"]) for row in envelope_rows
                  if row["group"] == group and row["width_pp"] is not None]
        if widths:
            width, workload = max(widths)
            group_rows.append({"group": group, "max_width_pp": width,
                               "max_workload": workload})
        else:
            group_rows.append({"group": group, "max_width_pp": None,
                               "max_workload": ""})

    combined_rows = []
    for workload in workloads:
        signed = [base_metrics[workload]["signed_percent"]]
        for group in included_groups:
            for row in envelope_rows:
                if row["group"] == group and row["workload"] == workload:
                    signed.append(row["min_signed_percent"])
                    signed.append(row["max_signed_percent"])
        values = [value for value in signed if value is not None]
        if values:
            combined_rows.append({"workload": workload,
                                   "min_signed_percent": min(values),
                                   "max_signed_percent": max(values),
                                   "width_pp": max(values) - min(values)})

    robustness_rows = build_robustness(results, variants)

    repeat_id = "base-repeat"
    if repeat_id not in seen:
        repeats = [v["id"] for v in variants if v["group"] == "repeat"]
        repeat_id = repeats[0] if repeats else None
    if repeat_id is None:
        determinism = {"status": "no-repeat-variant", "ignored_keys": [],
                       "differing_keys": [], "base_path": "", "repeat_path": ""}
    else:
        determinism = determinism_check(
            wr,
            arguments.sensitivity / data_ids[base_id] / workloads[0] /
            "trace" / "simulation.txt",
            arguments.sensitivity / data_ids[repeat_id] / workloads[0] /
            "trace" / "simulation.txt")

    write_csv(output / "variants.csv", [{
        "variant": variant["id"], "group": variant["group"], "workload": workload,
        "kernels": row["kernels"] if row else None,
        "hardware_cycles": row["hardware_cycles"] if row else None,
        "simulated_cycles": row["simulated_cycles"] if row else None,
        "signed_percent": row["signed_percent"] if row else None,
        "mape_percent": row["mape_percent"] if row else None,
        "blockers": ";".join(row["blockers"]) if row else "missing",
    } for variant in variants for workload in workloads
        for row in [results[variant["id"]][workload]]])

    write_csv(output / "sensitivity.csv", sensitivity_rows)
    write_csv(output / "envelopes.csv", envelope_rows,
              fields=["group", "workload", "variants", "min_signed_percent",
                      "max_signed_percent", "width_pp", "base_mape_percent"])
    write_csv(output / "group_contribution.csv", group_rows)
    write_csv(output / "prt_mshr_robustness.csv", robustness_rows,
              fields=["workload", "mshr_step", "speedup_prt32",
                      "speedup_prt64", "speedup_prt128", "conclusions", "flag"])
    write_csv(output / "envelopes_plot.csv", envelope_rows,
              fields=["group", "workload", "min_signed_percent",
                      "max_signed_percent", "width_pp", "base_mape_percent"])

    write_markdown(output / "report.md", arguments,
                   load_json(arguments.sensitivity / "manifest.json"), workloads,
                   results, variants, base_id, sensitivity_rows, envelope_rows,
                   group_rows, combined_rows, robustness_rows, determinism,
                   base_mape_mean)
    sys.stdout.write("wrote report to %s\n" % output)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
