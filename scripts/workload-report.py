#!/usr/bin/env python3
"""Aggregate workload campaigns into accuracy and performance tables."""

import argparse
import csv
import json
import math
from pathlib import Path
import sys


def load_json(path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def read_sim(path):
    values = {}
    with path.open("r", encoding="utf-8") as handle:
        for raw in handle:
            if " = " in raw and not raw.startswith("#"):
                key, value = raw.rstrip("\n").split(" = ", 1)
                values[key] = value
    return values


def integer(values, key, default=0):
    try:
        return int(values.get(key, default))
    except (TypeError, ValueError):
        return default


def floating(values, key, default=0.0):
    try:
        return float(values.get(key, default))
    except (TypeError, ValueError):
        return default


def campaign_target(target, source):
    gpu = target.get("gpu") or target.get("gpu_name")
    required = {
        "hostname": target.get("hostname"),
        "device": target.get("device"),
        "gpu": gpu,
        "compute_capability": target.get("compute_capability"),
        "driver": target.get("driver"),
        "sm_count": target.get("sm_count"),
    }
    missing = [name for name, value in required.items()
               if value is None or value == ""]
    if missing:
        raise RuntimeError("%s target omits %s" %
                           (source, ", ".join(sorted(missing))))
    return tuple(required[name] for name in
                 ("hostname", "device", "gpu", "compute_capability", "driver",
                  "sm_count"))


def simulation_target(sim, source):
    required = {
        "sku": sim.get("sim.target.sku"),
        "compute_capability": sim.get("sim.target.compute_capability"),
        "sm_count": sim.get("sim.target.sm_count"),
    }
    missing = [name for name, value in required.items() if not value]
    if missing:
        raise RuntimeError("%s configured target omits %s" %
                           (source, ", ".join(sorted(missing))))
    try:
        capability = int(required["compute_capability"])
        sm_count = int(required["sm_count"])
    except (TypeError, ValueError) as problem:
        raise RuntimeError("%s has a non-integer configured target: %s" %
                           (source, problem))
    return required["sku"], capability, sm_count


def manifest_model_target(manifest):
    target = manifest.get("model_target", {})
    required = ("sku", "compute_capability", "sm_count")
    missing = [name for name in required if name not in target]
    if missing:
        raise RuntimeError("manifest model_target omits %s" %
                           ", ".join(missing))
    return (target["sku"], normalized_capability(target["compute_capability"]),
            int(target["sm_count"]))


def lane_model_target(lane, source):
    target = lane.get("model_target", {})
    required = ("sku", "compute_capability", "sm_count")
    missing = [name for name in required if name not in target]
    if missing:
        raise RuntimeError("%s model_target omits %s" %
                           (source, ", ".join(missing)))
    return (target["sku"], normalized_capability(target["compute_capability"]),
            int(target["sm_count"]))


def normalized_capability(value):
    text = str(value)
    return int(text.replace(".", ""))


def campaign_simulator_identity(campaign, source):
    nvarchsim = campaign.get("nvarchsim", {})
    simulator = nvarchsim.get("simulator")
    if not simulator:
        return None
    tracer = nvarchsim.get("tracer", {})
    required = {
        "commit": nvarchsim.get("commit"),
        "configs": nvarchsim.get("configs"),
        "simulator_path": simulator.get("path"),
        "simulator_size": simulator.get("size_bytes"),
        "simulator_mtime": simulator.get("mtime_ns"),
        "tracer_path": tracer.get("path"),
        "tracer_size": tracer.get("size_bytes"),
        "tracer_mtime": tracer.get("mtime_ns"),
    }
    missing = [name for name, value in required.items()
               if value is None or value == ""]
    if missing:
        raise RuntimeError("%s nvarchsim identity omits %s" %
                           (source, ", ".join(sorted(missing))))
    if not isinstance(required["configs"], list) or not required["configs"]:
        raise RuntimeError("%s nvarchsim identity has no config set" % source)
    return (required["commit"], tuple(required["configs"]),
            required["simulator_path"], required["simulator_size"],
            required["simulator_mtime"], required["tracer_path"],
            required["tracer_size"], required["tracer_mtime"])


def load_accel_sim_baseline(path):
    baseline = load_json(path)
    if baseline.get("schema_version") != 1:
        raise RuntimeError("%s: schema_version must be 1" % path)
    workloads = baseline.get("workloads")
    if not isinstance(workloads, list):
        raise RuntimeError("%s: workloads must be an array" % path)
    tracer = baseline.get("tracer", {})
    if tracer.get("name") != "accel-sim" or tracer.get("format") != "traceg":
        raise RuntimeError("%s: baseline must come from the Accel-Sim traceg tracer" % path)
    if not tracer.get("path"):
        raise RuntimeError("%s: baseline records no Accel-Sim tracer path" % path)
    result = {}
    for workload in workloads:
        identifier = workload.get("id")
        if not identifier or identifier in result:
            raise RuntimeError("%s: workload ids must be non-empty and unique" % path)
        result[identifier] = workload
    result["__tracer__"] = tracer
    return result


def override_comparison(entry, sim_path):
    sim = read_sim(sim_path)
    artifacts = entry.get("artifacts", {})
    nsys_path = Path(artifacts.get("nsys_kernels", ""))
    ncu_path = Path(artifacts.get("ncu_kernels", ""))
    if not nsys_path.is_file() or not ncu_path.is_file():
        raise RuntimeError("%s has no readable hardware kernel artifacts" % entry["id"])
    nsys = load_json(nsys_path)
    ncu = load_json(ncu_path)
    launch_count = integer(sim, "gpu.launches")
    blockers = []
    if sim.get("sim.fault.identifier", "none") != "none":
        blockers.append("simulator fault: " + sim.get("sim.fault.detail", "unknown"))
    target_sms = integer(sim, "sim.target.sm_count")
    modeled_sms = integer(sim, "sim.modeled_sm_count", target_sms)
    if modeled_sms != target_sms:
        blockers.append("modeled SM count %d differs from physical target %d; "
                        "report is throughput-only" % (modeled_sms, target_sms))
    if len(nsys) != launch_count or len(ncu) != launch_count:
        blockers.append("launch count nsys=%d ncu=%d sim=%d" %
                        (len(nsys), len(ncu), launch_count))
    unknown = sum(integer(sim, key) for key in sim if key.endswith(".shared-conflict-unknown"))
    if unknown:
        blockers.append("%d unknown shared conflicts" % unknown)
    if integer(sim, "gpu.sm.tensor_rows_unsupported"):
        blockers.append("simulator reached unsupported tensor rows")
    launches = []
    for index in range(min(len(nsys), len(ncu), launch_count)):
        hardware_cycles = ncu[index]["metrics"].get("sm__cycles_elapsed.max")
        simulated_cycles = integer(sim, "gpu.launch_%d.cycles" % index)
        signed = None
        absolute = None
        if isinstance(hardware_cycles, (int, float)) and hardware_cycles > 0:
            signed = 100.0 * (simulated_cycles - hardware_cycles) / hardware_cycles
            absolute = abs(signed)
        ctas = integer(sim, "gpu.launch_%d.ctas" % index)
        completed = integer(sim, "gpu.launch_%d.ctas_completed" % index)
        if ctas != completed:
            blockers.append("launch %d completed %d/%d CTAs" % (index, completed, ctas))
        launches.append({"index": index, "kernel": nsys[index]["name"],
                         "hardware_duration_ns": nsys[index]["duration_ns"],
                         "hardware_cycles_ncu": hardware_cycles,
                         "simulated_cycles": simulated_cycles,
                         "signed_error_percent": signed,
                         "absolute_error_percent": absolute})
    errors = [launch["absolute_error_percent"] for launch in launches
              if launch["absolute_error_percent"] is not None]
    return {"eligible": not blockers, "blockers": blockers, "launches": launches,
            "mape_percent": sum(errors) / len(errors) if errors else None,
            "simulator_run_seconds": floating(sim, "sim.elapsed.run_seconds"),
            "hardware_kernel_time_ns": sum(kernel["duration_ns"] for kernel in nsys),
            "simulator_cycles": integer(sim, "sim.cycles"),
            "rows_loaded": integer(sim, "gpu.rows_loaded")}


def summarize(entry, comparison, sim_path, scenario, peak_rss_kib=None,
              elapsed_seconds=None, allow_entry_replay=True):
    launches = comparison.get("launches", [])
    eligible = bool(comparison.get("eligible"))
    hardware_cycles = sum(launch.get("hardware_cycles_ncu") or 0 for launch in launches)
    simulated_cycles = sum(launch.get("simulated_cycles") or 0 for launch in launches)
    total_error = None
    if hardware_cycles:
        total_error = 100.0 * (simulated_cycles - hardware_cycles) / hardware_cycles
    hardware_ns = comparison.get("hardware_kernel_time_ns") or 0
    if elapsed_seconds is None and allow_entry_replay:
        elapsed_seconds = entry.get("replay", {}).get("elapsed_seconds")
    sim_seconds = elapsed_seconds or 0.0
    slowdown = sim_seconds / (hardware_ns * 1.0e-9) if hardware_ns and sim_seconds else None
    rows = comparison.get("rows_loaded", 0)
    if not rows and sim_path and sim_path.is_file():
        rows = integer(read_sim(sim_path), "gpu.rows_loaded")
    rows_per_second = rows / sim_seconds if rows and sim_seconds else None
    mape = comparison.get("mape_percent")
    trace_path = Path(entry.get("artifacts", {}).get("trace", ""))
    trace_mib = trace_path.stat().st_size / (1024.0 * 1024.0) if trace_path.is_file() else None
    if peak_rss_kib is None and allow_entry_replay:
        peak_rss_kib = entry.get("replay", {}).get("max_rss_kib")
    peak_rss_mib = float(peak_rss_kib) / 1024.0 if peak_rss_kib is not None else None
    blockers = comparison.get("blockers", [])
    if len(blockers) > 2:
        notes = "%s; %d more blockers" % (blockers[0], len(blockers) - 1)
    else:
        notes = "; ".join(blockers)
    known_gap = entry.get("known_gap", "")
    if known_gap:
        notes = (notes + "; " if notes else "") + known_gap
    status = entry.get("status", "missing")
    if eligible:
        status = "ok"
    elif status == "ok":
        status = "blocked"
    if not eligible:
        simulated_cycles = None
        total_error = None
        mape = None
        sim_seconds = None
        rows_per_second = None
        slowdown = None
    return {"workload": entry["id"], "scenario": scenario,
            "status": status, "kernels": len(launches),
            "hardware_cycles": hardware_cycles or None,
            "simulated_cycles": simulated_cycles or None,
            "total_error_percent": total_error,
            "mape_percent": mape,
            "hardware_gpu_us": hardware_ns / 1000.0 if hardware_ns else None,
            "simulator_seconds": sim_seconds or None, "rows_loaded": rows or None,
            "rows_per_second": rows_per_second, "slowdown": slowdown,
            "peak_rss_mib": peak_rss_mib, "trace_mib": trace_mib, "notes": notes}


def workload_scenario(workload):
    scenario = workload.get("scenario") or workload.get("suite") or "unspecified"
    if not isinstance(scenario, str) or not scenario.strip():
        raise RuntimeError("workload %s has an invalid scenario" % workload["id"])
    return scenario.strip()


def scenario_summary(workloads, rows, entries):
    summaries = {row["workload"]: row for row in rows}
    grouped = {}
    primary = {}
    order = []
    for workload in workloads:
        scenario = workload_scenario(workload)
        if scenario not in grouped:
            grouped[scenario] = []
            primary[scenario] = workload.get("primary_aggregate", True)
            order.append(scenario)
        elif primary[scenario] != workload.get("primary_aggregate", True):
            raise RuntimeError("scenario %s mixes primary and diagnostic cases" % scenario)
        grouped[scenario].append(workload["id"])

    result = []
    for scenario in order:
        identifiers = grouped[scenario]
        eligible = [identifier for identifier in identifiers
                    if summaries[identifier]["status"] == "ok" and
                    summaries[identifier]["mape_percent"] is not None]
        workload_mapes = [summaries[identifier]["mape_percent"]
                          for identifier in eligible]
        signed_errors = [summaries[identifier]["total_error_percent"]
                         for identifier in eligible
                         if summaries[identifier]["total_error_percent"] is not None]
        launch_errors = []
        for identifier in eligible:
            launch_errors.extend(
                launch["absolute_error_percent"]
                for launch in entries[identifier].get("comparison", {}).get("launches", [])
                if launch.get("absolute_error_percent") is not None)
        blocked = [identifier for identifier in identifiers if identifier not in eligible]
        result.append({
            "scenario": scenario,
            "primary_aggregate": primary[scenario],
            "cases": len(identifiers),
            "eligible_cases": len(eligible),
            "launches": len(launch_errors),
            "macro_mape_percent": (sum(workload_mapes) / len(workload_mapes)
                                   if workload_mapes else None),
            "launch_weighted_mape_percent": (sum(launch_errors) / len(launch_errors)
                                              if launch_errors else None),
            "macro_signed_error_percent": (sum(signed_errors) / len(signed_errors)
                                            if signed_errors else None),
            "simulator_seconds": sum(summaries[identifier]["simulator_seconds"] or 0.0
                                     for identifier in eligible) or None,
            "notes": ("blocked: " + ", ".join(blocked)) if blocked else "",
        })

    primary_rows = [row for row in result if row["primary_aggregate"]]
    eligible_scenarios = [row for row in primary_rows
                          if row["macro_mape_percent"] is not None]
    primary_identifiers = {
        workload["id"] for workload in workloads
        if workload.get("primary_aggregate", True)}
    all_launch_errors = []
    for identifier, summary in summaries.items():
        if (identifier not in primary_identifiers or summary["status"] != "ok" or
                summary["mape_percent"] is None):
            continue
        all_launch_errors.extend(
            launch["absolute_error_percent"]
            for launch in entries[identifier].get("comparison", {}).get("launches", [])
            if launch.get("absolute_error_percent") is not None)
    blocked_cases = sum(row["cases"] - row["eligible_cases"] for row in primary_rows)
    result.append({
        "scenario": "All scenarios",
        "primary_aggregate": True,
        "cases": sum(row["cases"] for row in primary_rows),
        "eligible_cases": sum(row["eligible_cases"] for row in primary_rows),
        "launches": len(all_launch_errors),
        "macro_mape_percent": (
            sum(row["macro_mape_percent"] for row in eligible_scenarios) /
            len(eligible_scenarios) if eligible_scenarios else None),
        "launch_weighted_mape_percent": (
            sum(all_launch_errors) / len(all_launch_errors) if all_launch_errors else None),
        "macro_signed_error_percent": (
            sum(row["macro_signed_error_percent"] for row in eligible_scenarios
                if row["macro_signed_error_percent"] is not None) /
            sum(1 for row in eligible_scenarios
                if row["macro_signed_error_percent"] is not None)
            if any(row["macro_signed_error_percent"] is not None
                   for row in eligible_scenarios) else None),
        "simulator_seconds": sum(row["simulator_seconds"] or 0.0
                                 for row in primary_rows) or None,
        "notes": "%d blocked case(s)" % blocked_cases if blocked_cases else "",
    })
    return result


def baseline_launches(identifier, baseline, comparison):
    hardware = comparison.get("launches", [])
    simulated = baseline.get("launches", [])
    if len(simulated) != len(hardware):
        raise RuntimeError("Accel-Sim baseline %s has %d launches, expected %d" %
                           (identifier, len(simulated), len(hardware)))
    errors = []
    for index, (accel_launch, hardware_launch) in enumerate(zip(simulated, hardware)):
        if accel_launch.get("index") != index:
            raise RuntimeError("Accel-Sim baseline %s launch %d has index %r" %
                               (identifier, index, accel_launch.get("index")))
        cycles = accel_launch.get("simulated_cycles")
        hardware_cycles = hardware_launch.get("hardware_cycles_ncu")
        if not isinstance(cycles, (int, float)) or cycles < 0:
            raise RuntimeError("Accel-Sim baseline %s launch %d has invalid cycles" %
                               (identifier, index))
        if not isinstance(hardware_cycles, (int, float)) or hardware_cycles <= 0:
            raise RuntimeError("hardware baseline %s launch %d has invalid cycles" %
                               (identifier, index))
        errors.append(abs(100.0 * (cycles - hardware_cycles) / hardware_cycles))
    return errors


def compare_simulators(workloads, entries, summaries, baseline, campaign_tracers):
    if not campaign_tracers:
        raise RuntimeError("nvarchsim campaign records no tracer provenance")
    accel_tracer = baseline["__tracer__"]
    for tracer in campaign_tracers:
        if tracer.get("name") != "nvarchsim" or tracer.get("format") != "nvtrc-v2":
            raise RuntimeError("nvarchsim campaign has invalid tracer provenance")
        if Path(tracer.get("path", "")) == Path(accel_tracer["path"]):
            raise RuntimeError("Accel-Sim and nvarchsim must not share a trace tool")
    rows = []
    all_accel_errors = []
    all_nvarchsim_errors = []
    for workload in workloads:
        identifier = workload["id"]
        if identifier not in baseline:
            raise RuntimeError("Accel-Sim baseline has no %s workload" % identifier)
        comparison = entries[identifier].get("comparison", {})
        summary = summaries[identifier]
        if not comparison.get("eligible") or summary["status"] != "ok":
            raise RuntimeError("cannot compare ineligible workload %s" % identifier)
        accel_trace = baseline[identifier].get("trace_artifact")
        nvarchsim_trace = entries[identifier].get("artifacts", {}).get("trace")
        if not accel_trace or not nvarchsim_trace:
            raise RuntimeError("%s comparison records no independent trace artifacts" % identifier)
        if Path(accel_trace) == Path(nvarchsim_trace):
            raise RuntimeError("%s shares one trace artifact between simulators" % identifier)
        accel_errors = baseline_launches(identifier, baseline[identifier], comparison)
        nvarchsim_errors = [launch.get("absolute_error_percent")
                            for launch in comparison.get("launches", [])]
        if any(error is None for error in nvarchsim_errors):
            raise RuntimeError("nvarchsim workload %s has an invalid launch error" % identifier)
        theirs = baseline[identifier].get("simulator_seconds")
        ours = summary.get("simulator_seconds")
        if not isinstance(theirs, (int, float)) or theirs <= 0:
            raise RuntimeError("Accel-Sim baseline %s has invalid simulator_seconds" % identifier)
        if not isinstance(ours, (int, float)) or ours <= 0:
            raise RuntimeError("nvarchsim workload %s has invalid simulator_seconds" % identifier)
        accel_mape = sum(accel_errors) / len(accel_errors) if accel_errors else None
        nvarchsim_mape = sum(nvarchsim_errors) / len(nvarchsim_errors) if nvarchsim_errors else None
        rows.append({"workload": identifier, "launches": len(accel_errors),
                     "speedup": theirs / ours,
                     "accel_sim_mape_percent": accel_mape,
                     "nvarchsim_mape_percent": nvarchsim_mape,
                     "difference_pp": nvarchsim_mape - accel_mape})
        all_accel_errors.extend(accel_errors)
        all_nvarchsim_errors.extend(nvarchsim_errors)
    speedups = [row["speedup"] for row in rows]
    rows.append({"workload": "Total", "launches": len(all_accel_errors),
                 "speedup": math.exp(sum(math.log(value) for value in speedups) /
                                     len(speedups)),
                 "accel_sim_mape_percent": sum(all_accel_errors) / len(all_accel_errors),
                 "nvarchsim_mape_percent": sum(all_nvarchsim_errors) / len(all_nvarchsim_errors),
                 "difference_pp": (sum(all_nvarchsim_errors) / len(all_nvarchsim_errors) -
                                   sum(all_accel_errors) / len(all_accel_errors))})
    return rows


def number(value, digits=2):
    if value is None:
        return ""
    if isinstance(value, int):
        return str(value)
    return ("%%.%df" % digits) % value


def write_csv(path, rows):
    fields = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path, rows, scenario_rows, hardware_target, configured_target,
                   comparison_rows=None):
    hostname, device, gpu, capability, driver, hardware_sms = hardware_target
    sku, configured_capability, sm_count = configured_target
    lines = [
        "# %s workload comparison" % gpu,
        "",
        "Hardware: %s, device %s, %s, compute capability %s, %s SMs, driver %s. "
        "Hardware columns are from this target's Nsys/NCU campaign." %
        (hostname, device, gpu, capability, hardware_sms, driver),
        "Configured simulator target: %s, compute capability %d, %d SMs." %
        (sku, configured_capability, sm_count),
        ("Accel-Sim baseline cycles and runtime are compared below."
         if comparison_rows else
         "Accel-Sim supplies programs, inputs, and commands only."),
        "",
        "| Workload | Scenario | Status | Kernels | HW cycles | Sim cycles | Total err % | MAPE % | HW us | Sim wall s | Rows/s | Slowdown | RSS MiB | Trace MiB | Notes |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            row["workload"], row["scenario"], row["status"], row["kernels"],
            number(row["hardware_cycles"]), number(row["simulated_cycles"]),
            number(row["total_error_percent"]), number(row["mape_percent"]),
            number(row["hardware_gpu_us"]), number(row["simulator_seconds"], 3),
            number(row["rows_per_second"], 0), number(row["slowdown"], 0),
            number(row["peak_rss_mib"]), number(row["trace_mib"]),
            row["notes"].replace("|", "/")))
    lines.extend([
        "", "## Scenario summary", "",
        "Macro MAPE first averages complete workload cases within each scenario. "
        "The All scenarios row then gives every scenario equal weight. Kernel and "
        "launch counts never weight this primary metric; launch-weighted MAPE is "
        "reported only as a secondary diagnostic. Diagnostic fixture scenarios are "
        "reported but excluded from the All scenarios row.",
        "",
        "| Scenario | Primary | Cases | Eligible | Launches | Macro MAPE | Launch-weighted MAPE | Macro signed err | Sim wall s | Notes |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ])
    for row in scenario_rows:
        lines.append("| %s | %s | %d | %d | %d | %s | %s | %s | %s | %s |" % (
            row["scenario"], "yes" if row["primary_aggregate"] else "no",
            row["cases"], row["eligible_cases"], row["launches"],
            number(row["macro_mape_percent"]),
            number(row["launch_weighted_mape_percent"]),
            number(row["macro_signed_error_percent"]),
            number(row["simulator_seconds"], 3), row["notes"].replace("|", "/")))
    if comparison_rows:
        lines.extend([
            "", "## Simulator comparison", "",
            "Speedup is Accel-Sim wall time divided by nvarchsim wall time; the total row is its workload geometric mean. MAPE is the mean absolute per-launch error against the same NCU hardware cycles, so total MAPE is launch-weighted.",
            "",
            "| Workload | Launches | Speedup | Accel-Sim MAPE | nvarchsim MAPE | Difference |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for row in comparison_rows:
            lines.append("| %s | %d | %.2fx | %.1f%% | %.1f%% | %+.1f pp |" % (
                row["workload"], row["launches"], row["speedup"],
                row["accel_sim_mape_percent"], row["nvarchsim_mape_percent"],
                row["difference_pp"]))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--lane", type=Path,
                        help="target lane manifest used for this report")
    parser.add_argument("--campaign", type=Path, action="append", required=True)
    parser.add_argument("--simulation", action="append", default=[], metavar="WORKLOAD=REPORT")
    parser.add_argument("--peak-rss", action="append", default=[], metavar="WORKLOAD=KIB")
    parser.add_argument("--elapsed", action="append", default=[], metavar="WORKLOAD=SECONDS")
    parser.add_argument("--accel-sim-baseline", type=Path)
    parser.add_argument("--comparison-csv", type=Path)
    parser.add_argument("--scenario-csv", type=Path)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--markdown", type=Path, required=True)
    arguments = parser.parse_args(argv[1:])
    if bool(arguments.accel_sim_baseline) != bool(arguments.comparison_csv):
        parser.error("--accel-sim-baseline and --comparison-csv must be supplied together")
    manifest = load_json(arguments.manifest)
    configured_target = (lane_model_target(load_json(arguments.lane),
                                           str(arguments.lane))
                         if arguments.lane else manifest_model_target(manifest))
    entries = {}
    campaign_tracers = []
    campaign_identities = set()
    campaigns_without_identity = []
    hardware_targets = set()
    for campaign_path in arguments.campaign:
        campaign = load_json(campaign_path)
        hardware_targets.add(campaign_target(campaign.get("target", {}),
                                             str(campaign_path)))
        tracer = campaign.get("nvarchsim", {}).get("tracer")
        if tracer and tracer not in campaign_tracers:
            campaign_tracers.append(tracer)
        identity = campaign_simulator_identity(campaign, str(campaign_path))
        if identity is None:
            campaigns_without_identity.append(str(campaign_path))
        else:
            campaign_identities.add(identity)
        for entry in campaign.get("workloads", []):
            entries[entry["id"]] = entry
    if len(hardware_targets) != 1:
        raise RuntimeError("campaigns name different hardware targets: %s" %
                           sorted(hardware_targets))
    hardware_target = next(iter(hardware_targets))
    if len(arguments.campaign) > 1:
        if campaigns_without_identity:
            raise RuntimeError("multi-campaign report lacks simulator identity: %s" %
                               ", ".join(campaigns_without_identity))
        if len(campaign_identities) != 1:
            raise RuntimeError("campaigns name different simulator identities")
    if (normalized_capability(hardware_target[3]) != configured_target[1] or
            int(hardware_target[5]) != configured_target[2]):
        raise RuntimeError("hardware target cc/SM does not match configured target")
    overrides = {}
    for value in arguments.simulation:
        workload, separator, report = value.partition("=")
        if not separator:
            parser.error("--simulation must be WORKLOAD=REPORT")
        overrides[workload] = Path(report)
    peak_rss = {}
    for value in arguments.peak_rss:
        workload, separator, kib = value.partition("=")
        if not separator:
            parser.error("--peak-rss must be WORKLOAD=KIB")
        peak_rss[workload] = float(kib)
    elapsed = {}
    for value in arguments.elapsed:
        workload, separator, seconds = value.partition("=")
        if not separator:
            parser.error("--elapsed must be WORKLOAD=SECONDS")
        elapsed[workload] = float(seconds)

    identifiers = {workload["id"] for workload in manifest["workloads"]}
    supplied = set(overrides) | set(peak_rss) | set(elapsed)
    unknown = sorted(supplied - identifiers)
    if unknown:
        parser.error("override names unknown workload(s): %s" % ", ".join(unknown))

    rows = []
    report_entries = {}
    configured_targets = set()
    for workload in manifest["workloads"]:
        identifier = workload["id"]
        entry = dict(entries.get(identifier, {"id": identifier, "status": "not-run"}))
        entry["known_gap"] = workload.get("known_gap", "")
        sim_path = overrides.get(identifier)
        if sim_path is not None:
            comparison = override_comparison(entry, sim_path)
        else:
            comparison = entry.get("comparison", {})
            artifact = entry.get("artifacts", {}).get("simulation")
            sim_path = Path(artifact) if artifact else None
        if sim_path is not None and sim_path.is_file():
            configured_targets.add(simulation_target(read_sim(sim_path), str(sim_path)))
        entry["comparison"] = comparison
        report_entries[identifier] = entry
        rows.append(summarize(entry, comparison, sim_path, workload_scenario(workload),
                              peak_rss.get(identifier),
                              elapsed.get(identifier), identifier not in overrides))
    if any(target != configured_target for target in configured_targets):
        raise RuntimeError("simulation reports name different configured targets: %s" %
                           sorted(configured_targets))
    comparison_rows = None
    if arguments.accel_sim_baseline:
        baseline = load_accel_sim_baseline(arguments.accel_sim_baseline)
        summaries = {row["workload"]: row for row in rows}
        comparison_rows = compare_simulators(manifest["workloads"], report_entries,
                                             summaries, baseline, campaign_tracers)
        write_csv(arguments.comparison_csv, comparison_rows)
    scenario_rows = scenario_summary(manifest["workloads"], rows, report_entries)
    write_csv(arguments.csv, rows)
    if arguments.scenario_csv:
        write_csv(arguments.scenario_csv, scenario_rows)
    write_markdown(arguments.markdown, rows, scenario_rows, hardware_target,
                   configured_target, comparison_rows)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
