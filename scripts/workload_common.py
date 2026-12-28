#!/usr/bin/env python3
"""Shared hardware collection and replay comparison helpers."""

import csv
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import time


PMU_METRICS = [
    # Instruction-shape and execution-pipe counters. These are warp-level
    # counts, matching the unit of a v2 trace row and the SmStats issue ledger.
    "smsp__inst_executed_op_global_ld.sum",
    "smsp__inst_executed_op_global_st.sum",
    "smsp__inst_executed_op_global_red.sum",
    "smsp__inst_executed_op_shared_ld.sum",
    "smsp__inst_executed_op_shared_st.sum",
    "smsp__inst_executed_op_shared_atom.sum",
    "smsp__inst_executed_pipe_lsu.sum",
    "smsp__inst_executed_pipe_adu.sum",
    "smsp__inst_executed_pipe_alu.sum",
    "smsp__inst_executed_pipe_fma.sum",
    "smsp__inst_executed_pipe_fp64.sum",
    "smsp__inst_executed_pipe_tensor.sum",
    "smsp__inst_executed_pipe_cbu.sum",
    "smsp__inst_executed_pipe_uniform.sum",
    "smsp__inst_executed_pipe_xu.sum",
    # Named issue reasons are retained as diagnostics. Their NCU attribution
    # is not identical to the model's mutually exclusive blocker counters.
    "smsp__warps_issue_stalled_lg_throttle.sum",
    "smsp__warps_issue_stalled_mio_throttle.sum",
    "smsp__warps_issue_stalled_long_scoreboard.sum",
    "smsp__warps_issue_stalled_short_scoreboard.sum",
    # Operation-specific L1 traffic and L2 traffic controls.
    "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
    "l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum",
    "l1tex__t_sectors_pipe_lsu_mem_global_op_st_lookup_hit.sum",
    "l1tex__t_sectors_pipe_lsu_mem_global_op_st_lookup_miss.sum",
    "lts__t_sectors_op_read_lookup_hit.sum",
    "lts__t_sectors_op_read_lookup_miss.sum",
    "lts__t_sectors_op_write_lookup_hit.sum",
    "lts__t_sectors_op_write_lookup_miss.sum",
    "dram__sectors_read.sum",
    "dram__sectors_write.sum",
]

NCU_METRICS = [
    "gpu__time_duration.sum",
    "sm__cycles_elapsed.avg",
    "sm__cycles_elapsed.max",
    "smsp__inst_executed.sum",
    "dram__bytes_read.sum",
    "dram__bytes_write.sum",
    "lts__t_sectors_op_read.sum",
    "lts__t_sectors_op_write.sum",
    "l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_hit.sum",
    "l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_miss.sum",
] + PMU_METRICS


class CampaignError(RuntimeError):
    pass


def command_output(command, environment=None):
    completed = subprocess.run(command, check=False, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, text=True,
                               env=environment)
    if completed.returncode != 0:
        raise CampaignError("%s failed: %s" %
                            (" ".join(command), completed.stderr.strip()))
    return completed.stdout.strip()


def device_query_sm_count(output):
    matched = re.search(r"\((\d+)\) Multiprocessors", output)
    if not matched:
        matched = re.search(r"^device\.sm_count = (\d+)$", output, re.MULTILINE)
    if not matched:
        raise CampaignError("deviceQuery output reports no multiprocessor count")
    return int(matched.group(1))


def validate_target(manifest, cuda_root):
    target = manifest["target"]
    hostname = command_output(["hostname"])
    expected_hostname = target.get("hostname")
    if expected_hostname and hostname != expected_hostname:
        raise CampaignError("hardware campaign must run on %s, found %s" %
                            (expected_hostname, hostname))
    query = ["nvidia-smi", "--id=%d" % target["device"],
             "--query-gpu=name,compute_cap,driver_version",
             "--format=csv,noheader"]
    fields = [field.strip() for field in command_output(query).split(",")]
    try:
        expected_capability = int(str(target["compute_capability"]).replace(".", ""))
        observed_capability = int(fields[1].replace(".", "")) if len(fields) > 1 else -1
        expected_sms = int(target["sm_count"])
    except (TypeError, ValueError):
        raise CampaignError("target has invalid compute capability or SM count")
    if (len(fields) != 3 or fields[0] != target["gpu_name"] or
            observed_capability != expected_capability):
        raise CampaignError("device %d is %r, expected %s cc %s" %
                            (target["device"], fields, target["gpu_name"],
                             target["compute_capability"]))
    requested_query = os.environ.get("NVARCHSIM_DEVICE_QUERY")
    device_query = (Path(requested_query) if requested_query else
                    cuda_root / "extras" / "demo_suite" / "deviceQuery")
    if not device_query.is_file() or not os.access(device_query, os.X_OK):
        raise CampaignError("target validation requires executable %s" % device_query)
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = str(target["device"])
    observed_sms = device_query_sm_count(
        command_output([str(device_query)], environment))
    if observed_sms != expected_sms:
        raise CampaignError("device %d has %d SMs, expected %d" %
                            (target["device"], observed_sms,
                             expected_sms))
    hardware = {"hostname": hostname, "device": target["device"], "gpu": fields[0],
                "compute_capability": fields[1], "sm_count": observed_sms,
                "driver": fields[2], "clock_control": "none"}
    if target.get("ssh_alias"):
        hardware["ssh_alias"] = target["ssh_alias"]
    return hardware


def clean_environment(device, cuda_root):
    environment = os.environ.copy()
    for name in list(environment):
        if name == "CUDA_INJECTION64_PATH" or name.startswith("NVTRC_"):
            del environment[name]
    environment["CUDA_VISIBLE_DEVICES"] = str(device)
    environment["PATH"] = str(cuda_root / "bin") + os.pathsep + environment.get("PATH", "")
    return environment


def run_logged(command, cwd, environment, log_path):
    began = time.monotonic()
    with log_path.open("wb") as log:
        # Long inference replays must run to natural completion; do not add a timeout.
        completed = subprocess.run(command, cwd=str(cwd), env=environment, check=False,
                                   stdout=log, stderr=subprocess.STDOUT)
    return {"command": command, "exit_code": completed.returncode,
            "wall_seconds": time.monotonic() - began, "log": str(log_path)}


def parse_nsys_database(path):
    connection = sqlite3.connect(str(path))
    try:
        rows = connection.execute(
            "SELECT strings.value, kernels.start, kernels.end, kernels.gridX, kernels.gridY, "
            "kernels.gridZ, kernels.blockX, kernels.blockY, kernels.blockZ, "
            "kernels.dynamicSharedMemory FROM CUPTI_ACTIVITY_KIND_KERNEL AS kernels "
            "LEFT JOIN StringIds AS strings ON strings.id = kernels.shortName "
            "ORDER BY kernels.start"
        ).fetchall()
    finally:
        connection.close()
    return [{"index": index, "name": row[0], "start_ns": row[1], "end_ns": row[2],
             "duration_ns": row[2] - row[1], "grid": list(row[3:6]),
             "block": list(row[6:9]), "dynamic_shared_bytes": row[9]}
            for index, row in enumerate(rows)]


def numeric_metric(text):
    cleaned = text.replace(",", "").strip()
    try:
        number = float(cleaned)
    except ValueError:
        return cleaned
    return int(number) if number.is_integer() else number


def parse_ncu_csv(path):
    with path.open("r", encoding="utf-8") as handle:
        lines = handle.readlines()
    first = next((index for index, line in enumerate(lines) if line.startswith('"ID"')), None)
    if first is None:
        raise CampaignError("NCU output has no CSV header: %s" % path)
    reader = csv.DictReader(lines[first:])
    kernels = []
    by_id = {}
    for row in reader:
        identifier = int(row["ID"])
        if identifier not in by_id:
            held = {"index": identifier, "name": row["Kernel Name"],
                    "grid": row["Grid Size"], "block": row["Block Size"], "metrics": {}}
            by_id[identifier] = held
            kernels.append(held)
        by_id[identifier]["metrics"][row["Metric Name"]] = numeric_metric(row["Metric Value"])
    kernels.sort(key=lambda kernel: kernel["index"])
    return kernels


def read_sim_report(path):
    values = {}
    with path.open("r", encoding="utf-8") as handle:
        for raw in handle:
            if " = " not in raw or raw.startswith("#"):
                continue
            key, value = raw.rstrip("\n").split(" = ", 1)
            values[key] = value
    return values


def simulation_report_has_identity(path):
    if not path.is_file() or path.stat().st_size == 0:
        return False
    values = read_sim_report(path)
    return all(values.get(key) for key in (
        "sim.target.sku", "sim.target.compute_capability", "sim.target.sm_count"))


def integer(values, key, default=0):
    try:
        return int(values.get(key, default))
    except (TypeError, ValueError):
        return default


def compare_launches(nsys_kernels, ncu_kernels, sim):
    launch_count = integer(sim, "gpu.launches")
    blockers = []
    if sim.get("sim.fault.identifier", "none") != "none":
        blockers.append("simulator fault: " + sim.get("sim.fault.detail", "unknown"))
    target_sms = integer(sim, "sim.target.sm_count")
    modeled_sms = integer(sim, "sim.modeled_sm_count", target_sms)
    if modeled_sms != target_sms:
        blockers.append("modeled SM count %d differs from physical target %d; "
                        "report is throughput-only" % (modeled_sms, target_sms))
    if len(nsys_kernels) != launch_count or len(ncu_kernels) != launch_count:
        blockers.append("launch counts differ: nsys=%d ncu=%d sim=%d" %
                        (len(nsys_kernels), len(ncu_kernels), launch_count))
    unknown_conflicts = sum(int(value) for key, value in sim.items()
                            if key.endswith(".shared-conflict-unknown"))
    if unknown_conflicts:
        blockers.append("%d shared accesses have unknown conflict degree" % unknown_conflicts)
    if integer(sim, "gpu.sm.tensor_rows_unsupported"):
        blockers.append("simulator reached unsupported tensor rows")

    comparisons = []
    count = min(len(nsys_kernels), len(ncu_kernels), launch_count)
    for index in range(count):
        ctas = integer(sim, "gpu.launch_%d.ctas" % index)
        completed = integer(sim, "gpu.launch_%d.ctas_completed" % index)
        if ctas != completed:
            blockers.append("launch %d completed %d of %d CTAs" %
                            (index, completed, ctas))
        hardware_cycles = ncu_kernels[index]["metrics"].get("sm__cycles_elapsed.max")
        simulated_cycles = integer(sim, "gpu.launch_%d.cycles" % index)
        signed_error = None
        absolute_error = None
        if isinstance(hardware_cycles, (int, float)) and hardware_cycles > 0:
            signed_error = 100.0 * (simulated_cycles - hardware_cycles) / hardware_cycles
            absolute_error = abs(signed_error)
        comparisons.append({
            "index": index,
            "kernel": nsys_kernels[index]["name"],
            "hardware_duration_ns": nsys_kernels[index]["duration_ns"],
            "hardware_cycles_ncu": hardware_cycles,
            "simulated_cycles": simulated_cycles,
            "signed_error_percent": signed_error,
            "absolute_error_percent": absolute_error,
            "ctas": ctas,
            "shared_carveout_bytes": integer(
                sim, "gpu.launch_%d.shared_carveout_bytes" % index),
            "l1_capacity_bytes": integer(sim, "gpu.launch_%d.l1_capacity_bytes" % index),
        })
    errors = [row["absolute_error_percent"] for row in comparisons
              if row["absolute_error_percent"] is not None]
    return {"eligible": not blockers, "blockers": blockers, "launches": comparisons,
            "mape_percent": sum(errors) / len(errors) if errors else None,
            "simulator_run_seconds": float(sim.get("sim.elapsed.run_seconds", 0.0)),
            "hardware_kernel_time_ns": sum(row["duration_ns"] for row in nsys_kernels)}


def write_json(path, value):
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")


def read_time_report(path):
    values = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            key, separator, value = line.strip().partition("=")
            if separator:
                values[key] = float(value)
    return values
