#!/usr/bin/env python3
"""Replay a fixed hardware/trace campaign with the current simulator."""

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
import time


class ReplayError(RuntimeError):
    pass


def load_json(path):
    with path.open("r", encoding="utf-8") as source:
        return json.load(source)


def write_json(path, value):
    with path.open("w", encoding="utf-8") as destination:
        json.dump(value, destination, indent=2, sort_keys=True)
        destination.write("\n")


def read_time_report(path):
    values = {}
    if not path.is_file():
        return values
    with path.open("r", encoding="utf-8") as source:
        for line in source:
            key, separator, value = line.strip().partition("=")
            if separator:
                values[key] = float(value)
    return values


def git_output(repo_root, *arguments):
    completed = subprocess.run(
        ["git", "-C", str(repo_root)] + list(arguments),
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if completed.returncode != 0:
        raise ReplayError(completed.stderr.strip() or "git command failed")
    return completed.stdout.strip()


def select_workloads(manifest, requested):
    workloads = manifest.get("workloads", [])
    if not requested:
        return workloads
    by_id = {workload["id"]: workload for workload in workloads}
    unknown = [identifier for identifier in requested if identifier not in by_id]
    if unknown:
        raise ReplayError("unknown workload(s): %s" % ", ".join(unknown))
    requested_set = set(requested)
    return [workload for workload in workloads if workload["id"] in requested_set]


def cmake_source(build_dir):
    cache = build_dir / "CMakeCache.txt"
    if not cache.is_file():
        raise ReplayError("build directory has no CMakeCache.txt: %s" % build_dir)
    prefix = "CMAKE_HOME_DIRECTORY:INTERNAL="
    with cache.open("r", encoding="utf-8") as source:
        for line in source:
            if line.startswith(prefix):
                return Path(line[len(prefix) :].strip()).resolve()
    raise ReplayError("build cache names no CMAKE_HOME_DIRECTORY: %s" % cache)


def require_inputs(repo_root, build_dir, campaign, workloads):
    source = cmake_source(build_dir)
    if source != repo_root:
        raise ReplayError(
            "build directory belongs to %s, not replay checkout %s" % (source, repo_root)
        )
    recorded_configs = campaign.get("nvarchsim", {}).get("configs", [])
    if not recorded_configs:
        raise ReplayError("hardware campaign records no simulator config set")
    configs = []
    for recorded in recorded_configs:
        path = Path(recorded)
        if path.is_absolute():
            try:
                path = path.relative_to(repo_root)
            except ValueError:
                path = Path("config") / path.name
        configs.append(repo_root / path)
    simulator = build_dir / "tools" / "nvas-sim" / "nvas-sim"
    time_tool = Path("/usr/bin/time")
    entries = {entry["id"]: entry for entry in campaign.get("workloads", [])}
    required = [simulator, time_tool] + configs
    for workload in workloads:
        entry = entries.get(workload["id"])
        if entry is None:
            raise ReplayError("hardware campaign has no %s entry" % workload["id"])
        artifacts = entry.get("artifacts", {})
        for name in ("trace", "nsys_kernels", "ncu_kernels"):
            value = artifacts.get(name)
            if not value:
                raise ReplayError(
                    "%s campaign entry has no %s artifact (status %s)"
                    % (workload["id"], name, entry.get("status", "unknown"))
                )
            path = Path(value)
            if not path.is_file():
                raise ReplayError(
                    "%s %s artifact is absent: %s" % (workload["id"], name, path)
                )
    absent = [str(path) for path in required if not path.is_file()]
    if absent:
        raise ReplayError("required replay input is absent:\n" + "\n".join(absent))
    reader = campaign.get("nvarchsim", {}).get("reader", "v2")
    if reader not in ("v1", "v2"):
        raise ReplayError("hardware campaign records unsupported reader: %s" % reader)
    full_gpu = campaign.get("nvarchsim", {}).get("full_gpu", True)
    if not isinstance(full_gpu, bool):
        raise ReplayError("hardware campaign records non-boolean full_gpu")
    return simulator, configs, time_tool, reader, full_gpu


def run_report(repo_root, manifest_path, campaign_path, output, results,
               accel_sim_baseline=None):
    command = [
        sys.executable,
        str(repo_root / "scripts" / "workload-report.py"),
        "--manifest",
        str(manifest_path),
        "--campaign",
        str(campaign_path),
        "--csv",
        str(output / "workload-summary.csv"),
        "--scenario-csv",
        str(output / "scenario-summary.csv"),
        "--markdown",
        str(output / "workload-summary.md"),
    ]
    if accel_sim_baseline:
        command.extend([
            "--accel-sim-baseline", str(accel_sim_baseline),
            "--comparison-csv", str(output / "simulator-comparison.csv"),
        ])
    for result in results:
        identifier = result["id"]
        command.extend(["--simulation", "%s=%s" % (identifier, result["report"])])
        command.extend(
            ["--elapsed", "%s=%s" % (identifier, result["elapsed_seconds"])]
        )
        command.extend(
            ["--peak-rss", "%s=%s" % (identifier, result["max_rss_kib"])]
        )
    completed = subprocess.run(
        command, check=False, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    if completed.returncode != 0:
        raise ReplayError("workload report failed:\n" + completed.stdout.strip())

    with (output / "workload-summary.csv").open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    return rows


def run_replay(arguments):
    repo_root = Path(__file__).resolve().parent.parent
    manifest_path = arguments.manifest.resolve()
    campaign_path = arguments.campaign.resolve()
    build_dir = arguments.build_dir.resolve()
    output = arguments.output.resolve()
    if output.exists():
        raise ReplayError("output directory already exists: %s" % output)
    accel_sim_baseline = None
    if arguments.accel_sim_baseline:
        accel_sim_baseline = arguments.accel_sim_baseline.resolve()
        if not accel_sim_baseline.is_file():
            raise ReplayError("Accel-Sim baseline is absent: %s" % accel_sim_baseline)
        baseline_document = load_json(accel_sim_baseline)
        if (baseline_document.get("schema_version") != 1 or
                not isinstance(baseline_document.get("workloads"), list)):
            raise ReplayError("invalid Accel-Sim baseline schema: %s" % accel_sim_baseline)
        baseline_tracer = baseline_document.get("tracer", {})
        if (baseline_tracer.get("name") != "accel-sim" or
                baseline_tracer.get("format") != "traceg" or
                not baseline_tracer.get("path")):
            raise ReplayError("invalid Accel-Sim tracer provenance: %s" %
                              accel_sim_baseline)

    manifest = load_json(manifest_path)
    campaign = load_json(campaign_path)
    resolved_manifest = campaign.get("resolved_manifest")
    if resolved_manifest and Path(resolved_manifest).is_file():
        manifest_path = Path(resolved_manifest).resolve()
        manifest = load_json(manifest_path)
    if accel_sim_baseline:
        campaign_tracer = campaign.get("nvarchsim", {}).get("tracer", {})
        if (campaign_tracer.get("name") != "nvarchsim" or
                campaign_tracer.get("format") != "nvtrc-v2" or
                not campaign_tracer.get("path")):
            raise ReplayError("campaign records no nvarchsim tracer provenance")
        if Path(campaign_tracer["path"]) == Path(baseline_tracer["path"]):
            raise ReplayError("Accel-Sim and nvarchsim must not share a trace tool")
    workloads = select_workloads(manifest, arguments.workload)
    if not workloads:
        raise ReplayError("no workloads selected")
    simulator, configs, time_tool, reader, full_gpu = require_inputs(
        repo_root, build_dir, campaign, workloads
    )

    output.mkdir(parents=True)
    selected_manifest = dict(manifest)
    selected_manifest["workloads"] = workloads
    if campaign.get("model_target"):
        selected_manifest["model_target"] = campaign["model_target"]
    selected_manifest_path = output / "manifest.json"
    write_json(selected_manifest_path, selected_manifest)

    binary = simulator.stat()
    replay = {
        "schema_version": 1,
        "status": "running",
        "baseline": {
            "campaign": str(campaign_path),
            "target": campaign.get("target", {}),
            "cuda_version": campaign.get("cuda_version"),
            "gpu_app_collection": campaign.get("gpu_app_collection", {}),
            "nvarchsim": campaign.get("nvarchsim", {}),
        },
        "manifest": str(manifest_path),
        "nvarchsim": {
            "commit": git_output(repo_root, "rev-parse", "HEAD"),
            "status": git_output(repo_root, "status", "--short"),
            "build_dir": str(build_dir),
            "simulator": {
                "path": str(simulator),
                "size_bytes": binary.st_size,
                "mtime_ns": binary.st_mtime_ns,
            },
            "configs": [str(path) for path in configs],
        },
        "workloads": [],
    }
    if accel_sim_baseline:
        replay["baseline"]["accel_sim"] = str(accel_sim_baseline)
    replay_path = output / "replay.json"
    write_json(replay_path, replay)

    results = []
    entries = {entry["id"]: entry for entry in campaign["workloads"]}
    for workload in workloads:
        identifier = workload["id"]
        root = output / identifier
        root.mkdir()
        report = root / "simulation.txt"
        timing = root / "simulation.time"
        stdout = root / "simulation.stdout"
        stderr = root / "simulation.stderr"
        trace = Path(entries[identifier]["artifacts"]["trace"])

        simulator_command = [str(simulator)]
        for config in configs:
            simulator_command.extend(["--config", str(config)])
        simulator_command.extend(["--reader", reader])
        if full_gpu:
            simulator_command.append("--full-gpu")
        simulator_command.extend(["--report", str(report), str(trace)])
        command = [
            str(time_tool),
            "-f",
            "elapsed_seconds=%e\nmax_rss_kib=%M",
            "-o",
            str(timing),
        ] + simulator_command

        started = time.monotonic()
        with stdout.open("w", encoding="utf-8") as out, stderr.open(
            "w", encoding="utf-8"
        ) as err:
            completed = subprocess.run(command, check=False, stdout=out, stderr=err)
        measured = read_time_report(timing)
        result = {
            "id": identifier,
            "command": command,
            "exit_code": completed.returncode,
            "wall_seconds": time.monotonic() - started,
            "elapsed_seconds": measured.get("elapsed_seconds"),
            "max_rss_kib": measured.get("max_rss_kib"),
            "report": str(report),
            "stdout": str(stdout),
            "stderr": str(stderr),
        }
        replay["workloads"].append(result)
        write_json(replay_path, replay)
        if (
            completed.returncode != 0
            or not report.is_file()
            or report.stat().st_size == 0
            or result["elapsed_seconds"] is None
            or result["max_rss_kib"] is None
        ):
            message = "%s replay failed; see %s" % (identifier, stderr)
            replay["status"] = "failed"
            replay["failure"] = message
            write_json(replay_path, replay)
            raise ReplayError(message)
        results.append(result)
        print(
            "completed %s elapsed=%.3fs rss=%.0f KiB"
            % (identifier, result["elapsed_seconds"], result["max_rss_kib"]),
            flush=True,
        )

    try:
        rows = run_report(
            repo_root, selected_manifest_path, campaign_path, output, results,
            accel_sim_baseline
        )
    except ReplayError as error:
        replay["status"] = "failed"
        replay["failure"] = str(error)
        write_json(replay_path, replay)
        raise
    replay["summary"] = {
        "csv": str(output / "workload-summary.csv"),
        "scenario_csv": str(output / "scenario-summary.csv"),
        "markdown": str(output / "workload-summary.md"),
    }
    if arguments.accel_sim_baseline:
        replay["summary"]["simulator_comparison_csv"] = str(
            output / "simulator-comparison.csv"
        )
    blocked = [row["workload"] for row in rows if row["status"] != "ok"]
    if blocked:
        message = "replay report rejected workload(s): %s" % ", ".join(blocked)
        replay["status"] = "blocked"
        replay["failure"] = message
        write_json(replay_path, replay)
        raise ReplayError(message)
    replay["status"] = "ok"
    write_json(replay_path, replay)
    return 0


def parser():
    repo_root = Path(__file__).resolve().parent.parent
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument(
        "--manifest", type=Path, default=repo_root / "config" / "accel_sim_workloads.json"
    )
    result.add_argument("--campaign", type=Path, required=True)
    result.add_argument("--build-dir", type=Path, required=True)
    result.add_argument("--output", type=Path, required=True)
    result.add_argument("--accel-sim-baseline", type=Path)
    result.add_argument("--workload", action="append", default=[])
    return result


def main(argv):
    try:
        return run_replay(parser().parse_args(argv[1:]))
    except (OSError, ValueError, KeyError, ReplayError) as error:
        print("workload-replay: %s" % error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
