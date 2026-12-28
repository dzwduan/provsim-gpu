#!/usr/bin/env python3
"""Collect scenario-balanced inference hardware, trace, and replay lanes."""

import argparse
import json
import os
from pathlib import Path
import shutil
import string
import subprocess
import sys

SCRIPT_DIRECTORY = str(Path(__file__).resolve().parent)
if SCRIPT_DIRECTORY not in sys.path:
    sys.path.insert(0, SCRIPT_DIRECTORY)

from workload_common import CampaignError, NCU_METRICS, clean_environment
from workload_common import command_output, compare_launches, parse_ncu_csv
from workload_common import parse_nsys_database, read_sim_report, read_time_report
from workload_common import run_logged, simulation_report_has_identity
from workload_common import validate_target, write_json
from workload_lane import (config_paths, lane_path, legacy_lane,
                           load_lane, recorded_config_paths,
                           resolved_target, select_cuda_version, sm_version,
                           validate_lane_files)


def load_manifest(path):
    try:
        with path.open("r", encoding="utf-8") as handle:
            manifest = json.load(handle)
    except (OSError, json.JSONDecodeError) as problem:
        raise CampaignError("cannot load %s: %s" % (path, problem))
    if manifest.get("schema_version") != 1:
        raise CampaignError("%s: schema_version must be 1" % path)
    workloads = manifest.get("workloads")
    if not isinstance(workloads, list) or not workloads:
        raise CampaignError("%s: workloads must be a non-empty array" % path)
    identifiers = [workload.get("id") for workload in workloads]
    if any(not identifier for identifier in identifiers) or len(set(identifiers)) != len(identifiers):
        raise CampaignError("%s: workload ids must be non-empty and unique" % path)
    for workload in workloads:
        identifier = workload["id"]
        for field in ("scenario", "phase", "working_directory"):
            if not isinstance(workload.get(field), str) or not workload[field].strip():
                raise CampaignError("%s: workload %s has no %s" % (path, identifier, field))
        command = workload.get("command")
        if not isinstance(command, list) or not command or not all(
                isinstance(value, str) and value for value in command):
            raise CampaignError("%s: workload %s has an invalid command" %
                                (path, identifier))
        expected = workload.get("forward", {}).get("expected_launches")
        if not isinstance(expected, int) or expected <= 0:
            raise CampaignError("%s: workload %s has no positive expected launch count" %
                                (path, identifier))
    return manifest


def select_workloads(manifest, names):
    by_name = {workload["id"]: workload for workload in manifest["workloads"]}
    if not names:
        return manifest["workloads"]
    unknown = [name for name in names if name not in by_name]
    if unknown:
        raise CampaignError("unknown workload(s): %s" % ", ".join(unknown))
    selected = set(names)
    return [workload for workload in manifest["workloads"]
            if workload["id"] in selected]


def expand_text(value, identifier, environment=None):
    values = os.environ.copy()
    if environment is not None:
        values.update(environment)
    expanded = string.Template(value).safe_substitute(values)
    if "${" in expanded:
        raise CampaignError("%s contains an unresolved environment variable: %s" %
                            (identifier, value))
    return expanded


def resolve_path(value, working_directory, identifier, environment=None):
    path = Path(expand_text(value, identifier, environment))
    return path if path.is_absolute() else working_directory / path


def campaign_environment(repo_root, lane, cuda_root):
    target = lane["target"]
    sm = sm_version(target["compute_capability"])
    environment = clean_environment(target["device"], cuda_root)
    environment.update({
        "NVARCHSIM_SOURCE_ROOT": str(repo_root),
        "NVARCHSIM_CUDA_ROOT": str(cuda_root),
        "NVARCHSIM_CUDA_ARCH_FLAG": "-arch=sm_%d" % sm,
        "NVARCHSIM_CUDA_ARCH_SUFFIX": "sm%d" % sm,
    })
    environment.setdefault("NVARCHSIM_PYTHON", sys.executable)
    return environment


def workload_environment(base, workload):
    environment = base.copy()
    for name, raw_value in workload.get("environment", {}).items():
        value = expand_text(str(raw_value), workload["id"], environment)
        if name.endswith("_PREFIX"):
            destination = name[:-7]
            environment[destination] = value + os.pathsep + environment.get(destination, "")
        else:
            environment[name] = value
    return environment


def workload_command(workload, environment=None):
    return [expand_text(value, workload["id"], environment)
            for value in workload["command"]]


def working_directory(workload, environment=None):
    return Path(expand_text(workload["working_directory"], workload["id"],
                            environment)).resolve()


def require_file(path, size, description, failures):
    if not path.is_file():
        failures.append("%s absent: %s" % (description, path))
    elif size is not None and path.stat().st_size != size:
        failures.append("%s has %d bytes, expected %d: %s" %
                        (description, path.stat().st_size, size, path))


def validate_assets(workload, base_environment):
    identifier = workload["id"]
    environment = workload_environment(base_environment, workload)
    cwd = working_directory(workload, environment)
    failures = []
    if not cwd.is_dir():
        failures.append("working directory absent: %s" % cwd)
    command = workload_command(workload, environment)
    executable = (resolve_path(command[0], cwd, identifier, environment)
                  if "/" in command[0] else None)
    if executable is not None:
        if not executable.is_file() or not os.access(executable, os.X_OK):
            failures.append("command is not executable: %s" % executable)
    elif shutil.which(command[0], path=environment.get("PATH")) is None:
        failures.append("command is not on PATH: %s" % command[0])

    runtime = workload.get("runtime", {})
    binary = runtime.get("binary")
    if binary:
        require_file(resolve_path(binary, cwd, identifier, environment),
                     runtime.get("binary_size_bytes"), "%s binary" % identifier, failures)
    weights = workload.get("weights", {})
    if weights.get("file"):
        require_file(resolve_path(weights["file"], cwd, identifier, environment),
                     weights.get("size_bytes"), "%s weights" % identifier, failures)
    for asset in workload.get("inputs", []):
        require_file(resolve_path(asset["file"], cwd, identifier, environment),
                     asset.get("size_bytes"), "%s input" % identifier, failures)
    source = workload.get("source", {})
    if source.get("file"):
        require_file(resolve_path(source["file"], cwd, identifier, environment), None,
                     "%s source" % identifier, failures)
    if source.get("checkout") and source.get("commit"):
        checkout = Path(expand_text(source["checkout"], identifier, environment))
        if not checkout.is_dir():
            failures.append("source checkout absent: %s" % checkout)
        else:
            revision = command_output(["git", "-C", str(checkout), "rev-parse", "HEAD"])
            if revision != source["commit"]:
                failures.append("source checkout is at %s, expected %s" %
                                (revision, source["commit"]))
            if command_output(["git", "-C", str(checkout), "status", "--porcelain"]):
                failures.append("source checkout is dirty: %s" % checkout)
    if failures:
        raise CampaignError("%s:\n%s" % (identifier, "\n".join(failures)))
    return {"working_directory": str(cwd), "command": command}


def prepare_workloads(workloads, base_environment):
    for workload in workloads:
        build = workload.get("build")
        if build:
            cwd = Path(expand_text(build["working_directory"], workload["id"],
                                   base_environment)).resolve()
            command = [expand_text(value, workload["id"], base_environment)
                       for value in build["command"]]
            output = build.get("output_directory")
            if output:
                Path(expand_text(output, workload["id"], base_environment)).mkdir(
                    parents=True, exist_ok=True)
            completed = subprocess.run(command, cwd=str(cwd), env=base_environment, check=False)
            if completed.returncode != 0:
                raise CampaignError("%s build failed with exit %d" %
                                    (workload["id"], completed.returncode))
        validate_assets(workload, base_environment)


def validate_binary_targets(workloads, cuda_root, architecture, environment=None):
    cuobjdump = cuda_root / "bin" / "cuobjdump"
    if not cuobjdump.is_file() or not os.access(cuobjdump, os.X_OK):
        raise CampaignError("native workload validation requires executable %s" % cuobjdump)
    failures = []
    for workload in workloads:
        runtime = workload.get("runtime", {})
        if runtime.get("kind") != "native-cuda" or not runtime.get("binary"):
            continue
        run_environment = workload_environment(environment, workload)
        cwd = working_directory(workload, run_environment)
        binary = resolve_path(runtime["binary"], cwd, workload["id"], run_environment)
        images = command_output([str(cuobjdump), "-lelf", str(binary)])
        expected_image = "sm_%d.cubin" % sm_version(architecture)
        if expected_image not in images:
            failures.append("%s binary has no %s: %s" %
                            (workload["id"], expected_image, binary))
    if failures:
        raise CampaignError("\n".join(failures))


def git_output(repo_root, *arguments):
    return command_output(["git", "-C", str(repo_root)] + list(arguments))


def source_identity(repo_root):
    try:
        return (git_output(repo_root, "rev-parse", "HEAD"),
                git_output(repo_root, "status", "--short"))
    except CampaignError:
        commit = os.environ.get("NVARCHSIM_SOURCE_COMMIT")
        status = os.environ.get("NVARCHSIM_SOURCE_DIRTY")
        if not commit or status is None:
            raise CampaignError(
                "source tree has no usable Git metadata; set NVARCHSIM_SOURCE_COMMIT and "
                "NVARCHSIM_SOURCE_DIRTY for a synchronized test tree")
        return commit, status


def expected_launches(workload):
    return workload["forward"]["expected_launches"]


def record_failure(campaign, output, entry, status):
    entry["status"] = status
    campaign["workloads"].append(entry)
    write_json(output / "campaign.json", campaign)


def write_reports(repo_root, manifest_path, campaign_path, output):
    command = [
        sys.executable, str(repo_root / "scripts" / "workload-report.py"),
        "--manifest", str(manifest_path), "--campaign", str(campaign_path),
        "--csv", str(output / "workload-summary.csv"),
        "--scenario-csv", str(output / "scenario-summary.csv"),
        "--markdown", str(output / "workload-summary.md"),
    ]
    completed = subprocess.run(command, check=False, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True)
    if completed.returncode != 0:
        raise CampaignError("workload report failed:\n" + completed.stdout.strip())


def run_campaign(manifest, manifest_path, lane, lane_manifest_path,
                 cuda_version, cuda_root, hardware, build_dir, output,
                 workloads):
    repo_root = Path(__file__).resolve().parent.parent
    ncu = cuda_root / "bin" / "ncu"
    nsys_path = shutil.which("nsys")
    if not nsys_path:
        raise CampaignError("nsys is not on PATH")
    nsys = Path(nsys_path)
    time_tool = Path("/usr/bin/time")
    tracer = build_dir / "nvtrc_trace.so"
    simulator = build_dir / "tools" / "nvas-sim" / "nvas-sim"
    writer_config = lane_path(repo_root, lane, "trace_writer_config")
    configs = config_paths(repo_root, lane)
    required = [ncu, nsys, time_tool, tracer, simulator, writer_config] + configs
    absent = [str(path) for path in required if not path.exists()]
    if absent:
        raise CampaignError("required campaign input is absent:\n" + "\n".join(absent))
    if output.exists():
        raise CampaignError("output directory already exists: %s" % output)
    output.mkdir(parents=True)
    selected_manifest = dict(manifest)
    selected_manifest["workloads"] = workloads
    selected_manifest_path = output / "manifest.json"
    write_json(selected_manifest_path, selected_manifest)

    environment = campaign_environment(repo_root, lane, cuda_root)
    for workload in workloads:
        validate_assets(workload, environment)
    source_commit, source_status = source_identity(repo_root)
    simulator_file = simulator.stat()
    tracer_file = tracer.stat()
    campaign = {
        "schema_version": 1,
        "kind": "inference",
        "manifest": str(manifest_path),
        "selected_manifest": str(selected_manifest_path),
        "lane": str(lane_manifest_path) if lane_manifest_path else None,
        "lane_id": lane["id"],
        "cuda_version": cuda_version,
        "toolchain": dict(lane["toolchain"]),
        "model_target": lane["model_target"],
        "target": hardware,
        "nvarchsim": {
            "commit": source_commit,
            "status": source_status,
            "configs": recorded_config_paths(repo_root, configs),
            "reader": lane["simulation"]["reader"],
            "full_gpu": bool(lane["simulation"].get("full_gpu", True)),
            "simulator": {"path": str(simulator.resolve()),
                          "size_bytes": simulator_file.st_size,
                          "mtime_ns": simulator_file.st_mtime_ns},
            "tracer": {"name": "nvarchsim", "path": str(tracer.resolve()),
                       "format": "nvtrc-v2", "size_bytes": tracer_file.st_size,
                       "mtime_ns": tracer_file.st_mtime_ns},
        },
        "workloads": [],
    }
    campaign["toolchain"]["cuda_version"] = cuda_version
    campaign["toolchain"]["cuda_root"] = str(cuda_root)
    campaign["resolved_manifest"] = str(selected_manifest_path)
    selected_manifest.update({"target": resolved_target(lane, hardware),
                              "model_target": lane["model_target"],
                              "toolchain": campaign["toolchain"],
                              "simulation": lane["simulation"],
                              "lane_id": lane["id"]})
    write_json(selected_manifest_path, selected_manifest)
    campaign_path = output / "campaign.json"
    write_json(campaign_path, campaign)
    failed = False

    for workload in workloads:
        identifier = workload["id"]
        root = output / identifier
        root.mkdir()
        run_environment = workload_environment(environment, workload)
        cwd = working_directory(workload, run_environment)
        command = workload_command(workload, run_environment)
        entry = {"id": identifier, "scenario": workload["scenario"],
                 "phase": workload["phase"], "family": workload.get("family"),
                 "primary_aggregate": workload.get("primary_aggregate", True),
                 "representativeness": workload.get("representativeness", "application"),
                 "expected_launches": expected_launches(workload),
                 "command": command, "working_directory": str(cwd)}

        nsys_dir = root / "nsys"
        nsys_dir.mkdir()
        report_base = nsys_dir / "hardware"
        nsys_command = [str(nsys), "profile", "--trace=cuda", "--sample=none",
                        "--cpuctxsw=none", "--force-overwrite=true",
                        "--output=" + str(report_base)] + command
        entry["nsys"] = run_logged(nsys_command, cwd, run_environment,
                                    nsys_dir / "program.log")
        if entry["nsys"]["exit_code"] != 0:
            record_failure(campaign, output, entry, "nsys-failed")
            failed = True
            continue
        sqlite_path = nsys_dir / "hardware.sqlite"
        export = subprocess.run([str(nsys), "export", "--type=sqlite",
                                 "--force-overwrite=true", "--output=" + str(sqlite_path),
                                 str(report_base) + ".nsys-rep"], check=False,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if export.returncode != 0:
            raise CampaignError("nsys export failed for %s: %s" %
                                (identifier, export.stdout.strip()))
        nsys_kernels = parse_nsys_database(sqlite_path)
        write_json(nsys_dir / "kernels.json", nsys_kernels)
        if len(nsys_kernels) != expected_launches(workload):
            entry["observed_launches"] = len(nsys_kernels)
            entry["artifacts"] = {"nsys_kernels": str(nsys_dir / "kernels.json")}
            record_failure(campaign, output, entry, "hardware-launch-mismatch")
            failed = True
            continue

        ncu_dir = root / "ncu"
        ncu_dir.mkdir()
        ncu_csv = ncu_dir / "hardware.csv"
        ncu_command = [str(ncu), "--target-processes", "application-only",
                       "--cache-control", "none",
                       "--clock-control", "none", "--metrics", ",".join(NCU_METRICS),
                       "--csv", "--log-file", str(ncu_csv)] + command
        entry["ncu"] = run_logged(ncu_command, cwd, run_environment,
                                   ncu_dir / "program.log")
        if entry["ncu"]["exit_code"] != 0:
            record_failure(campaign, output, entry, "ncu-failed")
            failed = True
            continue
        ncu_kernels = parse_ncu_csv(ncu_csv)
        write_json(ncu_dir / "kernels.json", ncu_kernels)
        if len(ncu_kernels) != expected_launches(workload):
            entry["observed_launches"] = len(ncu_kernels)
            record_failure(campaign, output, entry, "hardware-launch-mismatch")
            failed = True
            continue

        trace_dir = root / "trace"
        trace_dir.mkdir()
        trace_path = trace_dir / (identifier + ".nvtrc")
        trace_environment = run_environment.copy()
        trace_environment.update({"CUDA_INJECTION64_PATH": str(tracer.resolve()),
                                  "NVTRC_OUT": str(trace_path),
                                  "NVTRC_SPOOL": str(trace_dir / (identifier + ".spool")),
                                  "NVTRC_V2_CONFIG": str(writer_config)})
        for name, value in workload.get("trace_environment", {}).items():
            trace_environment[name] = expand_text(str(value), identifier,
                                                  trace_environment)
        entry["trace"] = run_logged(command, cwd, trace_environment,
                                     trace_dir / "program.log")
        if entry["trace"]["exit_code"] != 0 or not trace_path.is_file():
            record_failure(campaign, output, entry, "trace-failed")
            failed = True
            continue

        sim_report = trace_dir / "simulation.txt"
        simulator_command = [str(simulator)]
        for config in configs:
            simulator_command.extend(["--config", str(config)])
        simulator_command.extend(["--reader", lane["simulation"]["reader"]])
        if lane["simulation"].get("full_gpu", True):
            simulator_command.append("--full-gpu")
        simulator_command.extend(["--report", str(sim_report), str(trace_path)])
        time_report = trace_dir / "simulation.time"
        sim_command = [str(time_tool), "-f", "elapsed_seconds=%e\nmax_rss_kib=%M",
                       "-o", str(time_report)] + simulator_command
        entry["replay"] = run_logged(sim_command, trace_dir, environment,
                                      trace_dir / "simulation.log")
        if time_report.is_file():
            entry["replay"].update(read_time_report(time_report))
        if not simulation_report_has_identity(sim_report):
            entry["artifacts"] = {
                "nsys_kernels": str(nsys_dir / "kernels.json"),
                "ncu_kernels": str(ncu_dir / "kernels.json"),
                "trace": str(trace_path), "simulation": str(sim_report)}
            record_failure(campaign, output, entry, "replay-failed")
            failed = True
            continue
        sim = read_sim_report(sim_report)
        entry["comparison"] = compare_launches(nsys_kernels, ncu_kernels, sim)
        entry["artifacts"] = {"nsys_kernels": str(nsys_dir / "kernels.json"),
                              "ncu_kernels": str(ncu_dir / "kernels.json"),
                              "trace": str(trace_path), "simulation": str(sim_report)}
        entry["status"] = "ok" if entry["replay"]["exit_code"] == 0 else "replay-failed"
        failed = failed or entry["status"] != "ok" or not entry["comparison"]["eligible"]
        campaign["workloads"].append(entry)
        write_json(campaign_path, campaign)

    write_reports(repo_root, selected_manifest_path, campaign_path, output)
    return 1 if failed else 0


def parser(default_manifest):
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--manifest", type=Path, default=default_manifest)
    result.add_argument("--lane", type=Path,
                        help="target and simulation lane manifest")
    subcommands = result.add_subparsers(dest="action", required=True)
    listing = subcommands.add_parser("list")
    listing.add_argument("--workload", action="append", default=[])
    for name in ("prepare", "check", "run"):
        command = subcommands.add_parser(name)
        command.add_argument("--cuda-root", type=Path)
        command.add_argument("--cuda-version")
        command.add_argument("--workload", action="append", default=[])
        if name == "run":
            command.add_argument("--build-dir", type=Path, required=True)
            command.add_argument("--output", type=Path, required=True)
    return result


def main(argv):
    repo_root = Path(__file__).resolve().parent.parent
    arguments = parser(repo_root / "config" / "inference_workloads.json").parse_args(argv[1:])
    try:
        manifest = load_manifest(arguments.manifest)
        selected_lane_path = arguments.lane.resolve() if arguments.lane else None
        lane = (load_lane(selected_lane_path) if selected_lane_path
                else legacy_lane(manifest))
        workloads = select_workloads(manifest, arguments.workload)
        if arguments.action == "list":
            for workload in workloads:
                print("%s\t%s\t%s\t%s" %
                      (workload["id"], workload["scenario"], workload["phase"],
                       " ".join(workload["command"])))
            return 0
        cuda_version = select_cuda_version(lane, arguments.cuda_version)
        lane["toolchain"] = dict(lane["toolchain"])
        lane["toolchain"]["cuda_version"] = cuda_version
        cuda_root = (arguments.cuda_root or
                     Path("/usr/local/cuda-%s" % cuda_version)).resolve()
        validate_lane_files(repo_root, lane)
        hardware = validate_target(lane, cuda_root)
        environment = campaign_environment(repo_root, lane, cuda_root)
        if arguments.action == "prepare":
            prepare_workloads(workloads, environment)
            validate_binary_targets(workloads, cuda_root,
                                    lane["target"]["compute_capability"], environment)
            print("%d inference workloads prepared" % len(workloads))
            return 0
        for workload in workloads:
            validate_assets(workload, environment)
        validate_binary_targets(workloads, cuda_root,
                                lane["target"]["compute_capability"], environment)
        if arguments.action == "check":
            print("%d inference workloads ready" % len(workloads))
            return 0
        return run_campaign(manifest, arguments.manifest.resolve(), lane,
                            selected_lane_path, cuda_version, cuda_root, hardware,
                            arguments.build_dir.resolve(), arguments.output.resolve(), workloads)
    except CampaignError as problem:
        sys.stderr.write("inference-campaign: %s\n" % problem)
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
