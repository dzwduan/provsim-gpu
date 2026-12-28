#!/usr/bin/env python3
"""Run pinned workloads on a selected hardware lane and nvarchsim."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

SCRIPT_DIRECTORY = str(Path(__file__).resolve().parent)
if SCRIPT_DIRECTORY not in sys.path:
    sys.path.insert(0, SCRIPT_DIRECTORY)

from workload_common import CampaignError, NCU_METRICS, clean_environment
from workload_common import command_output, compare_launches, device_query_sm_count
from workload_common import parse_ncu_csv, parse_nsys_database, read_sim_report
from workload_common import read_time_report, run_logged, simulation_report_has_identity
from workload_common import validate_target, write_json
from workload_lane import (config_paths, lane_path, legacy_lane, load_lane,
                           recorded_config_paths, resolved_target, select_cuda_version,
                           sm_version, validate_lane, validate_lane_files)


def load_manifest(path):
    try:
        with path.open("r", encoding="utf-8") as handle:
            manifest = json.load(handle)
    except (OSError, json.JSONDecodeError) as problem:
        raise CampaignError("cannot load %s: %s" % (path, problem))
    if manifest.get("schema_version") != 1:
        raise CampaignError("%s: schema_version must be 1" % path)
    for section in ("source", "definitions"):
        if not isinstance(manifest.get(section), dict):
            raise CampaignError("%s: %s must be an object" % (path, section))
    if not manifest["source"].get("commit"):
        raise CampaignError("%s: source.commit must be non-empty" % path)
    workloads = manifest.get("workloads")
    if not isinstance(workloads, list) or not workloads:
        raise CampaignError("%s: workloads must be a non-empty array" % path)
    identifiers = [workload.get("id") for workload in workloads]
    if any(not identifier for identifier in identifiers) or len(set(identifiers)) != len(identifiers):
        raise CampaignError("%s: workload ids must be non-empty and unique" % path)
    return manifest


def select_workloads(manifest, names):
    by_name = {workload["id"]: workload for workload in manifest["workloads"]}
    if not names:
        return manifest["workloads"]
    unknown = [name for name in names if name not in by_name]
    if unknown:
        raise CampaignError("unknown workload(s): %s" % ", ".join(unknown))
    return [by_name[name] for name in names]


def git_revision(checkout):
    return command_output(["git", "-C", str(checkout), "rev-parse", "HEAD"])


def binary_path(checkout, cuda_version, workload, lane):
    binary = lane.get("binary", {})
    subdirectory = binary.get("subdirectory", "bin/{cuda_version}/release")
    try:
        subdirectory = subdirectory.format(cuda_version=cuda_version,
                                           executable=workload["executable"])
    except (KeyError, ValueError) as problem:
        raise CampaignError("lane binary.subdirectory is invalid: %s" % problem)
    return checkout / subdirectory / workload["executable"]


def data_path(data_root, workload, relative=""):
    return data_root / workload["data_subdir"] / relative


def validate_inputs(manifest, lane, checkout, data_root, cuda_version, workloads, cuobjdump):
    expected = manifest["source"]["commit"]
    revision = git_revision(checkout)
    if revision != expected:
        raise CampaignError("gpu-app-collection is at %s, expected %s" % (revision, expected))
    if command_output(["git", "-C", str(checkout), "status", "--porcelain"]):
        raise CampaignError("gpu-app-collection source checkout has tracked or untracked changes")
    failures = []
    for workload in workloads:
        executable = binary_path(checkout, cuda_version, workload, lane)
        if not executable.is_file() or not os.access(executable, os.X_OK):
            failures.append("%s: executable absent: %s" % (workload["id"], executable))
        else:
            images = command_output([str(cuobjdump), "-lelf", str(executable)])
            expected_image = "sm_%d.cubin" % sm_version(
                lane["target"]["compute_capability"])
            if expected_image not in images:
                failures.append("%s: executable has no %s" %
                                (workload["id"], expected_image))
        for relative in workload["inputs"]:
            source = data_path(data_root, workload, relative)
            if not source.is_file():
                failures.append("%s: input absent: %s" % (workload["id"], source))
    if failures:
        raise CampaignError("\n".join(failures))
    return revision


def prepare_lane(path, data_root, workload):
    path.mkdir(parents=True, exist_ok=False)
    for relative in workload["inputs"]:
        source = data_path(data_root, workload, relative).resolve()
        destination = path / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.symlink_to(source)


def workload_command(checkout, cuda_version, workload, lane):
    return [str(binary_path(checkout, cuda_version, workload, lane))] + workload["args"]


def run_campaign(manifest, manifest_path, lane, lane_manifest_path, checkout,
                 data_root, cuda_version, cuda_root, hardware, build_dir,
                 output, workloads):
    repo_root = Path(__file__).resolve().parent.parent
    cuobjdump = cuda_root / "bin" / "cuobjdump"
    ncu = cuda_root / "bin" / "ncu"
    nsys_path = shutil.which("nsys")
    if not nsys_path:
        raise CampaignError("nsys is not on PATH")
    nsys = Path(nsys_path)
    time_tool = Path("/usr/bin/time")
    revision = validate_inputs(manifest, lane, checkout, data_root, cuda_version,
                               workloads, cuobjdump)

    tracer = build_dir / lane.get("tracer", {}).get("path", "nvtrc_trace.so")
    simulator = build_dir / "tools" / "nvas-sim" / "nvas-sim"
    writer_config = lane_path(repo_root, lane, "trace_writer_config")
    configs = config_paths(repo_root, lane)
    required = [tracer, simulator, writer_config, ncu, nsys, time_tool] + configs
    absent = [str(path) for path in required if not path.exists()]
    if absent:
        raise CampaignError("required campaign input is absent:\n" + "\n".join(absent))
    if output.exists():
        raise CampaignError("output directory already exists: %s" % output)
    output.mkdir(parents=True)

    campaign = {"schema_version": 1, "manifest": str(manifest_path),
                "lane": str(lane_manifest_path) if lane_manifest_path else None,
                "lane_id": lane["id"],
                "gpu_app_collection": {"commit": revision, "checkout": str(checkout)},
                "nvarchsim": {"commit": git_revision(repo_root),
                              "configs": recorded_config_paths(repo_root, configs),
                              "reader": lane["simulation"]["reader"],
                              "full_gpu": bool(lane["simulation"].get("full_gpu", True)),
                              "tracer": {"name": "nvarchsim",
                                         "path": str(tracer.resolve()),
                                         "format": "nvtrc-v2"}},
                "definitions": manifest["definitions"], "data_root": str(data_root),
                "cuda_version": cuda_version, "target": hardware,
                "model_target": lane["model_target"], "workloads": []}
    resolved_toolchain = dict(lane["toolchain"])
    resolved_toolchain["cuda_version"] = cuda_version
    resolved_toolchain["cuda_root"] = str(cuda_root)
    resolved_manifest = dict(manifest)
    resolved_manifest.update({"target": resolved_target(lane, hardware),
                              "model_target": lane["model_target"],
                              "toolchain": resolved_toolchain,
                              "simulation": lane["simulation"],
                              "lane_id": lane["id"]})
    write_json(output / "manifest.json", resolved_manifest)
    campaign["resolved_manifest"] = str(output / "manifest.json")
    environment = clean_environment(lane["target"]["device"], cuda_root)
    failed = False
    for workload in workloads:
        root = output / workload["id"]
        root.mkdir()
        entry = {"id": workload["id"],
                 "scenario": workload.get("scenario", workload["suite"]),
                 "suite": workload["suite"],
                 "variant": workload["variant"], "executable": workload["executable"],
                 "args": workload["args"]}
        command = workload_command(checkout, cuda_version, workload, lane)

        nsys_dir = root / "nsys"
        prepare_lane(nsys_dir, data_root, workload)
        report_base = nsys_dir / "hardware"
        nsys_command = [str(nsys), "profile", "--trace=cuda", "--sample=none",
                        "--cpuctxsw=none", "--force-overwrite=true",
                        "--output=" + str(report_base)] + command
        entry["nsys"] = run_logged(nsys_command, nsys_dir, environment,
                                    nsys_dir / "program.log")
        if entry["nsys"]["exit_code"] != 0:
            entry["status"] = "nsys-failed"
            campaign["workloads"].append(entry)
            write_json(output / "campaign.json", campaign)
            failed = True
            continue
        sqlite_path = nsys_dir / "hardware.sqlite"
        export = subprocess.run([str(nsys), "export", "--type=sqlite",
                                 "--force-overwrite=true", "--output=" + str(sqlite_path),
                                 str(report_base) + ".nsys-rep"], check=False,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if export.returncode != 0:
            raise CampaignError("nsys export failed for %s: %s" %
                                (workload["id"], export.stdout.strip()))
        nsys_kernels = parse_nsys_database(sqlite_path)
        write_json(nsys_dir / "kernels.json", nsys_kernels)

        ncu_dir = root / "ncu"
        prepare_lane(ncu_dir, data_root, workload)
        ncu_csv = ncu_dir / "hardware.csv"
        ncu_command = [str(ncu), "--target-processes", "application-only",
                       "--cache-control", "none",
                       "--clock-control", "none", "--metrics", ",".join(NCU_METRICS),
                       "--csv", "--log-file", str(ncu_csv)] + command
        entry["ncu"] = run_logged(ncu_command, ncu_dir, environment,
                                   ncu_dir / "program.log")
        if entry["ncu"]["exit_code"] != 0:
            entry["status"] = "ncu-failed"
            campaign["workloads"].append(entry)
            write_json(output / "campaign.json", campaign)
            failed = True
            continue
        ncu_kernels = parse_ncu_csv(ncu_csv)
        write_json(ncu_dir / "kernels.json", ncu_kernels)

        trace_dir = root / "trace"
        prepare_lane(trace_dir, data_root, workload)
        trace_path = trace_dir / (workload["id"] + ".nvtrc")
        trace_environment = environment.copy()
        trace_environment.update({"CUDA_INJECTION64_PATH": str(tracer.resolve()),
                                  "NVTRC_OUT": str(trace_path),
                                  "NVTRC_SPOOL": str(trace_dir / (workload["id"] + ".spool")),
                                  "NVTRC_V2_CONFIG": str(writer_config)})
        entry["trace"] = run_logged(command, trace_dir, trace_environment,
                                     trace_dir / "program.log")
        if entry["trace"]["exit_code"] != 0 or not trace_path.is_file():
            entry["status"] = "trace-failed"
            campaign["workloads"].append(entry)
            write_json(output / "campaign.json", campaign)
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
            entry["status"] = "replay-failed"
            campaign["workloads"].append(entry)
            write_json(output / "campaign.json", campaign)
            failed = True
            continue
        sim = read_sim_report(sim_report)
        entry["comparison"] = compare_launches(nsys_kernels, ncu_kernels, sim)
        entry["artifacts"] = {"nsys_kernels": str(nsys_dir / "kernels.json"),
                              "ncu_kernels": str(ncu_dir / "kernels.json"),
                              "trace": str(trace_path), "simulation": str(sim_report)}
        entry["status"] = "ok" if entry["replay"]["exit_code"] == 0 else "replay-failed"
        failed = failed or entry["status"] != "ok"
        campaign["workloads"].append(entry)
        write_json(output / "campaign.json", campaign)
    return 1 if failed else 0


def parser(default_manifest):
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--manifest", type=Path, default=default_manifest)
    result.add_argument("--lane", type=Path,
                        help="target and simulation lane manifest")
    subcommands = result.add_subparsers(dest="action", required=True)
    listing = subcommands.add_parser("list")
    listing.add_argument("--workload", action="append", default=[])
    check = subcommands.add_parser("check")
    run = subcommands.add_parser("run")
    for command in (check, run):
        command.add_argument("--checkout", type=Path, required=True)
        command.add_argument("--data-root", type=Path, required=True)
        command.add_argument("--cuda-version")
        command.add_argument("--cuda-root", type=Path)
        command.add_argument("--workload", action="append", default=[])
    run.add_argument("--build-dir", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    return result


def main(argv):
    repo_root = Path(__file__).resolve().parent.parent
    arguments = parser(repo_root / "config" / "accel_sim_workloads.json").parse_args(argv[1:])
    try:
        manifest = load_manifest(arguments.manifest)
        selected_lane_path = arguments.lane.resolve() if arguments.lane else None
        lane = (load_lane(selected_lane_path) if selected_lane_path
                else legacy_lane(manifest))
        workloads = select_workloads(manifest, arguments.workload)
        if arguments.action == "list":
            for workload in workloads:
                print("%s\t%s\t%s\t%s" % (workload["id"], workload["suite"],
                                            workload["variant"],
                                            " ".join([workload["executable"]] + workload["args"])))
            return 0
        cuda_version = select_cuda_version(lane, arguments.cuda_version)
        lane["toolchain"] = dict(lane["toolchain"])
        lane["toolchain"]["cuda_version"] = cuda_version
        cuda_root = (arguments.cuda_root or
                     Path("/usr/local/cuda-%s" % cuda_version)).resolve()
        validate_lane_files(repo_root, lane)
        hardware = validate_target(lane, cuda_root)
        revision = validate_inputs(manifest, lane, arguments.checkout.resolve(),
                                   arguments.data_root.resolve(), cuda_version,
                                   workloads, cuda_root / "bin" / "cuobjdump")
        if arguments.action == "check":
            print("%d workloads ready at %s" % (len(workloads), revision))
            return 0
        return run_campaign(manifest, arguments.manifest.resolve(), lane,
                            selected_lane_path, arguments.checkout.resolve(),
                            arguments.data_root.resolve(), cuda_version, cuda_root, hardware,
                            arguments.build_dir.resolve(), arguments.output.resolve(), workloads)
    except CampaignError as problem:
        sys.stderr.write("workload-campaign: %s\n" % problem)
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
