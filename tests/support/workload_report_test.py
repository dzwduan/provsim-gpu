#!/usr/bin/env python3

import argparse
import csv
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys


def write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def comparison(identifier, hardware, simulated, seconds):
    launches = []
    for index, (hw_cycles, sim_cycles) in enumerate(zip(hardware, simulated)):
        error = 100.0 * (sim_cycles - hw_cycles) / hw_cycles
        launches.append({"index": index, "hardware_cycles_ncu": hw_cycles,
                         "simulated_cycles": sim_cycles,
                         "absolute_error_percent": abs(error)})
    return {"eligible": True, "blockers": [], "launches": launches,
            "mape_percent": sum(row["absolute_error_percent"] for row in launches) / len(launches),
            "simulator_run_seconds": seconds, "hardware_kernel_time_ns": 1000,
            "rows_loaded": 10}


def write_simulation(path, cycles, modeled_sms=128):
    path.write_text(
        "sim.target.sku = rtx4090\n"
        "sim.target.compute_capability = 89\n"
        "sim.target.sm_count = 128\n"
        "sim.modeled_sm_count = %d\n" % modeled_sms +
        "sim.fault.identifier = none\n"
        "sim.cycles = %d\n" % cycles +
        "sim.elapsed.run_seconds = 1.0\n"
        "gpu.rows_loaded = 10\n"
        "gpu.sm.tensor_rows_unsupported = 0\n"
        "gpu.launches = 1\n"
        "gpu.launch_0.ctas = 1\n"
        "gpu.launch_0.ctas_completed = 1\n"
        "gpu.launch_0.cycles = %d\n" % cycles,
        encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--campaign-script", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    arguments = parser.parse_args()
    if arguments.scratch.exists():
        shutil.rmtree(arguments.scratch)
    arguments.scratch.mkdir(parents=True)

    manifest = {"model_target": {"sku": "rtx4090",
                                  "compute_capability": 89,
                                  "sm_count": 128},
                "workloads": [{"id": "one", "scenario": "encoder-inference"},
                              {"id": "two", "scenario": "decoder-inference"}]}
    campaign = {"target": {"hostname": "test-gpu.example", "device": 0,
                            "gpu": "NVIDIA GeForce RTX 4090",
                            "compute_capability": "8.9", "sm_count": 128,
                            "driver": "610.57.04"},
                "nvarchsim": {"tracer": {"name": "nvarchsim",
                                            "path": "/tools/nvtrc_trace.so",
                                            "format": "nvtrc-v2",
                                            "size_bytes": 200,
                                            "mtime_ns": 300},
                              "commit": "fixture-commit",
                              "configs": ["config/target_rtx4090.txt"],
                              "simulator": {"path": "/tools/nvas-sim",
                                            "size_bytes": 100,
                                            "mtime_ns": 200}}, "workloads": [
        {"id": "one", "status": "ok", "replay": {"elapsed_seconds": 2.0},
         "artifacts": {"trace": "/traces/nvarchsim-one.nvtrc"},
         "comparison": comparison("one", [100], [120], 2.0)},
        {"id": "two", "status": "ok", "replay": {"elapsed_seconds": 6.0},
         "artifacts": {"trace": "/traces/nvarchsim-two.nvtrc"},
         "comparison": comparison("two", [100, 200, 400], [90, 240, 400], 6.0)},
    ]}
    baseline = {"schema_version": 1,
                "tracer": {"name": "accel-sim",
                           "path": "/accel-sim/tracer_tool.so", "format": "traceg"},
                "workloads": [
        {"id": "one", "simulator_seconds": 20.0,
         "trace_artifact": "/traces/accel-one/kernelslist.g",
         "launches": [{"index": 0, "simulated_cycles": 110}]},
        {"id": "two", "simulator_seconds": 24.0,
         "trace_artifact": "/traces/accel-two/kernelslist.g",
         "launches": [{"index": 0, "simulated_cycles": 130},
                      {"index": 1, "simulated_cycles": 160},
                      {"index": 2, "simulated_cycles": 440}]},
    ]}
    manifest_path = arguments.scratch / "manifest.json"
    campaign_path = arguments.scratch / "campaign.json"
    baseline_path = arguments.scratch / "baseline.json"
    summary_path = arguments.scratch / "summary.csv"
    markdown_path = arguments.scratch / "summary.md"
    comparison_path = arguments.scratch / "comparison.csv"
    scenario_path = arguments.scratch / "scenario.csv"
    nsys_path = arguments.scratch / "one-nsys.json"
    ncu_path = arguments.scratch / "one-ncu.json"
    modeled_report_path = arguments.scratch / "one-modeled-sm.txt"
    one_report_path = arguments.scratch / "one-simulation.txt"
    two_report_path = arguments.scratch / "two-simulation.txt"
    modeled_summary_path = arguments.scratch / "modeled-summary.csv"
    modeled_markdown_path = arguments.scratch / "modeled-summary.md"
    campaign["workloads"][0]["artifacts"].update({
        "nsys_kernels": str(nsys_path), "ncu_kernels": str(ncu_path),
        "simulation": str(one_report_path)})
    campaign["workloads"][1]["artifacts"]["simulation"] = str(two_report_path)
    write_simulation(one_report_path, 120)
    write_simulation(two_report_path, 730)
    write_json(manifest_path, manifest)
    write_json(campaign_path, campaign)
    write_json(baseline_path, baseline)
    write_json(nsys_path, [{"name": "kernel", "duration_ns": 1000}])
    write_json(ncu_path, [{"metrics": {"sm__cycles_elapsed.max": 100}}])
    write_simulation(modeled_report_path, 120, 1)

    command = [sys.executable, str(arguments.report), "--manifest", str(manifest_path),
               "--campaign", str(campaign_path), "--csv", str(summary_path),
               "--scenario-csv", str(scenario_path),
               "--markdown", str(markdown_path), "--accel-sim-baseline",
               str(baseline_path), "--comparison-csv", str(comparison_path)]
    completed = subprocess.run(command, text=True, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT)
    if completed.returncode:
        raise RuntimeError(completed.stdout)
    with comparison_path.open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    total = rows[-1]
    assert total["workload"] == "Total"
    assert total["launches"] == "4"
    assert abs(float(total["speedup"]) - (40.0 ** 0.5)) < 1.0e-9
    assert abs(float(total["accel_sim_mape_percent"]) - 17.5) < 1.0e-9
    assert abs(float(total["nvarchsim_mape_percent"]) - 12.5) < 1.0e-9
    assert abs(float(total["difference_pp"]) + 5.0) < 1.0e-9
    with scenario_path.open(encoding="utf-8", newline="") as source:
        scenario_rows = {row["scenario"]: row for row in csv.DictReader(source)}
    assert scenario_rows["encoder-inference"]["cases"] == "1"
    assert scenario_rows["decoder-inference"]["launches"] == "3"
    assert abs(float(scenario_rows["All scenarios"]["macro_mape_percent"]) - 15.0) < 1.0e-9
    assert abs(float(scenario_rows["All scenarios"]["launch_weighted_mape_percent"]) -
               12.5) < 1.0e-9
    markdown = markdown_path.read_text(encoding="utf-8")
    assert markdown.startswith("# NVIDIA GeForce RTX 4090 workload comparison\n")
    assert "Hardware: test-gpu.example, device 0, NVIDIA GeForce RTX 4090" in markdown
    assert "Configured simulator target: rtx4090, compute capability 89, 128 SMs." in markdown
    assert "| Total | 4 | 6.32x | 17.5% | 12.5% | -5.0 pp |" in markdown
    assert "Kernel and launch counts never weight this primary metric" in markdown
    assert "| All scenarios | yes | 2 | 2 | 4 | 15.00 | 12.50 |" in markdown

    report_specification = importlib.util.spec_from_file_location(
        "workload_report", arguments.report)
    report_module = importlib.util.module_from_spec(report_specification)
    report_specification.loader.exec_module(report_module)
    assert report_module.lane_model_target(
        {"model_target": {"sku": "a800", "compute_capability": "8.0",
                           "sm_count": 108}}, "lane") == ("a800", 80, 108)
    diagnostic_rows = report_module.scenario_summary(
        [{"id": "application", "scenario": "application"},
         {"id": "fixture", "scenario": "fixture", "primary_aggregate": False}],
        [{"workload": "application", "status": "ok", "mape_percent": 10.0,
          "total_error_percent": 5.0, "simulator_seconds": 1.0},
         {"workload": "fixture", "status": "ok", "mape_percent": 90.0,
          "total_error_percent": 80.0, "simulator_seconds": 2.0}],
        {"application": {"comparison": {"launches": [
            {"absolute_error_percent": 10.0}]}},
         "fixture": {"comparison": {"launches": [
             {"absolute_error_percent": 90.0}]}}})
    assert diagnostic_rows[1]["macro_mape_percent"] == 90.0
    assert not diagnostic_rows[1]["primary_aggregate"]
    assert diagnostic_rows[-1]["cases"] == 1
    assert diagnostic_rows[-1]["launches"] == 1
    assert diagnostic_rows[-1]["macro_mape_percent"] == 10.0

    modeled_command = [
        sys.executable, str(arguments.report), "--manifest", str(manifest_path),
        "--campaign", str(campaign_path), "--simulation",
        "one=" + str(modeled_report_path), "--csv", str(modeled_summary_path),
        "--markdown", str(modeled_markdown_path)]
    modeled = subprocess.run(modeled_command, text=True, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT)
    if modeled.returncode:
        raise RuntimeError(modeled.stdout)
    with modeled_summary_path.open(encoding="utf-8", newline="") as source:
        modeled_rows = {row["workload"]: row for row in csv.DictReader(source)}
    assert modeled_rows["one"]["status"] == "blocked"
    assert modeled_rows["one"]["simulated_cycles"] == ""
    assert modeled_rows["one"]["mape_percent"] == ""
    assert "report is throughput-only" in modeled_rows["one"]["notes"]

    for modeled_line in ("sim.modeled_sm_count = 128\n", ""):
        modeled_report_path.write_text(
            "sim.target.sku = rtx4090\n"
            "sim.target.compute_capability = 89\n"
            "sim.target.sm_count = 128\n" + modeled_line +
            "sim.fault.identifier = none\n"
            "sim.cycles = 120\n"
            "sim.elapsed.run_seconds = 1.0\n"
            "gpu.rows_loaded = 10\n"
            "gpu.sm.tensor_rows_unsupported = 0\n"
            "gpu.launches = 1\n"
            "gpu.launch_0.ctas = 1\n"
            "gpu.launch_0.ctas_completed = 1\n"
            "gpu.launch_0.cycles = 120\n", encoding="utf-8")
        accepted = subprocess.run(modeled_command, text=True,
                                  stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT)
        if accepted.returncode:
            raise RuntimeError(accepted.stdout)
        with modeled_summary_path.open(encoding="utf-8", newline="") as source:
            accepted_rows = {row["workload"]: row for row in csv.DictReader(source)}
        assert accepted_rows["one"]["status"] == "ok"
        assert accepted_rows["one"]["simulated_cycles"] == "120"
        assert abs(float(accepted_rows["one"]["mape_percent"]) - 20.0) < 1.0e-9

    other_campaign_path = arguments.scratch / "other-campaign.json"
    other_campaign = dict(campaign)
    other_campaign["target"] = dict(campaign["target"])
    other_campaign["target"]["hostname"] = "another-host"
    write_json(other_campaign_path, other_campaign)
    mixed = subprocess.run(command + ["--campaign", str(other_campaign_path)],
                           text=True, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT)
    assert mixed.returncode != 0
    assert "campaigns name different hardware targets" in mixed.stdout

    other_simulator_path = arguments.scratch / "other-simulator-campaign.json"
    other_simulator = dict(campaign)
    other_simulator["nvarchsim"] = dict(campaign["nvarchsim"])
    other_simulator["nvarchsim"]["simulator"] = dict(
        campaign["nvarchsim"]["simulator"])
    other_simulator["nvarchsim"]["simulator"]["mtime_ns"] = 201
    write_json(other_simulator_path, other_simulator)
    mixed_simulator = subprocess.run(
        command + ["--campaign", str(other_simulator_path)], text=True,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    assert mixed_simulator.returncode != 0
    assert "campaigns name different simulator identities" in mixed_simulator.stdout

    missing_sm_campaign_path = arguments.scratch / "missing-sm-campaign.json"
    missing_sm_campaign = dict(campaign)
    missing_sm_campaign["target"] = dict(campaign["target"])
    del missing_sm_campaign["target"]["sm_count"]
    write_json(missing_sm_campaign_path, missing_sm_campaign)
    missing_sm_command = list(command)
    missing_sm_command[missing_sm_command.index("--campaign") + 1] = str(
        missing_sm_campaign_path)
    missing_sm = subprocess.run(missing_sm_command, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    assert missing_sm.returncode != 0
    assert "target omits sm_count" in missing_sm.stdout

    incomplete_campaign_path = arguments.scratch / "incomplete-campaign.json"
    incomplete_campaign = dict(campaign)
    incomplete_campaign["workloads"] = [campaign["workloads"][0]]
    write_json(incomplete_campaign_path, incomplete_campaign)
    incomplete_summary = arguments.scratch / "incomplete-summary.csv"
    incomplete_markdown = arguments.scratch / "incomplete-summary.md"
    incomplete_command = [
        sys.executable, str(arguments.report), "--manifest", str(manifest_path),
        "--campaign", str(incomplete_campaign_path), "--csv",
        str(incomplete_summary), "--markdown", str(incomplete_markdown)]
    incomplete = subprocess.run(incomplete_command, text=True,
                                stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT)
    if incomplete.returncode:
        raise RuntimeError(incomplete.stdout)
    with incomplete_summary.open(encoding="utf-8", newline="") as source:
        incomplete_rows = {row["workload"]: row for row in csv.DictReader(source)}
    assert incomplete_rows["two"]["status"] == "not-run"
    assert incomplete_rows["two"]["simulated_cycles"] == ""

    two_report_path.write_text(
        two_report_path.read_text(encoding="utf-8").replace(
            "sim.target.compute_capability = 89",
            "sim.target.compute_capability = 120"), encoding="utf-8")
    mismatched_model = subprocess.run(command, text=True,
                                      stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT)
    assert mismatched_model.returncode != 0
    assert "simulation reports name different configured targets" in mismatched_model.stdout
    write_simulation(two_report_path, 730)

    specification = importlib.util.spec_from_file_location(
        "workload_campaign", arguments.campaign_script)
    campaign_module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(campaign_module)
    assert campaign_module.device_query_sm_count(
        "  (128) Multiprocessors, (128) CUDA Cores/MP") == 128
    assert campaign_module.device_query_sm_count(
        "device.name = NVIDIA GeForce RTX 4090\ndevice.sm_count = 128\n") == 128
    try:
        campaign_module.device_query_sm_count("no device count")
        raise AssertionError("missing device count was accepted")
    except campaign_module.CampaignError:
        pass
    nsys = [{"name": "kernel", "duration_ns": 1000}]
    ncu = [{"metrics": {"sm__cycles_elapsed.max": 100}}]
    sim = {"sim.target.sm_count": "128", "sim.modeled_sm_count": "1",
           "sim.fault.identifier": "none", "gpu.launches": "1",
           "gpu.launch_0.ctas": "1", "gpu.launch_0.ctas_completed": "1",
           "gpu.launch_0.cycles": "120"}
    assert not campaign_module.compare_launches(nsys, ncu, sim)["eligible"]
    sim["sim.modeled_sm_count"] = "128"
    assert campaign_module.compare_launches(nsys, ncu, sim)["eligible"]
    del sim["sim.modeled_sm_count"]
    assert campaign_module.compare_launches(nsys, ncu, sim)["eligible"]

    baseline["tracer"] = campaign["nvarchsim"]["tracer"]
    write_json(baseline_path, baseline)
    rejected = subprocess.run(command, text=True, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT)
    assert rejected.returncode != 0
    assert "baseline must come from the Accel-Sim traceg tracer" in rejected.stdout

    baseline["tracer"] = {"name": "accel-sim",
                          "path": "/accel-sim/tracer_tool.so", "format": "traceg"}
    baseline["workloads"][0]["trace_artifact"] = "/traces/nvarchsim-one.nvtrc"
    write_json(baseline_path, baseline)
    rejected = subprocess.run(command, text=True, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT)
    assert rejected.returncode != 0
    assert "shares one trace artifact" in rejected.stdout
    return 0


if __name__ == "__main__":
    sys.exit(main())
