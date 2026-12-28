#!/usr/bin/env python3
"""Host-only contract checks for the RTX 4090 PMU comparison lane."""

import importlib.util
import json
from pathlib import Path
import sys
import tempfile


def load_subject(path):
    specification = importlib.util.spec_from_file_location("pmu_compare", path)
    module = importlib.util.module_from_spec(specification)
    sys.modules[specification.name] = module
    specification.loader.exec_module(module)
    return module


def expect(condition, detail):
    if not condition:
        raise AssertionError(detail)


def main(subject_path):
    subject = load_subject(subject_path)
    target = {
        "hostname": "test-gpu.example",
        "gpu": "NVIDIA GeForce RTX 4090",
        "compute_capability": "8.9",
        "sm_count": 128,
    }
    simulator = {
        "sim.mode": "full_gpu",
        "sim.target.sku": "rtx4090",
        "sim.target.compute_capability": "89",
        "sim.target.sm_count": "128",
        "sim.modeled_sm_count": "128",
        "sim.finished": "1",
        "sim.fault.identifier": "none",
        "gpu.launches": "1",
    }
    hardware = {}
    for spec in subject.COUNTERS:
        for term in spec.hardware_terms:
            hardware[term] = 0
        for expression in spec.simulator_alternatives:
            for key in expression:
                simulator[key] = "0"
    hardware["smsp__inst_executed.sum"] = 10
    simulator["gpu.sm.pmu.warp_instructions"] = "10"
    hardware["smsp__inst_executed_op_global_ld.sum"] = 2
    simulator["gpu.sm.pmu.global_load_instructions"] = "3"
    simulator["gpu.sm.pmu.global_reduction_instructions"] = "1"
    hardware["smsp__inst_executed_pipe_cbu.sum"] = 1
    simulator["gpu.sm.pmu.hw_pipe_cbu_instructions"] = "2"
    hardware["lts__t_sectors_op_read.sum"] = 4
    hardware["lts__t_sectors_op_write.sum"] = 1
    simulator["memory.two_level.l2-sector-hits"] = "3"
    simulator["memory.two_level.l2-sector-misses"] = "0"
    kernels = [{"index": 0, "name": "probe", "metrics": hardware}]

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        simulation_path = root / "simulation.txt"
        ncu_path = root / "kernels.json"
        campaign_path = root / "campaign.json"
        simulation_path.write_text(
            "\n".join("%s = %s" % item for item in simulator.items()) + "\n",
            encoding="utf-8")
        ncu_path.write_text(json.dumps(kernels), encoding="utf-8")
        campaign_path.write_text(json.dumps({"target": target}), encoding="utf-8")
        report = subject.compare(simulation_path, ncu_path, campaign_path)

        expect(not report["blockers"], "valid RTX 4090 PMU inputs were blocked")
        expect(report["priority_order"] == ["global_reduction_instructions",
                                              "global_load_instructions"],
               "same-scope error was not ranked first")
        expect(report["nonzero_order"] == ["global_reduction_instructions"],
               "zero-hardware nonzero-simulator row was not retained")
        expect(report["attribution_gap_order"] == ["hw_pipe_cbu_instructions"],
               "CBU attribution gap was not separated")
        expect(report["scope_gap_order"] == ["l2_total_sectors", "dram_bytes"],
               "L2/DRAM scope gaps were not separated")
        expect(report["parameter_transfer"] is False,
               "comparison enabled parameter transfer")

        for field, value in [("hostname", ""), ("gpu", "NVIDIA GeForce RTX 4090 D"),
                             ("sm_count", 114), ("compute_capability", "8.0")]:
            invalid = dict(target, **{field: value})
            campaign_path.write_text(json.dumps({"target": invalid}), encoding="utf-8")
            try:
                subject.compare(simulation_path, ncu_path, campaign_path)
            except subject.PmuError:
                pass
            else:
                raise AssertionError("invalid campaign %s accepted" % field)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--subject", type=Path, required=True)
    arguments = parser.parse_args()
    main(arguments.subject)
