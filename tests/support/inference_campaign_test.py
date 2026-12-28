#!/usr/bin/env python3

import argparse
import importlib.util
import os
from pathlib import Path
import shutil
import sys
from unittest.mock import patch


def load_module(path):
    specification = importlib.util.spec_from_file_location("inference_campaign", path)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--script", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    arguments = parser.parse_args()
    if arguments.scratch.exists():
        shutil.rmtree(arguments.scratch)
    arguments.scratch.mkdir(parents=True)

    module = load_module(arguments.script)
    manifest = module.load_manifest(arguments.manifest)
    repo_root = arguments.script.resolve().parent.parent
    sm80_lane = module.load_lane(repo_root / "config" / "lanes" /
                                 "a800-sm80-inference.json")
    assert module.select_cuda_version(sm80_lane, "13.3") == "13.3"
    module.validate_lane_files(repo_root, sm80_lane)
    legacy_lane = module.legacy_lane(manifest)
    assert legacy_lane["toolchain"]["default_cuda_version"] == "12.6"
    scenarios = {workload["scenario"] for workload in manifest["workloads"]}
    assert scenarios == {
        "decoder-only-inference", "encoder-inference", "vision-inference",
        "mixture-of-experts-inference", "attention-inference"}
    assert manifest["accuracy_policy"]["primary_metric"].startswith("scenario macro")
    fixtures = [workload for workload in manifest["workloads"]
                if not workload.get("primary_aggregate", True)]
    assert {workload["id"] for workload in fixtures} == {
        "dynamic-moe-fp32-decode", "paged-attention-fp32-decode"}
    selected = module.select_workloads(manifest, ["bert-base-fp32-encoder"])
    assert [workload["id"] for workload in selected] == ["bert-base-fp32-encoder"]
    with patch.dict(os.environ, {}, clear=True):
        environment = module.campaign_environment(repo_root, sm80_lane, Path("/opt/cuda"))
        assert module.workload_command(selected[0], environment) == [
            sys.executable, "workloads/bert_base_forward.py"]
        os.environ.update(NVARCHSIM_PYTHON="/venv/bin/python", NVARCHSIM_LLMC_ROOT="/opt/llm.c")
        environment = module.campaign_environment(repo_root, sm80_lane, Path("/opt/cuda"))
        assert module.workload_command(selected[0], environment)[0] == "/venv/bin/python"
        gpt = module.select_workloads(manifest, ["gpt2-124m-bf16-prefill"])[0]
        assert module.working_directory(gpt, environment) == Path("/opt/llm.c").resolve()
        assert module.expand_text(gpt["source"]["checkout"], gpt["id"], environment) == "/opt/llm.c"
    resnet = module.select_workloads(
        manifest, ["resnet20-cifar10-fp32-forward"])[0]
    expansion_environment = {
        "NVARCHSIM_SOURCE_ROOT": str(repo_root),
        "NVARCHSIM_CUDA_ROOT": "/usr/local/cuda-13.3",
        "NVARCHSIM_CUDA_ARCH_FLAG": "-arch=sm_80",
        "NVARCHSIM_CUDA_ARCH_SUFFIX": "sm80",
    }
    assert module.workload_command(resnet, expansion_environment) == [
        "./build-inference/resnet20-sm80"]
    assert module.expand_text("${NVARCHSIM_CUDA_ROOT}/bin/nvcc", "fixture",
                              expansion_environment) == "/usr/local/cuda-13.3/bin/nvcc"

    root = arguments.scratch / "workload"
    root.mkdir()
    executable = root / "run"
    executable.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    executable.chmod(0o755)
    source = root / "source.cu"
    source.write_text("int main() { return 0; }\n", encoding="utf-8")
    weights = root / "weights.bin"
    weights.write_bytes(b"weights")
    input_path = root / "input.bin"
    input_path.write_bytes(b"input")
    os.environ["NVARCHSIM_TEST_INFERENCE_ROOT"] = str(root)
    workload = {
        "id": "fixture",
        "scenario": "decoder-only-inference",
        "phase": "decode",
        "working_directory": "${NVARCHSIM_TEST_INFERENCE_ROOT}",
        "command": ["./run"],
        "runtime": {"binary": "run", "binary_size_bytes": executable.stat().st_size},
        "weights": {"file": "weights.bin", "size_bytes": 7},
        "inputs": [{"file": "input.bin", "size_bytes": 5}],
        "source": {"file": "source.cu"},
        "forward": {"expected_launches": 1},
        "environment": {"LD_LIBRARY_PATH_PREFIX": "/fixture/lib"},
    }
    resolved = module.validate_assets(workload, {"PATH": "/usr/bin",
                                                  "LD_LIBRARY_PATH": "/base/lib"})
    assert resolved["working_directory"] == str(root.resolve())
    assert resolved["command"] == ["./run"]
    environment = module.workload_environment(
        {"PATH": "/usr/bin", "LD_LIBRARY_PATH": "/base/lib"}, workload)
    assert environment["LD_LIBRARY_PATH"] == "/fixture/lib" + os.pathsep + "/base/lib"

    empty_report = arguments.scratch / "empty-simulation.txt"
    empty_report.write_text("", encoding="utf-8")
    assert not module.simulation_report_has_identity(empty_report)
    complete_report = arguments.scratch / "complete-simulation.txt"
    complete_report.write_text(
        "sim.target.sku = rtx4090\n"
        "sim.target.compute_capability = 89\n"
        "sim.target.sm_count = 128\n", encoding="utf-8")
    assert module.simulation_report_has_identity(complete_report)

    input_path.write_bytes(b"wrong-size")
    try:
        module.validate_assets(workload, {"PATH": "/usr/bin"})
        raise AssertionError("an input size mismatch was accepted")
    except module.CampaignError as problem:
        assert "expected 5" in str(problem)
    try:
        module.expand_text("${NVARCHSIM_VARIABLE_THAT_IS_NOT_SET}", "fixture")
        raise AssertionError("an unresolved environment variable was accepted")
    except module.CampaignError:
        pass
    os.environ["NVARCHSIM_SOURCE_COMMIT"] = "fixture-commit"
    os.environ["NVARCHSIM_SOURCE_DIRTY"] = "dirty-test-tree"
    def unavailable_git(*unused):
        raise module.CampaignError("no Git metadata")
    module.git_output = unavailable_git
    assert module.source_identity(arguments.scratch) == (
        "fixture-commit", "dirty-test-tree")
    return 0


if __name__ == "__main__":
    main()
