#!/usr/bin/env python3

import importlib.util
import json
from pathlib import Path
from unittest.mock import patch
import shutil
import sys


def load_module(path):
    specification = importlib.util.spec_from_file_location("workload_campaign", path)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def main(argv):
    script = Path(argv[1]).resolve()
    lane_dir = Path(argv[2]).resolve()
    scratch = Path(argv[3]).resolve()
    if scratch.exists():
        shutil.rmtree(scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    module = load_module(script)

    sm80 = module.load_lane(lane_dir / "a800-sm80.json")
    assert sm80["id"] == "a800-sm80"
    assert module.sm_version(sm80["target"]["compute_capability"]) == 80
    assert module.sm_version("8.0") == 80
    assert module.select_cuda_version(sm80, "12.6") == "12.6"
    assert module.select_cuda_version(sm80, "13.3") == "13.3"
    assert sm80["simulation"]["config_files"][0] == "config/trace_reader_sm80.txt"
    assert sm80["simulation"]["full_gpu"]
    assert module.recorded_config_paths(Path("/repo"),
                                        [Path("/repo/config/a.txt")]) == [
                                            "config/a.txt"]
    assert module.recorded_config_paths(Path("/repo"),
                                        [Path("/other/config/a.txt")]) == [
                                            "config/a.txt"]

    sm89 = module.load_lane(lane_dir / "rtx4090-sm89.json")
    assert module.sm_version(sm89["target"]["compute_capability"]) == 89
    assert "hostname" not in sm89["target"] and "ssh_alias" not in sm89["target"]
    device_query = scratch / "deviceQuery"
    device_query.touch(mode=0o755)
    observed = ["test-host", "NVIDIA GeForce RTX 4090, 8.9, driver", "(128) Multiprocessors"]
    with patch.dict("os.environ", {"NVARCHSIM_DEVICE_QUERY": str(device_query)}), \
            patch("workload_common.command_output", side_effect=observed):
        hardware = module.validate_target(sm89, scratch)
    assert hardware["hostname"] == "test-host"
    target = module.resolved_target(sm89, hardware)
    assert target["hostname"] == "test-host" and target["sm_count"] == 128
    assert "hostname" not in sm89["target"]
    with patch("workload_common.command_output", return_value="different-host"):
        try:
            module.validate_target({"target": target}, scratch)
        except module.CampaignError as problem:
            assert "test-host" in str(problem)
        else:
            raise AssertionError("explicit hostname restriction was ignored")

    legacy = module.legacy_lane({
        "target": sm89["target"],
        "model_target": sm89["model_target"],
    })
    assert legacy["id"] == "embedded-rtx4090-sm89"
    assert legacy["simulation"]["config_files"] == sm89["simulation"]["config_files"]
    assert legacy["toolchain"]["default_cuda_version"] is None

    resolved_a800 = dict(sm80)
    resolved_a800["target"] = dict(sm80["target"])
    resolved_a800["target"].update({
        "hostname": "dsw-test",
        "gpu_name": "NVIDIA A800-SXM4-80GB",
    })
    resolved_a800["toolchain"] = dict(sm80["toolchain"])
    resolved_a800["toolchain"]["cuda_version"] = "13.3"
    resolved_a800["lane_id"] = "a800-sm80"
    resolved = module.legacy_lane(resolved_a800)
    assert resolved["id"] == "a800-sm80"
    assert resolved["simulation"]["config_files"][0] == "config/trace_reader_sm80.txt"
    assert resolved["toolchain"]["default_cuda_version"] == "13.3"

    module.validate_lane_files(script.parent.parent, sm80)
    missing_file_lane = dict(sm80)
    missing_file_lane["simulation"] = dict(sm80["simulation"])
    missing_file_lane["simulation"]["config_files"] = ["config/missing.txt"]
    try:
        module.validate_lane_files(script.parent.parent, missing_file_lane)
        raise AssertionError("missing lane file was accepted")
    except module.CampaignError as problem:
        assert "lane references absent file" in str(problem)

    mismatched_sm_count = dict(sm80)
    mismatched_sm_count["target"] = dict(sm80["target"])
    mismatched_sm_count["model_target"] = dict(sm80["model_target"])
    mismatched_sm_count["model_target"]["sm_count"] = 128
    mismatched_sm_count_path = scratch / "mismatched-sm-count.json"
    mismatched_sm_count_path.write_text(json.dumps(mismatched_sm_count),
                                        encoding="utf-8")
    try:
        module.load_lane(mismatched_sm_count_path)
        raise AssertionError("mismatched lane SM count was accepted")
    except module.CampaignError as problem:
        assert "SM counts disagree" in str(problem)

    string_model_capability = dict(sm80)
    string_model_capability["model_target"] = dict(sm80["model_target"])
    string_model_capability["model_target"]["compute_capability"] = "8.0"
    string_model_path = scratch / "string-model-capability.json"
    string_model_path.write_text(json.dumps(string_model_capability),
                                 encoding="utf-8")
    assert module.load_lane(string_model_path)["id"] == "a800-sm80"

    checkout = scratch / "checkout"
    checkout.mkdir()
    workload = {"executable": "probe"}
    assert module.binary_path(checkout, "12.8", workload, sm80) == (
        checkout / "bin" / "12.8" / "release" / "probe")

    manifest = {"source": {"commit": "fixture"}, "workloads": [{
        "id": "probe", "inputs": ["input.bin"], "executable": "probe",
        "args": [], "data_subdir": "."
    }]}
    (checkout / "bin" / "12.8" / "release").mkdir(parents=True)
    executable = checkout / "bin" / "12.8" / "release" / "probe"
    executable.write_text("fixture", encoding="utf-8")
    executable.chmod(0o755)
    (checkout / "input.bin").write_text("input", encoding="utf-8")

    module.git_revision = lambda unused: "fixture"

    def clean_or_image(command):
        return "" if "status" in command else "sm_80.cubin"

    module.command_output = clean_or_image
    assert module.validate_inputs(
        manifest, sm80, checkout, checkout, "12.8", manifest["workloads"],
        executable) == "fixture"

    module.command_output = lambda command: ("" if "status" in command
                                             else "sm_89.cubin")
    try:
        module.validate_inputs(
            manifest, sm80, checkout, checkout, "12.8", manifest["workloads"],
            executable)
        raise AssertionError("SM89 image was accepted for the SM80 lane")
    except module.CampaignError as problem:
        assert "sm_80.cubin" in str(problem)

    cli_manifest = scratch / "cli-manifest.json"
    cli_manifest.write_text(json.dumps({
        "schema_version": 1,
        "source": {"commit": "fixture"},
        "definitions": {"repository": "fixture"},
        "workloads": [{"id": "probe", "suite": "fixture",
                        "variant": "cuda", "inputs": [],
                        "executable": "probe", "args": []}]
    }), encoding="utf-8")
    module.validate_target = lambda lane, cuda_root: {
        "hostname": "dsw-test",
        "device": 0,
        "gpu": lane["target"]["gpu_name"],
        "compute_capability": lane["target"]["compute_capability"],
        "sm_count": lane["target"]["sm_count"],
        "driver": "fixture",
    }
    module.validate_inputs = lambda *unused: "fixture"
    module.validate_lane_files = lambda *unused: None
    assert module.main([
        str(script), "--manifest", str(cli_manifest), "--lane",
        str(lane_dir / "a800-sm80.json"), "check", "--checkout",
        str(checkout), "--data-root", str(checkout), "--cuda-version", "13.3"
    ]) == 0

    bad_lane = scratch / "bad.json"
    bad_lane.write_text(json.dumps({
        "schema_version": 1,
        "id": "bad",
        "target": sm80["target"],
        "model_target": sm89["model_target"],
        "toolchain": sm80["toolchain"],
        "simulation": sm80["simulation"],
    }), encoding="utf-8")
    try:
        module.load_lane(bad_lane)
        raise AssertionError("mismatched lane target was accepted")
    except module.CampaignError as problem:
        assert "compute capabilities disagree" in str(problem)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
