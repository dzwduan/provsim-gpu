#!/usr/bin/env python3

import argparse
import json
from pathlib import Path
import os
import subprocess


def config_values(path):
    values = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if " = " in line:
            key, value = line.split(" = ", 1)
            values[key] = value
    return values


def check_missing_host(script, *arguments):
    environment = os.environ.copy()
    environment.pop("NVARCHSIM_REMOTE_HOST", None)
    # Keep SSH off PATH so a regression cannot reach a real host.
    environment["PATH"] = ""
    result = subprocess.run(["/bin/bash", str(script), *arguments],
                            env=environment, capture_output=True, text=True)
    assert result.returncode == 2, result.stderr
    assert "NVARCHSIM_REMOTE_HOST" in result.stderr, result.stderr


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--target-config", type=Path, required=True)
    parser.add_argument("--remote-script", type=Path, required=True)
    parser.add_argument("--inventory-script", type=Path, required=True)
    arguments = parser.parse_args()

    manifest = json.loads(arguments.manifest.read_text(encoding="utf-8"))
    target = manifest["target"]
    assert target == {
        "gpu_name": "NVIDIA GeForce RTX 4090",
        "compute_capability": "8.9",
        "sm_count": 128,
        "device": 0,
    }
    assert manifest["model_target"] == {
        "sku": "rtx4090", "compute_capability": 89, "sm_count": 128}
    config = config_values(arguments.target_config)
    assert config["target.sku"] == "rtx4090"
    assert config["target.compute_capability"] == "89"
    assert config["target.sm_count"] == "128"
    check_missing_host(arguments.remote_script, "status")
    check_missing_host(arguments.inventory_script, "--checkout", "/tmp/fixture")


if __name__ == "__main__":
    main()
