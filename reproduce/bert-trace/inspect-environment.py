#!/usr/bin/env python3

import os
import platform
import subprocess
import sys


EXPECTED_PYTHON = (3, 10)
EXPECTED_TORCH = "2.13.0+cu126"
EXPECTED_TRANSFORMERS = "5.15.1"
EXPECTED_TORCH_CUDA = "12.6"
EXPECTED_NVCC = "V12.6.85"
EXPECTED_CAPABILITY = (8, 9)


transformers_site = os.environ.get("NVARCHSIM_TRANSFORMERS_SITE_PACKAGES")
if transformers_site:
    sys.path.append(transformers_site)

import torch  # noqa: E402
import transformers  # noqa: E402


def command_output(command):
    completed = subprocess.run(
        command, check=False, text=True, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT)
    if completed.returncode != 0:
        raise RuntimeError("%s failed: %s" %
                           (" ".join(command), completed.stdout.strip()))
    return completed.stdout.strip()


def main():
    failures = []
    if sys.version_info[:2] != EXPECTED_PYTHON:
        failures.append("Python %d.%d, expected 3.10" % sys.version_info[:2])
    if torch.__version__ != EXPECTED_TORCH:
        failures.append("torch %s, expected %s" %
                        (torch.__version__, EXPECTED_TORCH))
    if transformers.__version__ != EXPECTED_TRANSFORMERS:
        failures.append("transformers %s, expected %s" %
                        (transformers.__version__, EXPECTED_TRANSFORMERS))
    if torch.version.cuda != EXPECTED_TORCH_CUDA:
        failures.append("PyTorch CUDA %s, expected %s" %
                        (torch.version.cuda, EXPECTED_TORCH_CUDA))
    if platform.machine().lower() not in ("x86_64", "amd64"):
        failures.append("machine %s, expected x86-64" % platform.machine())
    if not torch.cuda.is_available():
        failures.append("CUDA is unavailable to PyTorch")
        capability = None
        gpu_name = "unavailable"
    else:
        capability = torch.cuda.get_device_capability(0)
        gpu_name = torch.cuda.get_device_name(0)
        if capability != EXPECTED_CAPABILITY:
            failures.append("compute capability %d.%d, expected 8.9" % capability)

    print("platform=%s" % platform.platform())
    print("python=%s" % platform.python_version())
    print("torch=%s" % torch.__version__)
    print("torch_cuda=%s" % torch.version.cuda)
    print("transformers=%s" % transformers.__version__)
    print("gpu=%s" % gpu_name)
    if capability is not None:
        print("compute_capability=%d.%d" % capability)
    print("driver=%s" % command_output([
        "nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader",
        "--id=0"]))
    nvcc_output = command_output(["nvcc", "--version"])
    nvcc_lines = nvcc_output.splitlines()
    nvcc_summary = " | ".join(nvcc_lines[-2:])
    print("nvcc=%s" % nvcc_summary)
    if EXPECTED_NVCC not in nvcc_output:
        failures.append("nvcc %s, expected %s" %
                        (nvcc_summary, EXPECTED_NVCC))

    if failures:
        for failure in failures:
            print("environment mismatch: %s" % failure, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
