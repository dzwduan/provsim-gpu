#!/usr/bin/env python3
"""Exercise the behavior fingerprint capture and parity gate."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile


def write(path, cycles, elapsed):
    path.write_text("\n".join([
        "sim.target.sku = a800",
        "sim.target.device_sku = a800",
        "sim.target.trace_arch = sm_80",
        "sim.target.timing_model = a800_sm80_functional_v1",
        "sim.target.fidelity_tier = bringup",
        "sim.target.compute_capability = 80",
        "sim.target.sm_count = 108",
        "sim.trace.target = sm_80",
        "sim.cycles = %d" % cycles,
        "sim.finished = 1",
        "sim.elapsed.run_seconds = %.3f" % elapsed,
        "gpu.launches = 1",
        "gpu.launch_0.seq = 0",
        "gpu.launch_0.cycles = %d" % cycles,
        "gpu.launch_0.ctas = 1",
        "gpu.launch_0.instructions = 4",
        "gpu.rows_loaded = 4",
        "memory.two_level.l1-sector-hits = 2",
        "memory.two_level.l2-sector-misses = 1",
        "memory.two_level.dram-bytes = 128",
        "trace.stored_bytes = 512",
        "sim.memory.events_peak_count = 7",
        "",
    ]) + "\n", encoding="utf-8")


def main(argv):
    subject = Path(argv[1])
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        first = root / "first.txt"
        second = root / "second.txt"
        left = root / "left.json"
        right = root / "right.json"
        write(first, 10, 1.0)
        write(second, 10, 9.0)
        for report, output in ((first, left), (second, right)):
            result = subprocess.run([
                sys.executable, str(subject), "capture", "--report", str(report),
                "--trace-identity", "fresh-a800-trace",
                "--config-identity", "a800-test", "--toolchain-identity", "portable",
                "--output", str(output)],
                check=False)
            if result.returncode != 0:
                return result.returncode
        captured = json.loads(left.read_text(encoding="utf-8"))
        if "sim.memory.events_peak_count" not in captured["global_counters"] or \
                "trace.stored_bytes" not in captured["global_counters"]:
            return 1
        if subprocess.run([sys.executable, str(subject), "compare", str(left), str(right)],
                          check=False).returncode != 0:
            return 1
        changed_report = root / "changed.txt"
        write(changed_report, 11, 9.0)
        if subprocess.run([
                sys.executable, str(subject), "capture", "--report", str(changed_report),
                "--trace-identity", "fresh-a800-trace", "--config-identity", "a800-test",
                "--toolchain-identity", "portable",
                "--output", str(right)], check=False).returncode != 0:
            return 1
        mismatch = subprocess.run([sys.executable, str(subject), "compare", str(left), str(right)],
                                  check=False, capture_output=True, text=True)
        if mismatch.returncode != 1 or "counter:sim.cycles" not in mismatch.stdout:
            return 1

        alternate = root / "alternate.json"
        if subprocess.run([
                sys.executable, str(subject), "capture", "--report", str(first),
                "--trace-identity", "different-trace", "--config-identity", "a800-test",
                "--toolchain-identity", "portable",
                "--output", str(alternate)], check=False).returncode != 0:
            return 1
        if subprocess.run([sys.executable, str(subject), "compare", str(left), str(alternate)],
                          check=False).returncode != 1:
            return 1
        config_alternate = root / "config-alternate.json"
        if subprocess.run([
                sys.executable, str(subject), "capture", "--report", str(first),
                "--trace-identity", "fresh-a800-trace", "--config-identity", "other-config",
                "--toolchain-identity", "portable",
                "--output", str(config_alternate)], check=False).returncode != 0:
            return 1
        if subprocess.run([sys.executable, str(subject), "compare",
                           "--allow-toolchain-identity-change", str(left),
                           str(config_alternate)], check=False).returncode != 1:
            return 1
        toolchain_alternate = root / "toolchain-alternate.json"
        if subprocess.run([
                sys.executable, str(subject), "capture", "--report", str(first),
                "--trace-identity", "fresh-a800-trace", "--config-identity", "a800-test",
                "--toolchain-identity", "native", "--output", str(toolchain_alternate)],
                check=False).returncode != 0:
            return 1
        if subprocess.run([sys.executable, str(subject), "compare", str(left),
                           str(toolchain_alternate)], check=False).returncode != 1:
            return 1
        if subprocess.run([sys.executable, str(subject), "compare",
                           "--allow-toolchain-identity-change", str(left),
                           str(toolchain_alternate)], check=False).returncode != 0:
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
