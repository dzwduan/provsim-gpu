#!/usr/bin/env python3
"""Create and compare simulator behavior fingerprints.

The digest is a parity gate, not an identity claim. It avoids repeatedly
walking every report counter during a passing A/B campaign; a mismatch is
expanded to the exact keys before the command returns failure.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys


# These are host observations or a caller-provided filesystem path. Every
# other report key is part of simulated behavior or target/config identity.
NON_BEHAVIOR_PREFIXES = ("sim.elapsed.", "sim.rate.")
NON_BEHAVIOR_KEYS = {"sim.container"}


def read_report(path):
    values = {}
    with path.open("r", encoding="utf-8") as handle:
        for raw in handle:
            if raw.startswith("#") or " = " not in raw:
                continue
            key, value = raw.rstrip("\n").split(" = ", 1)
            values[key] = value
    return values


def integer(values, key, default=0):
    try:
        return int(values.get(key, default), 0)
    except (TypeError, ValueError):
        return default


def behavior_counters(values):
    result = {}
    for key, value in values.items():
        if key in NON_BEHAVIOR_KEYS or any(key.startswith(prefix)
                                           for prefix in NON_BEHAVIOR_PREFIXES):
            continue
        result[key] = value
    return dict(sorted(result.items()))


def digest(counters):
    canonical = "".join("%s=%s\n" % item for item in sorted(counters.items()))
    # This replaces an O(number-of-counters) comparison in the hot campaign
    # gate. The command still expands a mismatch, so a digest collision cannot
    # change the reported verdict in the supported workflow.
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def capture(arguments):
    values = read_report(arguments.report)
    counters = behavior_counters(values)
    launch_count = integer(values, "gpu.launches")
    launches = []
    one_launch = launch_count == 1
    for index in range(launch_count):
        prefix = "gpu.launch_%d." % index
        launches.append({
            "launch_seq": integer(values, prefix + "seq"),
            "cycles": integer(values, prefix + "cycles"),
            "ctas": integer(values, prefix + "ctas"),
            "instructions": integer(values, prefix + "instructions"),
            "l1_hits": integer(values, "memory.two_level.l1-sector-hits") if one_launch else None,
            "l2_misses": integer(values, "memory.two_level.l2-sector-misses") if one_launch else None,
            "dram_bytes": integer(values, "memory.two_level.dram-bytes") if one_launch else None,
        })
    target = {
        "sku": values.get("sim.target.sku", ""),
        "device_sku": values.get("sim.target.device_sku", ""),
        "trace_arch": values.get("sim.target.trace_arch", ""),
        "timing_model": values.get("sim.target.timing_model", ""),
        "fidelity_tier": values.get("sim.target.fidelity_tier", ""),
        "compute_capability": integer(values, "sim.target.compute_capability"),
        "sm_count": integer(values, "sim.target.sm_count"),
        "trace_target": values.get("sim.trace.target", ""),
    }
    result = {
        "schema_version": 1,
        "trace_identity": {
            "container": arguments.trace_identity,
            "trace_target": values.get("sim.trace.target", ""),
            "stored_bytes": integer(values, "trace.stored_bytes"),
            "rows_loaded": integer(values, "gpu.rows_loaded"),
        },
        "config_identity": arguments.config_identity,
        "toolchain_identity": arguments.toolchain_identity,
        "target_identity": target,
        "launches": launches,
        "global_counters_hash": digest(counters),
        "global_counters": counters,
    }
    arguments.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n",
                                encoding="utf-8")


def compare(arguments):
    left = json.loads(arguments.left.read_text(encoding="utf-8"))
    right = json.loads(arguments.right.read_text(encoding="utf-8"))
    if left.get("schema_version") != 1 or right.get("schema_version") != 1:
        print("behavior fingerprint schema is unsupported", file=sys.stderr)
        return 2
    # Metadata is always compared. The counter digest is the fast parity gate:
    # equal hashes avoid walking the full report, while unequal hashes change
    # the verdict immediately. SHA-256 is used only for this materially larger
    # counter set; it is not an identity claim for a trace or a build.
    fields = ["trace_identity", "target_identity", "launches", "config_identity"]
    if not arguments.allow_toolchain_identity_change:
        fields.append("toolchain_identity")
    differences = [field for field in fields if left.get(field) != right.get(field)]
    if left.get("global_counters_hash") != right.get("global_counters_hash"):
        differences.append("global_counters_hash")
        left_counters = left.get("global_counters", {})
        right_counters = right.get("global_counters", {})
        differences.extend(
            "counter:" + key
            for key in sorted(set(left_counters) | set(right_counters))
            if left_counters.get(key) != right_counters.get(key))
    if differences:
        print("behavior mismatch: " + ", ".join(differences))
        return 1
    print("behavior identical")
    return 0


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    capture_parser = subparsers.add_parser("capture")
    capture_parser.add_argument("--report", type=Path, required=True)
    capture_parser.add_argument("--trace-identity", required=True)
    capture_parser.add_argument("--config-identity", required=True)
    capture_parser.add_argument("--toolchain-identity", required=True)
    capture_parser.add_argument("--output", type=Path, required=True)
    compare_parser = subparsers.add_parser("compare")
    compare_parser.add_argument("left", type=Path)
    compare_parser.add_argument("right", type=Path)
    compare_parser.add_argument("--allow-toolchain-identity-change", action="store_true")
    arguments = parser.parse_args(argv[1:])
    if arguments.command == "capture":
        capture(arguments)
        return 0
    return compare(arguments)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
