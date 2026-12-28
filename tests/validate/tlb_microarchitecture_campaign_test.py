#!/usr/bin/env python3
"""Host-only checks for discrete uTLB microarchitecture classification."""

import argparse
import importlib.util
import json
from pathlib import Path
import sys
import tempfile


def load_subject(path):
    specification = importlib.util.spec_from_file_location(
        "tlb_microarchitecture_campaign", path)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def expect(condition, detail):
    if not condition:
        raise AssertionError(detail)


def write_sass(path, symbol, clocks):
    lines = ["arch = sm_80", "Function : " + symbol,
             "/*0000*/ LDG.E.64.STRONG.GPU R2, [R2.64] ;"]
    for index in range(clocks):
        lines.append("/*%04x*/ CS2R R4, SR_CLOCKLO ;" % (0x10 + index * 0x10))
    lines.append("/*0100*/ WARPSYNC R3 ;")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def policy_class(case_id):
    return "miss" if case_id in (
        "full-p0", "refresh-p0-target-p1", "refresh-p7-target-p0") else "hit"


def write_policy(path, case, classification):
    value = 200 if classification == "miss" else 100
    lines = ["# schema=1 compute_capability=80 sm_count=108 "
             "mapping_bytes=2097152 trials=10 prime_pages=%d refresh=%s target=%s" %
             (case["prime"], case["refresh"], case["target"]),
             "minimum,p10,median,p90,maximum", "%d,%d,%d,%d,%d" %
             (value, value, value, value, value), "sample,cycles"]
    lines.extend("%d,%d" % (sample, value) for sample in range(10))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_topology(path, mode):
    delta = -10 if mode in ("self", "same-sm") else 0
    lines = ["# schema=1 mode=%s compute_capability=80 sm_count=108 blocks=4 "
             "resident_capacity=1 dynamic_shared_bytes=0 mapping_bytes=2097152 "
             "samples=4 placement_eligible=1 faults=0" % mode,
             "kind,minimum,p10,median,p90,maximum",
             "cold,200,200,200,200,200",
             "warm,%d,%d,%d,%d,%d" % ((200 + delta,) * 5),
             "delta,%d,%d,%d,%d,%d" % ((delta,) * 5),
             "sm_id,cold,warm,delta"]
    for sm in range(4):
        lines.append("%d,200,%d,%d" % (sm, 200 + delta, delta))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_campaign(root, subject):
    campaign = {"schema_version": 1,
                "target": {"sku": "a800", "architecture": "sm_80",
                           "gpu": "NVIDIA A800", "compute_capability": "8.0",
                           "driver": "test", "sm_count": 108, "device": 0},
                "repetitions": 1,
                "policy_cases": list(subject.POLICY_CASES),
                "topology_modes": list(subject.TOPOLOGY_MODES), "runs": []}
    (root / "campaign.json").write_text(json.dumps(campaign), encoding="utf-8")
    for case in subject.POLICY_CASES:
        directory = root / "policy" / case["id"]
        directory.mkdir(parents=True)
        write_policy(directory / "repetition-0.txt", case, policy_class(case["id"]))
    for mode in subject.TOPOLOGY_MODES:
        directory = root / "topology" / mode
        directory.mkdir(parents=True)
        write_topology(directory / "repetition-0.txt", mode)
    write_sass(root / "policy.sass", subject.POLICY_KERNEL, 2)
    write_sass(root / "topology.sass", subject.TOPOLOGY_KERNEL, 4)


def main(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--subject", type=Path, required=True)
    arguments = parser.parse_args(argv[1:])
    subject = load_subject(arguments.subject)
    with tempfile.TemporaryDirectory() as directory_name:
        root = Path(directory_name)
        build_campaign(root, subject)
        report = subject.analyze(root / "campaign.json", root / "policy.sass",
                                 root / "topology.sass", root / "report")
        expect(report["evidence"]["eligible"],
               "valid discrete microarchitecture evidence was rejected")
        expect(report["policy"]["fifo_rejected"] and
               report["policy"]["refresh_moves_victim"] and
               report["policy"]["non_refreshed_oldest_evicted"],
               "replacement counterexamples were not retained")
        expect(report["topology"]["same_sm_inherits"] and
               report["topology"]["adjacent_sm_separate"],
               "sharing-domain controls were not retained")

        full_p0 = next(case for case in subject.POLICY_CASES
                       if case["id"] == "full-p0")
        write_policy(root / "policy" / "full-p0" / "repetition-0.txt",
                     full_p0, "hit")
        rejected = subject.analyze(root / "campaign.json", root / "policy.sass",
                                   root / "topology.sass", root / "rejected")
        expect(not rejected["evidence"]["eligible"] and
               "policy hit/miss controls overlap" in rejected["evidence"]["blockers"],
               "overlapping controls remained eligible")
    sys.stdout.write("tlb-microarchitecture-campaign: policy and topology checks pass\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
