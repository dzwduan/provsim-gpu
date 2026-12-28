#!/usr/bin/env python3
"""Host-only checks for the target-specific translation campaign parser."""

import argparse
import importlib.util
from pathlib import Path
import sys
import tempfile


def load_subject(path):
    specification = importlib.util.spec_from_file_location(
        "tlb_translation_campaign", path)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def expect(condition, detail):
    if not condition:
        raise AssertionError(detail)


def sample_text(subject, capability=80, sm_count=108):
    lines = ["# schema=3 seed=24301 compute_capability=%d sm_count=%d" %
             (capability, sm_count),
             "minimum_mapping_bytes=2097152 recommended_mapping_bytes=2097152",
             "points,dense_cycles,sparse_cycles,delta_cycles"]
    for points in subject.POINT_COUNTS:
        delta = 0.0 if points <= 16 else 10.0
        lines.append("%d,100.000,%.3f,%.3f" %
                     (points, 100.0 + delta, delta))
    return "\n".join(lines) + "\n"


def main(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--subject", type=Path, required=True)
    arguments = parser.parse_args(argv[1:])
    subject = load_subject(arguments.subject)

    parsed = subject.parse_output(sample_text(subject))
    expect(parsed["metadata"]["compute_capability"] == 80,
           "SM80 metadata did not round trip")
    expect(len(parsed["rows"]) == len(subject.POINT_COUNTS),
           "translation point matrix was shortened")
    target = {"sku": "a800", "compute_capability": "8.0",
              "expected_sm_count": 108}
    report = subject.summarize([parsed] * 3, "sm_80", target)
    expect(report["positive_transition_candidates"] == [17],
           "the translation regime boundary was not retained")
    expect(report["stable_positive_runs"] == [{"start": 17, "end": 2048,
                                                "points": list(subject.POINT_COUNTS[6:])}],
           "stable positive translation runs were not retained")
    expect(report["reach_evidence"]["page_bytes"] == 2097152 and
           report["reach_evidence"]["first_stable_positive_run"] == 17,
           "translation reach evidence did not retain its page unit or boundary")
    expect(not report["analyzer_change"]["applied"],
           "translation analyzer claimed to mutate the model")

    with tempfile.TemporaryDirectory() as directory_name:
        directory = Path(directory_name)
        listing = directory / "probe.sass"
        listing.write_text(
            "arch = sm_80\n\tFunction : chase\n"
            "/*0000*/ LDG.E.64 R2, [R2] ;\n"
            "/*0010*/ CS2R R4, SR_CLOCKLO ;\n"
            "/*0020*/ CS2R R5, SR_CLOCKLO ;\n", encoding="utf-8")
        checked = subject.check_sass(listing, "sm_80")
        expect(checked["architecture"] == "sm_80" and checked["cg_loads"] == 1,
               "SM80 translation SASS gate failed")
        try:
            subject.check_sass(listing, "sm_89")
        except subject.CampaignError:
            pass
        else:
            raise AssertionError("SM80 translation SASS was accepted as sm_89")

    sys.stdout.write("tlb-translation-campaign: schema, target and SASS checks pass\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
