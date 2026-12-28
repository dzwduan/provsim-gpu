#!/usr/bin/env python3
"""Subject: the L1 mapping experiment preserves its inference boundaries."""

import argparse
import csv
import importlib.util
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def load_subject(path):
    specification = importlib.util.spec_from_file_location("l1_mapping_experiment", path)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module

def main(argv):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--script", type=Path, required=True)
    parser.add_argument("--duplicate-sm89-sass", type=Path, required=True)
    parser.add_argument("--branch-gate-sm89-sass", type=Path, required=True)
    parser.add_argument("--ncu-fatal-stderr", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    arguments = parser.parse_args(argv[1:])
    subject = load_subject(arguments.script)
    valid_sass = arguments.duplicate_sm89_sass.read_text(encoding="utf-8")
    branch_gate_sass = arguments.branch_gate_sm89_sass.read_text(encoding="utf-8")
    fatal_ncu_stderr = arguments.ncu_fatal_stderr.read_text(encoding="utf-8")
    failures = []

    def expect(condition, detail):
        if not condition:
            failures.append(detail)

    plan = subject.default_plan()
    expect(len(plan) == 46, "the fixed matrix no longer has 46 cases")
    expect(len({case["case_id"] for case in plan}) == len(plan),
           "the fixed matrix repeats a case identifier")
    roles = {case["role"] for case in plan}
    expect("training" in roles and "heldout" in roles,
           "training and held-out selector cases are not both explicit")

    by_id = {case["case_id"]: case for case in plan}
    expect(by_id["train_b0000_dense_s01_n256"]["mod4_lru_prediction"] == "hit",
           "balanced stride-one control does not predict a hit")
    expect(by_id["train_b0000_dense_s04_n256"]["mod4_lru_prediction"] == "evicted",
           "the known-wrong modulo-four selector does not predict its direct conflict")
    expect(by_id["train_b0000_alias_n256"]["mod4_lru_prediction"] == "evicted",
           "2 MiB aliases lost their common modulo-four residue")
    expect(by_id["train_b0000_alias_n1024_refresh_768"]["mod4_lru_prediction"] ==
           "evicted", "the 256-post-refresh LRU boundary predicts a hit")
    expect(by_id["train_b0000_alias_n1024_refresh_769"]["mod4_lru_prediction"] == "hit",
           "the 255-post-refresh LRU boundary predicts an eviction")

    plan_path = arguments.scratch / "l1-mapping-plan.csv"
    plan_path.parent.mkdir(parents=True, exist_ok=True)
    subject.write_plan(plan_path, plan)
    expect(b"\r" not in plan_path.read_bytes(),
           "the plan writer emitted CRLF that std::getline would retain")
    expect(subject.read_plan(plan_path) == [
        {field: str(case[field]) for field in subject.PLAN_FIELDS} for case in plan
    ], "plan CSV does not round-trip exactly")

    eligible = subject.check_sass_text(valid_sass)
    expect(eligible["eligible"], "valid retained SASS was rejected: %r" % eligible)
    first_sm89_image = valid_sass.split("Fatbin elf code:", 1)[0]
    first_only = subject.check_sass_text(first_sm89_image)
    expect(not first_only["eligible"] and
           "images have no Function" in "; ".join(first_only["failures"]),
           "the PTX-only sm_89 image did not fail for the absent function")
    missing_timed_load = valid_sass.replace(
        "/*0090*/                   LDG.E.STRONG.SM R2, [R4.64] ;",
        "/*0090*/                   IADD3 R2, R2, 0x1, RZ ;")
    expect(not subject.check_sass_text(missing_timed_load)["eligible"],
           "a clock interval with no target load was accepted")
    missing_preclock_gate = valid_sass.replace(
        "@!P1 BRA 0x80", "@!P1 BRA 0x70")
    expect(not subject.check_sass_text(missing_preclock_gate)["eligible"],
           "a prior walk whose result does not gate the opening clock was accepted")
    missing_completion_gate = valid_sass.replace(
        "@!P0 BRA 0xe0", "@!P0 BRA 0xd0")
    expect(not subject.check_sass_text(missing_completion_gate)["eligible"],
           "a timed load whose result does not gate completion was accepted")
    spilled = valid_sass.replace(
        "/*0100*/                   BRA 0x20 ;",
        "/*0100*/                   LDL R14, [R1] ;")
    expect(not subject.check_sass_text(spilled)["eligible"],
           "a local-memory spill was accepted")

    branch_eligible = subject.check_sass_text(branch_gate_sass)
    expect(branch_eligible["eligible"],
           "real zero-path branch-to-clock SASS was rejected: %r" % branch_eligible)
    expect(branch_eligible["facts"].get("preclock_gate") == "zero-branch-to-clock" and
           branch_eligible["facts"].get("completion_gate") == "zero-branch-to-clock",
           "real zero-path branch gates were not identified as control dependencies")
    wrong_opening_target = branch_gate_sass.replace("@!P1 BRA 0x290", "@!P1 BRA 0x280")
    expect(not subject.check_sass_text(wrong_opening_target)["eligible"],
           "an opening branch that does not target the clock was accepted")
    wrong_closing_target = branch_gate_sass.replace("@!P1 BRA 0x310", "@!P1 BRA 0x300")
    expect(not subject.check_sass_text(wrong_closing_target)["eligible"],
           "a closing branch that does not target the clock was accepted")
    wrong_closing_source = branch_gate_sass.replace(
        "P1, PT, R0, RZ, PT", "P1, PT, R7, RZ, PT")
    expect(not subject.check_sass_text(wrong_closing_source)["eligible"],
           "a closing branch predicate unrelated to the timed load was accepted")
    expensive_zero_path = branch_gate_sass.replace("@!P1 BRA 0x290", "@P1 BRA 0x290")
    expect(not subject.check_sass_text(expensive_zero_path)["eligible"],
           "a zero-valued load that falls through NANOSLEEP was accepted")

    cases = [
        subject.make_case("hot", "training-control", "hot", 0, 0, 0, repetitions=3),
        subject.make_case("evict", "training-evict-reference", "alias", 0, 0, 1024,
                          repetitions=3),
        subject.make_case("conflict", "training", "dense", 0, 4, 256,
                          repetitions=3),
    ]
    samples = {"hot": [39, 40, 41], "evict": [299, 300, 301],
               "conflict": [41, 42, 43]}
    launches = []
    for value in (1, 2, 3):
        launches.append({"metrics": {
            subject.NCU_METRICS[0]: 100 + value,
            subject.NCU_METRICS[1]: 10 + value,
            subject.NCU_METRICS[2]: 20 + value,
            subject.NCU_METRICS[3]: 0,
        }})
    rows = subject.summarize(cases, samples, launches)
    expect(rows[2]["observed"] == "hit-like",
           "per-base references did not classify the synthetic conflict as hit-like")
    expect(rows[2]["mod4_lru_prediction"] == "evicted" and
           rows[2]["prediction_matches"] == "no",
           "the synthetic direct contradiction was not reported plainly")

    a800_subset = subject.plan_for_base_lines(["0", "509"])
    expect(len(a800_subset) == 26 and
           {int(case["base_line"]) for case in a800_subset} == {0, 509},
           "target-specific base-line selection changed the fixed matrix")
    direct_rows = subject.summarize(cases, samples, None)
    expect(all(row["l1_hits"] == "not-measured" and
               row["l1_misses"] == "not-measured"
               for row in direct_rows),
           "direct-only summaries invented cache counters")
    expect(subject.plan_for_base_lines(["0", "509"])[0]["role"].endswith("-control") and
           any(case["role"].endswith("-evict-reference")
               for case in subject.plan_for_base_lines(["0", "509"])),
           "selected base lines lost the reference controls")
    sm80_fixture = valid_sass.replace("arch = sm_89", "arch = sm_80")
    expect(subject.check_sass_text(sm80_fixture, "sm_80")["eligible"],
           "non-default target SASS was not checked through the architecture argument")

    old_metadata = {"schema_version": 1, "architecture": "sm_89"}
    expect(not subject.metadata_is_direct_only(old_metadata),
           "legacy metadata would be treated as direct-only")
    expect(subject.metadata_is_direct_only({"counter_status": "not-measured"}),
           "explicit direct-only metadata was not recognized")

    with tempfile.TemporaryDirectory(dir=str(arguments.scratch)) as temporary:
        temporary_path = Path(temporary)
        wide_fields = ["ID", "Kernel Name"] + subject.NCU_METRICS

        def write_wide_ncu(path, missing=False):
            with path.open("w", encoding="utf-8", newline="") as handle:
                handle.write("==PROF== Connected\n")
                writer = csv.DictWriter(handle, fieldnames=wide_fields)
                writer.writeheader()
                writer.writerow({"ID": "", "Kernel Name": "",
                                 **{metric: "sector" for metric in subject.NCU_METRICS}})
                for identifier, value in ((2, 3), (0, 1), (1, 2)):
                    metrics = {metric: 100 * value + metric_index
                               for metric_index, metric in enumerate(subject.NCU_METRICS)}
                    if missing and identifier == 1:
                        metrics[subject.NCU_METRICS[0]] = ""
                    writer.writerow({"ID": identifier,
                                     "Kernel Name": "l1_mapping_prime_probe",
                                     **metrics})

        wide_ncu = temporary_path / "wide-ncu.csv"
        write_wide_ncu(wide_ncu)
        parsed_wide = subject.parse_ncu(wide_ncu, cases)
        expect(len(parsed_wide) == 3 and
               parsed_wide[2]["metrics"][subject.NCU_METRICS[3]] == 303,
               "wide NCU raw-page CSV did not align launch IDs with plan order")

        missing_wide_ncu = temporary_path / "wide-ncu-missing.csv"
        write_wide_ncu(missing_wide_ncu, missing=True)
        try:
            subject.parse_ncu(missing_wide_ncu, cases)
            failures.append("wide NCU row with an empty metric was accepted")
        except subject.ExperimentError as problem:
            expect("lacks metrics" in str(problem),
                   "wide NCU empty metric did not use the missing-metric diagnostic")

        def write_long_ncu(path, missing=False):
            with path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=[
                    "ID", "Kernel Name", "Metric Name", "Metric Value"])
                writer.writeheader()
                for identifier, value in ((2, 3), (0, 1), (1, 2)):
                    for metric_index, metric in enumerate(subject.NCU_METRICS):
                        metric_value = 100 * value + metric_index
                        if missing and identifier == 1 and metric_index == 0:
                            metric_value = ""
                        writer.writerow({"ID": identifier,
                                         "Kernel Name": "l1_mapping_prime_probe",
                                         "Metric Name": metric,
                                         "Metric Value": metric_value})

        long_ncu = temporary_path / "long-ncu.csv"
        write_long_ncu(long_ncu)
        parsed_long = subject.parse_ncu(long_ncu, cases)
        expect(parsed_long == parsed_wide,
               "long and wide NCU CSVs produce different launch metrics")

        missing_long_ncu = temporary_path / "long-ncu-missing.csv"
        write_long_ncu(missing_long_ncu, missing=True)
        try:
            subject.parse_ncu(missing_long_ncu, cases)
            failures.append("long NCU row with an empty metric was accepted")
        except subject.ExperimentError as problem:
            expect("lacks metrics" in str(problem),
                   "long NCU empty metric did not use the missing-metric diagnostic")

        fatal_path = temporary_path / "ncu-program.stderr"
        fatal_path.write_text(fatal_ncu_stderr, encoding="utf-8")
        fatal = subject.find_fatal_ncu_output([fatal_path])
        expect(fatal is not None and "lock directory" in fatal[1],
               "zero-exit NCU lock-directory output was not classified as fatal")
        campaign_with_fatal = temporary_path / "fatal-campaign"
        campaign_with_fatal.mkdir()
        (campaign_with_fatal / "ncu-program.stderr").write_text(
            fatal_ncu_stderr, encoding="utf-8")
        try:
            subject.report_campaign(campaign_with_fatal)
            failures.append("campaign analyzed fatal NCU output")
        except subject.ExperimentError as problem:
            expect("fatal NCU output" in str(problem) and "lock directory" in str(problem),
                   "fatal NCU refusal did not retain the failing line")

        sass_path = temporary_path / "valid.sass"
        sass_path.write_text(valid_sass, encoding="utf-8")
        campaign = temporary_path / "campaign"
        run_arguments = argparse.Namespace(
            output=campaign, binary=temporary_path / "missing-binary",
            sass=sass_path, ncu=Path("ncu"), device=0, plan=None)
        try:
            subject.run_campaign(run_arguments)
            failures.append("run accepted a missing binary")
        except subject.ExperimentError:
            pass
        expect(not campaign.exists(),
               "input validation left a poisoned campaign directory behind")

        with tempfile.TemporaryDirectory() as archive_temporary:
            archive_path = Path(archive_temporary)
            archive_checkout = archive_path / "archive-checkout"
            archive_scripts = archive_checkout / "scripts"
            archive_scripts.mkdir(parents=True)
            archive_script = archive_scripts / "l1-mapping-experiment.py"
            shutil.copy2(arguments.script, archive_script)
            fake_binary = archive_path / "l1-mapping-probe"
            fake_binary.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake_binary.chmod(0o755)
            fake_ncu = archive_path / "ncu"
            fake_ncu.write_text("#!/bin/sh\necho 'Nsight Compute fake'\nexit 0\n",
                                encoding="utf-8")
            fake_ncu.chmod(0o755)
            archive_output = archive_path / "archive-output"
            archive_run = subprocess.run(
                [sys.executable, str(archive_script), "run",
                 "--binary", str(fake_binary), "--sass",
                 str(arguments.branch_gate_sm89_sass), "--ncu", str(fake_ncu),
                 "--output", str(archive_output)],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
            expect(archive_run.returncode == 1 and "rev-parse" in archive_run.stderr,
                   "non-git checkout did not fail at git provenance")
            expect(not archive_output.exists(),
                   "failed git provenance left a partial campaign directory")

    if failures:
        for failure in failures:
            sys.stderr.write("l1-mapping-experiment: %s\n" % failure)
        return 1
    sys.stdout.write("l1-mapping-experiment: ok\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
