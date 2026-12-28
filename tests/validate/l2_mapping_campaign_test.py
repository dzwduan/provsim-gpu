#!/usr/bin/env python3
"""Host-only checks for LTS identity parsing and held-out validation."""

import argparse
import csv
import importlib.util
from pathlib import Path
import sys
import tempfile


def load_subject(path):
    specification = importlib.util.spec_from_file_location("l2_mapping_campaign", path)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def one_hot(index, count=36):
    values = [0.0] * count
    values[index] = 1.0
    return values


def case(case_id, split, base_id, axis, mask):
    return {"case_id": case_id, "split": split, "base_id": base_id,
            "backing_id": base_id // 2, "anchor_line": 0, "axis": axis,
            "mask": mask, "backing_line": mask, "virtual_line": mask,
            "virtual_address": mask * 128, "mapping_bytes": 2 * 1024 * 1024}


def matrix(observable=True):
    cases = []
    instances = []
    anchors = {0: 3, 1: 7, 2: 12, 3: 20}
    for base_id, anchor in anchors.items():
        split = "train" if base_id < 2 else "holdout"
        rows = [("anchor", 0, anchor), ("physical", 1, anchor ^ 1),
                ("physical", 2, anchor ^ 2), ("logical", 1, anchor)]
        if split == "holdout":
            rows.append(("physical", 3, anchor ^ 1 ^ 2))
        for axis, mask, identity in rows:
            cases.append(case(len(cases), split, base_id, axis, mask))
            instances.append(identity)
    results = [{"ncu_id": index, "aggregate": 1.0,
                "instances": one_hot(identity) if observable else []}
               for index, identity in enumerate(instances)]
    return cases, results


def expect(condition, detail):
    if not condition:
        raise AssertionError(detail)


def write_matrix_files(subject, directory, cases, results):
    fields = ["case_id", "split", "base_id", "backing_id", "anchor_line", "axis",
              "mask", "backing_line", "virtual_line", "virtual_address", "mapping_bytes"]
    probe = directory / "probe.csv"
    with probe.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in cases:
            writer.writerow(row)

    ncu = directory / "ncu.csv"
    with ncu.open("w", encoding="utf-8", newline="") as handle:
        handle.write("==PROF== Connected to process 42\n")
        writer = csv.writer(handle, quoting=csv.QUOTE_ALL)
        writer.writerow(["ID", "Kernel Name", "Metric Name", "Metric Unit", "Metric Value"])
        for result in results:
            values = [result["aggregate"]] + result["instances"]
            writer.writerow([result["ncu_id"], subject.KERNEL, subject.METRIC, "request",
                             "; ".join(str(value) for value in values)])

    listing = directory / "probe.sass"
    listing.write_text("""
Function : l2_slice_identity
        /*0000*/ LDG.E.STRONG.GPU R2, [R4.64] ;
        /*0010*/ STG.E [R6.64], R2 ;
Function : another_kernel
        /*0000*/ EXIT ;
""", encoding="utf-8")
    return probe, ncu, listing


def write_wide_ncu(subject, path, results):
    with path.open("w", encoding="utf-8", newline="") as handle:
        handle.write("==PROF== Connected to process 43\n")
        writer = csv.writer(handle, quoting=csv.QUOTE_ALL)
        writer.writerow(["ID", "Kernel Name", subject.METRIC])
        writer.writerow(["", "", "request"])
        for result in results:
            cell = "%s (%s)" % (
                result["aggregate"], "; ".join(str(value) for value in result["instances"]))
            writer.writerow([result["ncu_id"], subject.KERNEL, cell])


def main(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--subject", type=Path, required=True)
    arguments = parser.parse_args(argv[1:])
    subject = load_subject(arguments.subject)
    fatal_ncu = (Path(__file__).parents[1] / "fixtures" / "validate" /
                 "ncu_zero_exit_lock_error.stderr").read_text(encoding="utf-8")

    expect(subject.metric_numbers("1; 0; 1; 0") == [1.0, 0.0, 1.0, 0.0],
           "semicolon-separated NCU instance values were not parsed")
    expect(subject.raw_metric_numbers("1 (0; 1; 0)") == [1.0, 0.0, 1.0, 0.0],
           "NCU 2024.3 raw-page instance cell was not parsed")

    command = subject.build_ncu_command(Path("/opt/ncu"), Path("raw.csv"),
                                        Path("report"), Path("probe"))
    expect(command[command.index("--page") + 1] == "raw", "NCU command left the raw page")
    expect(command[command.index("--print-metric-instances") + 1] == "values",
           "NCU command dropped metric instances")
    expect("--print-metric-name" not in command,
           "raw-page command kept the details-only --print-metric-name option")
    expect("--launch-count" not in command, "full NCU command was limited to a preflight")
    preflight = subject.build_ncu_command(Path("/opt/ncu"), Path("preflight.csv"),
                                          Path("preflight-report"), Path("probe"),
                                          launch_count=1)
    expect(preflight[preflight.index("--launch-count") + 1] == "1",
           "NCU preflight does not stop collection after one matching launch")

    cases, results = matrix(observable=True)
    subject.require_preflight_result(results[:1])
    try:
        subject.require_preflight_result([])
    except subject.CampaignError as problem:
        expect("expected one" in str(problem), "empty preflight failed for the wrong reason")
    else:
        raise AssertionError("empty NCU preflight was accepted")
    report, predictions = subject.analyze(cases, results, {"kernel": subject.KERNEL})
    expect(report["instance_identity"]["observable"], "one-hot identities were rejected")
    expect(report["logical_alias"]["invariant"], "same-backing aliases changed identity")
    expect(report["relative_xor_candidate"]["status"] ==
           "passes_held_out_relative_only", "held-out XOR candidate did not pass")
    expect(len(predictions) == 6, "not every held-out physical row was predicted")
    expect(not report["simulator_change"]["eligible"],
           "a page-relative candidate was promoted into a simulator mapping")

    cases, results = matrix(observable=False)
    report, _ = subject.analyze(cases, results, {"kernel": subject.KERNEL})
    expect(not report["instance_identity"]["observable"],
           "aggregate-only NCU output was treated as instance identity")
    expect("aggregate" in report["instance_identity"]["reason"],
           "aggregate-only output did not explain the observability boundary")

    with tempfile.TemporaryDirectory() as directory:
        directory = Path(directory)
        cases, results = matrix(observable=True)
        probe, ncu, listing = write_matrix_files(subject, directory, cases, results)
        report = subject.analyze_files(probe, ncu, listing, directory / "report")
        expect(report["relative_xor_candidate"]["status"] ==
               "passes_held_out_relative_only", "file-level NCU round trip did not pass")

        wide = directory / "ncu-wide.csv"
        write_wide_ncu(subject, wide, results)
        parsed = subject.read_ncu_results(wide)
        expect(parsed == results, "NCU 2024.3 wide raw CSV did not round trip")

        aggregate_only = directory / "ncu-aggregate.csv"
        with aggregate_only.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, quoting=csv.QUOTE_ALL)
            writer.writerow(["ID", "Kernel Name", subject.METRIC])
            writer.writerow(["", "", "request"])
            writer.writerow([0, subject.KERNEL, 1])
        try:
            subject.analyze_files(probe, aggregate_only, listing,
                                  directory / "aggregate-report")
        except subject.CampaignError as problem:
            expect("aggregate counters are ineligible" in str(problem),
                   "aggregate-only raw CSV failed for the wrong reason")
        else:
            raise AssertionError("aggregate-only raw CSV was accepted as LTS identity")
        ncu.write_text(ncu.read_text(encoding="utf-8") + fatal_ncu, encoding="utf-8")
        try:
            subject.analyze_files(probe, ncu, listing, directory / "fatal-report")
        except subject.CampaignError as problem:
            expect("fatal NCU output" in str(problem) and "lock directory" in str(problem),
                   "parseable L2 CSV did not retain the fatal NCU line")
        else:
            raise AssertionError("parseable L2 CSV with fatal NCU output was accepted")
        for name in ("probe.csv", "ncu.stderr"):
            stream = directory / ("fatal-" + name)
            stream.write_text(fatal_ncu, encoding="utf-8")
            try:
                subject.reject_fatal_ncu_output([stream])
            except subject.CampaignError:
                pass
            else:
                raise AssertionError("fatal NCU output in %s was accepted" % name)

        cases, results = matrix(observable=True)
        training_row = next(row for row in cases if row["base_id"] == 1 and
                            row["axis"] == "physical" and row["mask"] == 1)
        results[training_row["case_id"]]["instances"] = one_hot(5)
        report, _ = subject.analyze(cases, results, {"kernel": subject.KERNEL})
        expect(report["relative_xor_candidate"]["status"] ==
               "rejected_on_training_bases", "inconsistent training delta was accepted")

        cases, results = matrix(observable=True)
        heldout_row = next(row for row in cases if row["base_id"] == 2 and
                           row["axis"] == "physical" and row["mask"] == 3)
        results[heldout_row["case_id"]]["instances"] = one_hot(14)
        report, _ = subject.analyze(cases, results, {"kernel": subject.KERNEL})
        expect(report["relative_xor_candidate"]["status"] ==
               "rejected_on_held_out_bases", "wrong held-out identity was accepted")

        check = subject.sass_check(listing)
        expect("STRONG.GPU" in check["load"], "retained .cg load was not accepted")
        listing.write_text("""
Function : l2_slice_identity
        /*0000*/ LDG.E.STRONG.GPU R2, [R4.64] ;
        /*0010*/ LDG.E.STRONG.GPU R3, [R8.64] ;
        /*0020*/ STG.E [R6.64], R2 ;
""", encoding="utf-8")
        try:
            subject.sass_check(listing)
        except subject.CampaignError:
            pass
        else:
            raise AssertionError("two retained loads passed the single-request SASS check")

        probe.write_text(
            "case_id,split,base_id,backing_id,anchor_line,axis,mask,backing_line,"
            "virtual_line,virtual_address,mapping_bytes\n"
            "0,train,broken,0,0,anchor,0,0,0,0x0,2097152\n", encoding="utf-8")
        try:
            subject.read_probe_cases(probe)
        except subject.CampaignError:
            pass
        else:
            raise AssertionError("malformed probe numeric field did not produce CampaignError")

    sys.stdout.write("l2-mapping-campaign: parser, observability, held-out and SASS checks pass\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
