#!/usr/bin/env python3
"""Collect and analyze the RTX 4090 single-request LTS identity matrix."""

import argparse
import csv
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time


METRIC = "lts__t_requests_srcunit_tex_op_read.sum"
KERNEL = "l2_slice_identity"
EXPECTED_INSTANCES = 36
FATAL_NCU_RE = re.compile(
    r"==ERROR==|Failed to open/create lock directory", re.IGNORECASE)


class CampaignError(RuntimeError):
    pass


def reject_fatal_ncu_output(paths):
    for path in paths:
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if FATAL_NCU_RE.search(line):
                raise CampaignError("fatal NCU output in %s: %s" %
                                    (path.name, line.strip()))


def write_json(path, value):
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")


def integer(text):
    return int(text, 0)


def read_probe_cases(path):
    with path.open("r", encoding="utf-8") as handle:
        lines = handle.readlines()
    header = next((index for index, line in enumerate(lines)
                   if line.startswith("case_id,split,base_id,")), None)
    if header is None:
        raise CampaignError("probe output has no case header: %s" % path)
    rows = list(csv.DictReader(lines[header:]))
    required = {"case_id", "split", "base_id", "backing_id", "anchor_line",
                "axis", "mask", "backing_line", "virtual_line",
                "virtual_address", "mapping_bytes"}
    if not rows or not required.issubset(rows[0]):
        raise CampaignError("probe output does not carry the identity matrix fields")

    cases = []
    for row in rows:
        if not row.get("case_id"):
            continue
        try:
            held = {name: row[name] for name in required}
            for name in ("case_id", "base_id", "backing_id", "anchor_line", "mask",
                         "backing_line", "virtual_line", "virtual_address", "mapping_bytes"):
                held[name] = integer(held[name])
        except (KeyError, TypeError, ValueError) as problem:
            raise CampaignError("probe case %r has a missing or non-numeric field" %
                                row.get("case_id", "unknown")) from problem
        if held["split"] not in ("train", "holdout"):
            raise CampaignError("case %d has invalid split %r" %
                                (held["case_id"], held["split"]))
        if held["axis"] not in ("anchor", "physical", "logical"):
            raise CampaignError("case %d has invalid axis %r" %
                                (held["case_id"], held["axis"]))
        cases.append(held)
    identifiers = [case["case_id"] for case in cases]
    if identifiers != list(range(len(cases))):
        raise CampaignError("probe case ids are not consecutive from zero")
    return cases


def metric_numbers(text):
    values = []
    for field in text.split(";"):
        cleaned = field.strip().replace(",", "")
        if not cleaned:
            continue
        try:
            values.append(float(cleaned))
        except ValueError as problem:
            raise CampaignError("cannot parse NCU metric value %r" % field) from problem
    if not values:
        raise CampaignError("NCU metric value is empty")
    return values


def raw_metric_numbers(text):
    held = text.strip()
    matched = re.fullmatch(r"([^()]*)\s+\(([^()]*)\)", held)
    if matched is None:
        return metric_numbers(held)
    aggregate = metric_numbers(matched.group(1))
    instances = metric_numbers(matched.group(2))
    if len(aggregate) != 1:
        raise CampaignError("NCU raw metric cell has %d aggregate values" % len(aggregate))
    return aggregate + instances


def read_ncu_results(path):
    reject_fatal_ncu_output([path])
    with path.open("r", encoding="utf-8") as handle:
        lines = handle.readlines()
    header = next((index for index, line in enumerate(lines)
                   if line.startswith("\"ID\"")), None)
    if header is None:
        raise CampaignError("NCU output has no CSV header: %s" % path)

    reader = csv.DictReader(lines[header:])
    fields = set(reader.fieldnames or [])
    long_form = {"Metric Name", "Metric Value"}.issubset(fields)
    if not long_form and METRIC not in fields:
        raise CampaignError("NCU raw CSV has neither long-form metric rows nor a %s column" %
                            METRIC)
    selected = []
    for row in reader:
        if not row.get("ID") or KERNEL not in row.get("Kernel Name", ""):
            continue
        if long_form and row.get("Metric Name") != METRIC:
            continue
        try:
            identifier = int(row["ID"])
        except (KeyError, TypeError, ValueError) as problem:
            raise CampaignError("NCU result has no numeric launch ID") from problem
        value = row.get("Metric Value", "") if long_form else row.get(METRIC, "")
        values = metric_numbers(value) if long_form else raw_metric_numbers(value)
        selected.append({"ncu_id": identifier, "aggregate": values[0],
                         "instances": values[1:]})
    selected.sort(key=lambda result: result["ncu_id"])
    if not selected:
        raise CampaignError("NCU output has no %s rows for %s" % (METRIC, KERNEL))
    if len({result["ncu_id"] for result in selected}) != len(selected):
        raise CampaignError("NCU output repeats the LTS metric for one launch")
    return selected


def require_instance_vectors(results):
    missing = [result["ncu_id"] for result in results
               if len(result["instances"]) != EXPECTED_INSTANCES]
    if missing:
        raise CampaignError(
            "NCU exposed no 36-value LTS instance vector for launch id(s) %s; "
            "aggregate counters are ineligible for slice identity" %
            ",".join(str(identifier) for identifier in missing[:8]))


def require_preflight_result(results):
    if len(results) != 1:
        raise CampaignError("NCU preflight returned %d metric rows, expected one" % len(results))
    require_instance_vectors(results)
    if not is_one(results[0]["aggregate"]) or instance_identity(results[0]) is None:
        raise CampaignError("NCU preflight did not return one aggregate request in one LTS instance")


def sass_check(path):
    text = path.read_text(encoding="utf-8")
    marker = re.compile(r"^\s*Function\s*:\s*" + re.escape(KERNEL) + r"\s*$", re.MULTILINE)
    found = marker.search(text)
    if found is None:
        raise CampaignError("retained SASS has no %s function" % KERNEL)
    following = re.search(r"^\s*Function\s*:", text[found.end():], re.MULTILINE)
    end = found.end() + following.start() if following else len(text)
    region = text[found.end():end]
    loads = [line.strip() for line in region.splitlines()
             if re.search(r"\bLDG(?:\.[A-Z0-9_]+)+\b", line)]
    stores = [line.strip() for line in region.splitlines()
              if re.search(r"\bSTG(?:\.[A-Z0-9_]+)+\b", line)]
    if len(loads) != 1 or "STRONG.GPU" not in loads[0]:
        raise CampaignError("%s must retain one LDG.E.STRONG.GPU, found %r" %
                            (KERNEL, loads))
    if len(stores) != 1:
        raise CampaignError("%s must retain one result store, found %r" %
                            (KERNEL, stores))
    return {"kernel": KERNEL, "load": loads[0], "store": stores[0]}


def is_one(value):
    return abs(value - 1.0) < 1.0e-9


def is_zero(value):
    return abs(value) < 1.0e-9


def instance_identity(result):
    instances = result["instances"]
    if len(instances) != EXPECTED_INSTANCES:
        return None
    active = [index for index, value in enumerate(instances) if is_one(value)]
    if len(active) != 1 or any(not (is_zero(value) or is_one(value)) for value in instances):
        return None
    if sum(instances) != 1.0:
        return None
    return active[0]


def xor_contributions(values):
    result = 0
    for value in values:
        result ^= value
    return result


def analyze(cases, ncu_results, sass):
    if len(cases) != len(ncu_results):
        raise CampaignError("probe emitted %d cases but NCU retained %d launches" %
                            (len(cases), len(ncu_results)))
    for case, result in zip(cases, ncu_results):
        if not is_one(result["aggregate"]):
            raise CampaignError("case %d issued %s LTS read requests instead of one" %
                                (case["case_id"], result["aggregate"]))
        case["ncu_id"] = result["ncu_id"]
        case["lts_instance"] = instance_identity(result)

    identities = [case["lts_instance"] for case in cases]
    identity_observable = all(identity is not None for identity in identities)
    if identity_observable:
        identity_reason = "%d one-hot LTS values were exported for every launch" % \
                          EXPECTED_INSTANCES
    elif all(not result["instances"] for result in ncu_results):
        identity_reason = "NCU exported only the aggregate metric, not LTS instance values"
    else:
        lengths = sorted({len(result["instances"]) for result in ncu_results})
        identity_reason = ("the exported instance vectors were not 36-entry one-hot values "
                           "(lengths %s)" % lengths)

    bases = {}
    for case in cases:
        base = bases.setdefault(case["base_id"], {"split": case["split"], "rows": []})
        if base["split"] != case["split"]:
            raise CampaignError("base %d crosses training and held-out splits" % case["base_id"])
        base["rows"].append(case)
    anchors = {}
    for base_id, base in bases.items():
        rows = [case for case in base["rows"] if case["axis"] == "anchor"]
        if len(rows) != 1:
            raise CampaignError("base %d has %d anchor rows" % (base_id, len(rows)))
        anchors[base_id] = rows[0]
    train_bases = sorted(base_id for base_id, base in bases.items()
                         if base["split"] == "train")
    heldout_bases = sorted(base_id for base_id, base in bases.items()
                           if base["split"] == "holdout")
    if not train_bases or not heldout_bases:
        raise CampaignError("matrix must reserve both training and held-out bases")

    logical_rows = [case for case in cases if case["axis"] == "logical"]
    logical_invariant = None
    logical_mismatches = []
    candidate = {"status": "not_evaluated", "training_bases": train_bases,
                 "heldout_bases": heldout_bases, "contributions": {},
                 "heldout_cases": 0, "heldout_mismatches": []}
    predictions = {}

    if identity_observable:
        logical_mismatches = [case["case_id"] for case in logical_rows
                              if case["lts_instance"] !=
                              anchors[case["base_id"]]["lts_instance"]]
        logical_invariant = not logical_mismatches

        training_rows = {base_id: {case["mask"]: case for case in bases[base_id]["rows"]
                                   if case["axis"] == "physical" and case["mask"] > 0 and
                                   case["mask"] & (case["mask"] - 1) == 0}
                         for base_id in train_bases}
        common_masks = set.intersection(*(set(rows) for rows in training_rows.values()))
        inconsistent = {}
        contributions = {}
        for mask in sorted(common_masks):
            deltas = {anchors[base_id]["lts_instance"] ^
                      training_rows[base_id][mask]["lts_instance"]
                      for base_id in train_bases}
            if len(deltas) == 1:
                contributions[mask.bit_length() - 1] = next(iter(deltas))
            else:
                inconsistent[mask.bit_length() - 1] = sorted(deltas)
        candidate["contributions"] = {str(bit): delta
                                      for bit, delta in sorted(contributions.items())}
        if inconsistent:
            candidate["status"] = "rejected_on_training_bases"
            candidate["inconsistent_deltas"] = {str(bit): deltas
                                                 for bit, deltas in inconsistent.items()}
        elif not contributions:
            candidate["status"] = "no_single_bit_training_rows"
        else:
            heldout_rows = [case for case in cases
                            if case["split"] == "holdout" and case["axis"] == "physical"]
            mismatches = []
            for case in heldout_rows:
                bits = [bit for bit in range(case["mask"].bit_length())
                        if case["mask"] & (1 << bit)]
                if any(bit not in contributions for bit in bits):
                    raise CampaignError("held-out mask 0x%x uses an untrained bit" % case["mask"])
                predicted = anchors[case["base_id"]]["lts_instance"] ^ \
                            xor_contributions(contributions[bit] for bit in bits)
                predictions[case["case_id"]] = predicted
                if predicted != case["lts_instance"]:
                    mismatches.append({"case_id": case["case_id"], "base_id": case["base_id"],
                                       "mask": case["mask"], "predicted": predicted,
                                       "observed": case["lts_instance"]})
            candidate["heldout_cases"] = len(heldout_rows)
            candidate["heldout_mismatches"] = mismatches
            candidate["status"] = ("passes_held_out_relative_only" if not mismatches
                                   else "rejected_on_held_out_bases")

    if not identity_observable:
        eligibility_reason = identity_reason
    elif logical_invariant is False:
        eligibility_reason = ("LTS identity changes across aliases of one backing line, while "
                              "producer-v3 does not retain the virtual mapping base")
    elif candidate["status"] == "passes_held_out_relative_only":
        eligibility_reason = ("the candidate is relative to a measured page anchor; the trace "
                              "does not contain the physical page base or its absolute LTS identity")
    else:
        eligibility_reason = "no exact relative selector predicted the reserved physical bases"

    report = {
        "schema_version": 1,
        "metric": METRIC,
        "kernel": KERNEL,
        "cases": len(cases),
        "sass": sass,
        "request_invariant": "one aggregate LTS read request per launch",
        "instance_identity": {"observable": identity_observable,
                              "reason": identity_reason,
                              "expected_instances": EXPECTED_INSTANCES},
        "logical_alias": {"invariant": logical_invariant,
                          "cases": len(logical_rows),
                          "mismatches": logical_mismatches},
        "relative_xor_candidate": candidate,
        "simulator_change": {"eligible": False, "reason": eligibility_reason},
    }
    return report, predictions


def write_normalized(path, cases, predictions):
    fields = ["case_id", "split", "base_id", "backing_id", "anchor_line", "axis",
              "mask", "backing_line", "virtual_line", "virtual_address", "mapping_bytes",
              "ncu_id", "lts_instance", "relative_xor_prediction"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for case in cases:
            row = dict(case)
            row["virtual_address"] = "0x%x" % case["virtual_address"]
            row["relative_xor_prediction"] = predictions.get(case["case_id"], "")
            writer.writerow({field: row.get(field, "") for field in fields})


def write_markdown(path, report):
    identity = report["instance_identity"]
    logical = report["logical_alias"]
    candidate = report["relative_xor_candidate"]
    eligibility = report["simulator_change"]
    lines = [
        "# RTX 4090 L2 identity matrix",
        "",
        "- Cases: `%d`; each retained launch issued one aggregate LTS read request." %
        report["cases"],
        "- Instance identity: `%s` - %s." %
        ("observable" if identity["observable"] else "not observable", identity["reason"]),
        "- Logical aliases: `%s` across %d cases." %
        ("invariant" if logical["invariant"] is True else
         "not invariant" if logical["invariant"] is False else "not evaluated",
         logical["cases"]),
        "- Relative XOR candidate: `%s`; held-out cases `%d`, mismatches `%d`." %
        (candidate["status"], candidate["heldout_cases"],
         len(candidate["heldout_mismatches"])),
        "- Simulator mapping change eligible: `no` - %s." % eligibility["reason"],
        "",
        "The candidate uses only controlled microbenchmark rows. No application result is an input.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def analyze_files(probe, ncu, sass_path, output):
    sass = sass_check(sass_path)
    cases = read_probe_cases(probe)
    results = read_ncu_results(ncu)
    require_instance_vectors(results)
    report, predictions = analyze(cases, results, sass)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "analysis.json", report)
    write_markdown(output / "analysis.md", report)
    write_normalized(output / "cases.csv", cases, predictions)
    return report


def output_of(command, environment=None):
    completed = subprocess.run(command, check=False, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, text=True, env=environment)
    if completed.returncode != 0:
        raise CampaignError("%s failed: %s" %
                            (" ".join(command), completed.stderr.strip()))
    return completed.stdout.strip()


def validate_target(device, environment):
    query = ["nvidia-smi", "--id=%d" % device,
             "--query-gpu=name,compute_cap,driver_version", "--format=csv,noheader"]
    fields = [field.strip() for field in output_of(query, environment).split(",")]
    if len(fields) != 3 or fields[0] != "NVIDIA GeForce RTX 4090" or fields[1] != "8.9":
        raise CampaignError("device %d is %r, expected NVIDIA GeForce RTX 4090 cc 8.9" %
                            (device, fields))
    return {"device": device, "gpu": fields[0], "compute_capability": fields[1],
            "driver": fields[2]}


def build_ncu_command(ncu, raw, report_base, binary, launch_count=None):
    command = [str(ncu), "--target-processes", "all", "--kernel-name",
               "regex:^%s$" % KERNEL, "--kernel-name-base", "demangled"]
    if launch_count is not None:
        command.extend(["--launch-count", str(launch_count)])
    command.extend(["--cache-control", "none", "--clock-control", "none",
                    "--metrics", METRIC, "--page", "raw", "--csv",
                    "--print-units", "base", "--print-metric-instances", "values",
                    "--force-overwrite", "--export", str(report_base),
                    "--log-file", str(raw), str(binary)])
    return command


def run_ncu(command, stdout_path, stderr_path, environment):
    began = time.monotonic()
    with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
        completed = subprocess.run(command, check=False, stdout=stdout, stderr=stderr,
                                   env=environment)
    return completed.returncode, time.monotonic() - began


def run_campaign(arguments):
    binary = arguments.binary.resolve()
    sass = arguments.sass.resolve()
    ncu = arguments.ncu.resolve()
    for path in (binary, sass, ncu):
        if not path.is_file():
            raise CampaignError("required input is absent: %s" % path)
    if not os.access(binary, os.X_OK) or not os.access(ncu, os.X_OK):
        raise CampaignError("probe and NCU must be executable")
    sass_result = sass_check(sass)
    if arguments.output.exists():
        raise CampaignError("output directory already exists: %s" % arguments.output)

    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = str(arguments.device)
    target = validate_target(arguments.device, environment)
    ncu_version = output_of([str(ncu), "--version"], environment)
    arguments.output.mkdir(parents=True)
    copied_binary = arguments.output / "l2-mapping-identity-probe"
    copied_sass = arguments.output / "l2-mapping-identity-probe.sass"
    shutil.copy2(binary, copied_binary)
    shutil.copy2(sass, copied_sass)
    repository = Path(__file__).resolve().parent.parent
    shutil.copy2(repository / "microbench" / "l2_mapping_identity_probe.cu",
                 arguments.output / "l2_mapping_identity_probe.cu")
    shutil.copy2(Path(__file__).resolve(), arguments.output / "l2-mapping-campaign.py")
    write_json(arguments.output / "sass-check.json", sass_result)

    preflight_dir = arguments.output / "preflight"
    preflight_dir.mkdir()
    preflight_raw = preflight_dir / "ncu-raw.csv"
    preflight_report = preflight_dir / "l2-mapping-identity"
    preflight_stdout = preflight_dir / "probe.csv"
    preflight_stderr = preflight_dir / "ncu.stderr"
    preflight_command = build_ncu_command(
        ncu, preflight_raw, preflight_report, copied_binary, launch_count=1)
    preflight_exit, preflight_seconds = run_ncu(
        preflight_command, preflight_stdout, preflight_stderr, environment)
    campaign = {"schema_version": 1, "target": target, "ncu_version": ncu_version,
                "preflight": {"command": preflight_command,
                              "exit_code": preflight_exit,
                              "wall_seconds": preflight_seconds}}
    write_json(arguments.output / "campaign.json", campaign)
    reject_fatal_ncu_output([preflight_raw, preflight_stdout, preflight_stderr])
    if preflight_exit != 0:
        raise CampaignError("NCU preflight returned %d; see %s" %
                            (preflight_exit, preflight_stderr))
    require_preflight_result(read_ncu_results(preflight_raw))

    raw = arguments.output / "ncu-raw.csv"
    report_base = arguments.output / "l2-mapping-identity"
    command = build_ncu_command(ncu, raw, report_base, copied_binary)
    probe_stdout = arguments.output / "probe.csv"
    profiler_stderr = arguments.output / "ncu.stderr"
    exit_code, wall_seconds = run_ncu(command, probe_stdout, profiler_stderr, environment)
    campaign["command"] = command
    campaign["exit_code"] = exit_code
    campaign["wall_seconds"] = wall_seconds
    write_json(arguments.output / "campaign.json", campaign)
    reject_fatal_ncu_output([raw, probe_stdout, profiler_stderr])
    if exit_code != 0:
        raise CampaignError("NCU returned %d; see %s" %
                            (exit_code, profiler_stderr))
    return analyze_files(probe_stdout, raw, copied_sass, arguments.output)


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    commands = result.add_subparsers(dest="action", required=True)
    analyze_command = commands.add_parser("analyze")
    analyze_command.add_argument("--probe", type=Path, required=True)
    analyze_command.add_argument("--ncu", type=Path, required=True)
    analyze_command.add_argument("--sass", type=Path, required=True)
    analyze_command.add_argument("--output", type=Path, required=True)
    run_command = commands.add_parser("run")
    run_command.add_argument("--binary", type=Path, required=True)
    run_command.add_argument("--sass", type=Path, required=True)
    run_command.add_argument("--ncu", type=Path,
                             default=Path(shutil.which("ncu") or "/usr/local/cuda/bin/ncu"))
    run_command.add_argument("--device", type=int, default=0)
    run_command.add_argument("--output", type=Path, required=True)
    return result


def main(argv):
    arguments = parser().parse_args(argv[1:])
    try:
        if arguments.action == "analyze":
            report = analyze_files(arguments.probe, arguments.ncu, arguments.sass,
                                   arguments.output)
        else:
            report = run_campaign(arguments)
        sys.stdout.write(json.dumps(report, sort_keys=True) + "\n")
        return 0
    except (CampaignError, OSError) as problem:
        sys.stderr.write("l2-mapping-campaign: %s\n" % problem)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
