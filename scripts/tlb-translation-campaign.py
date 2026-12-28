#!/usr/bin/env python3
"""Run and analyze the target-specific VMM translation reach probe."""

import argparse
import csv
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import time


KERNEL = "chase"
KERNEL_FUNCTION_RE = re.compile(r"^\s*Function\s*:\s*[^\n]*" +
                                re.escape(KERNEL) + r"[^\n]*$", re.MULTILINE)
SCHEMA_VERSION = 3
POINT_COUNTS = (1, 2, 4, 8, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24,
                32, 64, 128, 256, 512, 1024, 2048)
TARGET_PROFILES = {
    "sm_89": {"sku": "rtx4090", "compute_capability": 89,
              "gpu_prefix": "NVIDIA GeForce RTX 4090", "sm_count": 128},
    "sm_80": {"sku": "a800", "compute_capability": 80,
              "gpu_prefix": "NVIDIA A800", "sm_count": 108},
}


class CampaignError(RuntimeError):
    pass


def write_json(path, value):
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")


def sass_image(text, architecture):
    markers = list(re.finditer(r"^\s*arch\s*=\s*(\S+)\s*$", text,
                               re.MULTILINE))
    if not markers:
        return text
    for index, marker in enumerate(markers):
        if marker.group(1) != architecture:
            continue
        end = markers[index + 1].start() if index + 1 < len(markers) else len(text)
        image = text[marker.end():end]
        if KERNEL_FUNCTION_RE.search(image):
            return image
    raise CampaignError("retained SASS has no executable %s image" % architecture)


def check_sass(path, architecture="sm_89"):
    text = sass_image(path.read_text(encoding="utf-8"), architecture)
    marker = KERNEL_FUNCTION_RE.search(text)
    if marker is None:
        raise CampaignError("retained SASS has no %s function" % KERNEL)
    following = re.search(r"^\s*Function\s*:", text[marker.end():], re.MULTILINE)
    end = marker.end() + following.start() if following else len(text)
    body = text[marker.end():end]
    instructions = [line.strip() for line in body.splitlines() if line.strip()]
    loads = [line for line in instructions if re.search(r"\bLDG(?:\.|\s)", line)]
    clocks = [line for line in instructions if "SR_CLOCK" in line]
    if not loads:
        raise CampaignError("%s has no retained .cg load" % KERNEL)
    if len(clocks) != 2:
        raise CampaignError("%s must retain two clock reads" % KERNEL)
    if any(re.match(r"(?:LDL|STL)(?:\.|\s)", line) for line in instructions):
        raise CampaignError("%s SASS contains local-memory spill traffic" % KERNEL)
    return {"kernel": KERNEL, "architecture": architecture,
            "cg_loads": len(loads), "clock_reads": len(clocks),
            "instruction_lines": len(instructions)}


def parse_metadata(line):
    if not line.startswith("# "):
        raise CampaignError("probe output has no metadata line")
    fields = {}
    for item in line[2:].split():
        if "=" not in item:
            raise CampaignError("probe metadata is malformed")
        name, value = item.split("=", 1)
        try:
            fields[name] = int(value, 0)
        except ValueError as problem:
            raise CampaignError("probe metadata field %s is not numeric" % name) from problem
    required = {"schema", "seed", "compute_capability", "sm_count"}
    if not required.issubset(fields) or fields["schema"] != SCHEMA_VERSION:
        raise CampaignError("probe metadata is incomplete or has an unknown schema")
    return fields


def parse_output(text):
    lines = text.splitlines()
    metadata_line = next((line for line in lines if line.startswith("# schema=")), None)
    if metadata_line is None:
        raise CampaignError("probe output has no schema metadata")
    metadata = parse_metadata(metadata_line)
    mapping_line = next((line for line in lines
                         if line.startswith("minimum_mapping_bytes=")), None)
    if mapping_line is None:
        raise CampaignError("probe output has no allocation-granularity line")
    mapping = {}
    for item in mapping_line.split():
        name, value = item.split("=", 1)
        mapping[name] = int(value, 0)
    if set(mapping) != {"minimum_mapping_bytes", "recommended_mapping_bytes"}:
        raise CampaignError("probe allocation-granularity line is malformed")
    try:
        header = lines.index("points,dense_cycles,sparse_cycles,delta_cycles")
    except ValueError as problem:
        raise CampaignError("probe output has no timing CSV header") from problem
    rows = []
    for row in csv.DictReader(lines[header:]):
        if None in row or any(value is None or value == "" for value in row.values()):
            raise CampaignError("probe timing row is incomplete")
        try:
            parsed = {name: float(value) if name != "points" else int(value, 0)
                      for name, value in row.items()}
        except ValueError as problem:
            raise CampaignError("probe timing row is malformed") from problem
        rows.append(parsed)
    if [row["points"] for row in rows] != list(POINT_COUNTS):
        raise CampaignError("probe timing points do not match the predeclared matrix")
    return {"metadata": metadata, "mapping": mapping, "rows": rows}


def validate_target(device, environment, architecture, sku=None):
    if architecture not in TARGET_PROFILES:
        raise CampaignError("unsupported probe architecture: %s" % architecture)
    profile = TARGET_PROFILES[architecture]
    expected_sku = sku or profile["sku"]
    if expected_sku != profile["sku"]:
        raise CampaignError("SKU %s is not compatible with %s" %
                            (expected_sku, architecture))
    output = subprocess.run(
        ["nvidia-smi", "--id=%d" % device,
         "--query-gpu=name,compute_cap,driver_version", "--format=csv,noheader"],
        check=False, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        env=environment)
    if output.returncode != 0:
        raise CampaignError("nvidia-smi failed: %s" % output.stderr.strip())
    fields = [field.strip() for field in output.stdout.strip().split(",")]
    if len(fields) != 3 or not fields[0].startswith(profile["gpu_prefix"]):
        raise CampaignError("device %d is %r, expected %s" %
                            (device, fields, profile["gpu_prefix"]))
    try:
        capability = int(float(fields[1]) * 10)
    except ValueError as problem:
        raise CampaignError("device compute capability is malformed: %r" % fields) from problem
    if capability != profile["compute_capability"]:
        raise CampaignError("device %d reports compute capability %s, expected %s" %
                            (device, fields[1], profile["compute_capability"]))
    return {"sku": expected_sku, "architecture": architecture, "device": device,
            "gpu": fields[0], "compute_capability": fields[1],
            "driver": fields[2], "expected_sm_count": profile["sm_count"]}


def summarize(samples, architecture, target):
    if not samples:
        raise CampaignError("translation campaign has no samples")
    expected = TARGET_PROFILES[architecture]
    metadata = [sample["metadata"] for sample in samples]
    if any(item["compute_capability"] != expected["compute_capability"] or
           item["sm_count"] != expected["sm_count"] for item in metadata):
        raise CampaignError("translation samples disagree with target identity")
    mapping_keys = {tuple(sorted(sample["mapping"].items())) for sample in samples}
    if len(mapping_keys) != 1:
        raise CampaignError("allocation granularity changed across repetitions")
    rows = []
    for index, points in enumerate(POINT_COUNTS):
        deltas = [sample["rows"][index]["delta_cycles"] for sample in samples]
        dense = [sample["rows"][index]["dense_cycles"] for sample in samples]
        sparse = [sample["rows"][index]["sparse_cycles"] for sample in samples]
        rows.append({"points": points, "dense_median": statistics.median(dense),
                     "sparse_median": statistics.median(sparse),
                     "delta_median": statistics.median(deltas),
                     "delta_min": min(deltas), "delta_max": max(deltas),
                     "all_positive": all(delta > 0 for delta in deltas),
                     "all_non_positive": all(delta <= 0 for delta in deltas)})
    transitions = [row["points"] for row in rows if row["all_positive"] and
                   all(previous["all_non_positive"] for previous in rows
                       if previous["points"] < row["points"])]
    positive_runs = []
    began = None
    selected = []
    for row in rows:
        if row["all_positive"]:
            if began is None:
                began = row["points"]
            selected.append(row["points"])
            continue
        if selected:
            positive_runs.append({"start": began, "end": selected[-1],
                                  "points": list(selected)})
        began = None
        selected = []
    if selected:
        positive_runs.append({"start": began, "end": selected[-1],
                              "points": list(selected)})
    first_positive_run = positive_runs[0]["start"] if positive_runs else None
    return {"schema_version": 1, "target": target, "architecture": architecture,
            "repetitions": len(samples),
            "seeds": sorted({item["seed"] for item in metadata}),
            "mapping": samples[0]["mapping"],
            "rows": rows,
            "positive_transition_candidates": transitions,
            "stable_positive_runs": positive_runs,
            "reach_evidence": {
                "page_bytes": samples[0]["mapping"]["minimum_mapping_bytes"],
                "first_stable_positive_run": first_positive_run,
                "scope": "translation regime boundary; unit, replacement and latency unresolved",
            },
            "analyzer_change": {"applied": False,
                                "reason": "the analyzer reports evidence and never edits simulator configuration"}}


def write_markdown(path, report):
    lines = ["# %s translation reach campaign" % report["target"]["sku"], "",
             "- Architecture: `%s`; compute capability: `%s`; SMs: `%s`." %
             (report["architecture"], report["target"]["compute_capability"],
              report["target"]["expected_sm_count"]),
             "- Repetitions: `%d`; minimum mapping: `%d` bytes; recommended: `%d` bytes." %
             (report["repetitions"], report["mapping"]["minimum_mapping_bytes"],
              report["mapping"]["recommended_mapping_bytes"]),
             "- Seeds: `%s`." %
             ", ".join("0x%x" % seed for seed in report["seeds"]),
             "- Positive transition candidates: `%s`." %
             (", ".join(str(value) for value in report["positive_transition_candidates"])
              or "none"),
             "- Stable all-positive runs: `%s`." %
             (", ".join("%s..%s" % (run["start"], run["end"])
                       for run in report["stable_positive_runs"]) or "none"),
             "- Simulator timing model changed: `no`.", "",
             "| Points | Dense median | Sparse median | Delta median | Delta range |",
             "|---:|---:|---:|---:|---:|"]
    for row in report["rows"]:
        lines.append("| %d | %.3f | %.3f | %.3f | %.3f .. %.3f |" %
                     (row["points"], row["dense_median"], row["sparse_median"],
                      row["delta_median"], row["delta_min"], row["delta_max"]))
    lines.extend(["", "The VMM alias path holds the physical line sequence fixed. Stable"
                  " positive deltas identify a target-specific translation regime boundary."
                  " This campaign alone does not identify the owning TLB unit, exact"
                  " replacement policy, or page-walk latency."])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def analyze_campaign(campaign_path, sass_path, output, architecture_override=None):
    campaign = json.loads(campaign_path.read_text(encoding="utf-8"))
    if campaign.get("schema_version") != SCHEMA_VERSION:
        raise CampaignError("campaign has an unknown schema version")
    target = campaign.get("target", {})
    manifest_architecture = target.get("architecture")
    if architecture_override is not None and manifest_architecture is not None and \
            architecture_override != manifest_architecture:
        raise CampaignError("analysis architecture %s disagrees with campaign target %s" %
                            (architecture_override, manifest_architecture))
    architecture = architecture_override or manifest_architecture or "sm_89"
    if architecture not in TARGET_PROFILES:
        raise CampaignError("campaign has unsupported architecture: %s" % architecture)
    runs = campaign.get("runs")
    if not isinstance(runs, list) or not runs:
        raise CampaignError("campaign has no recorded runs")
    samples = []
    root = campaign_path.parent
    for index, run in enumerate(runs):
        if run.get("exit_code") != 0 or run.get("stderr_bytes", 0) != 0:
            raise CampaignError("campaign run %d is not clean" % index)
        sample = parse_output((root / ("run-%d.txt" % index)).read_text(
            encoding="utf-8"))
        if "seed" in run and sample["metadata"]["seed"] != run["seed"]:
            raise CampaignError("campaign run %d reports the wrong seed" % index)
        samples.append(sample)
    target = dict(target)
    target.setdefault("sku", TARGET_PROFILES[architecture]["sku"])
    target.setdefault("expected_sm_count", TARGET_PROFILES[architecture]["sm_count"])
    report = summarize(samples, architecture, target)
    report["sass"] = check_sass(sass_path, architecture)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "analysis.json", report)
    write_markdown(output / "analysis.md", report)
    return report


def run_campaign(arguments):
    if arguments.output.exists():
        raise CampaignError("output already exists: %s" % arguments.output)
    binary = arguments.binary.resolve()
    sass = arguments.sass.resolve()
    for path in (binary, sass):
        if not path.is_file():
            raise CampaignError("required input is absent: %s" % path)
    if not os.access(binary, os.X_OK):
        raise CampaignError("translation probe is not executable")
    sass_result = check_sass(sass, arguments.architecture)
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = str(arguments.device)
    target = validate_target(arguments.device, environment, arguments.architecture,
                             arguments.sku)
    seeds = []
    for value in arguments.seeds.split(","):
        seed = int(value.strip(), 0)
        if seed < 0 or seed > 0xFFFFFFFF:
            raise CampaignError("translation seed is outside uint32")
        if seed not in seeds:
            seeds.append(seed)
    if not seeds:
        raise CampaignError("--seeds must name at least one seed")
    target["seeds"] = seeds
    arguments.output.mkdir(parents=True)
    shutil.copy2(binary, arguments.output / "tlb-alias-probe")
    shutil.copy2(sass, arguments.output / "tlb-alias-probe.sass")
    repository = Path(__file__).resolve().parents[1]
    shutil.copy2(repository / "microbench" / "tlb_probe.cu",
                 arguments.output / "tlb_probe.cu")
    shutil.copy2(Path(__file__).resolve(),
                 arguments.output / "tlb-translation-campaign.py")
    write_json(arguments.output / "sass-check.json", sass_result)
    campaign = {"schema_version": SCHEMA_VERSION, "target": target,
                "repetitions_per_seed": arguments.repetitions,
                "seeds": seeds, "runs": []}
    index = 0
    for seed in seeds:
        for repetition in range(arguments.repetitions):
            stdout_path = arguments.output / ("run-%d.txt" % index)
            stderr_path = arguments.output / ("run-%d.stderr" % index)
            command = [str(binary), str(seed)]
            began = time.monotonic()
            with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
                completed = subprocess.run(command, check=False, stdout=stdout,
                                           stderr=stderr, env=environment)
            stderr_bytes = stderr_path.stat().st_size
            run = {"index": index, "seed": seed, "repetition": repetition,
                   "command": command, "exit_code": completed.returncode,
                   "stderr_bytes": stderr_bytes,
                   "wall_seconds": time.monotonic() - began}
            campaign["runs"].append(run)
            write_json(arguments.output / "campaign.json", campaign)
            if completed.returncode != 0 or stderr_bytes != 0:
                raise CampaignError("translation probe run %d failed or wrote stderr" % index)
            parsed = parse_output(stdout_path.read_text(encoding="utf-8"))
            if parsed["metadata"]["seed"] != seed:
                raise CampaignError("translation probe run %d reports the wrong seed" % index)
            index += 1
    return analyze_campaign(arguments.output / "campaign.json",
                            arguments.output / "tlb-alias-probe.sass",
                            arguments.output)


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    commands = result.add_subparsers(dest="action", required=True)
    analyze = commands.add_parser("analyze")
    analyze.add_argument("--campaign", type=Path, required=True)
    analyze.add_argument("--sass", type=Path, required=True)
    analyze.add_argument("--output", type=Path, required=True)
    analyze.add_argument("--architecture", choices=tuple(TARGET_PROFILES))
    run = commands.add_parser("run")
    run.add_argument("--binary", type=Path, required=True)
    run.add_argument("--sass", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--architecture", default="sm_89", choices=tuple(TARGET_PROFILES))
    run.add_argument("--sku", choices=("rtx4090", "a800"))
    run.add_argument("--device", type=int, default=0)
    run.add_argument("--repetitions", type=int, default=3)
    run.add_argument("--seeds", default="0x5eed",
                     help="comma-separated deterministic cycle-order seeds")
    return result


def main(argv):
    arguments = parser().parse_args(argv[1:])
    try:
        if arguments.action == "run":
            report = run_campaign(arguments)
        else:
            report = analyze_campaign(arguments.campaign, arguments.sass,
                                      arguments.output, arguments.architecture)
        sys.stdout.write(json.dumps(report, sort_keys=True) + "\n")
        return 0
    except (CampaignError, OSError, ValueError, json.JSONDecodeError) as problem:
        sys.stderr.write("tlb-translation-campaign: %s\n" % problem)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
