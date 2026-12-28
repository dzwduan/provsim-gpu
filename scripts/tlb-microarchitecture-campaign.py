#!/usr/bin/env python3
"""Collect discrete A800 uTLB replacement and sharing-domain evidence."""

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


POLICY_KERNEL = "tlb_policy_probe"
TOPOLOGY_KERNEL = "tlb_topology_probe"
POLICY_CASES = (
    {"id": "hit-control", "prime": 15, "refresh": "none", "target": "p0"},
    {"id": "full-p0", "prime": 16, "refresh": "none", "target": "p0"},
    {"id": "full-p1", "prime": 16, "refresh": "none", "target": "p1"},
    {"id": "full-p2", "prime": 16, "refresh": "none", "target": "p2"},
    {"id": "full-p7", "prime": 16, "refresh": "none", "target": "p7"},
    {"id": "refresh-p0-target-p0", "prime": 16, "refresh": "p0", "target": "p0"},
    {"id": "refresh-p0-target-p1", "prime": 16, "refresh": "p0", "target": "p1"},
    {"id": "refresh-p0-target-p2", "prime": 16, "refresh": "p0", "target": "p2"},
    {"id": "refresh-p7-target-p0", "prime": 16, "refresh": "p7", "target": "p0"},
    {"id": "refresh-p7-target-p7", "prime": 16, "refresh": "p7", "target": "p7"},
)
TOPOLOGY_MODES = ("self", "same-sm", "adjacent-sm")
TARGETS = {
    "sm_80": {"sku": "a800", "gpu_prefix": "NVIDIA A800",
              "compute_capability": "8.0", "sm_count": 108},
    "sm_89": {"sku": "rtx4090", "gpu_prefix": "NVIDIA GeForce RTX 4090",
              "compute_capability": "8.9", "sm_count": 128},
}


class CampaignError(RuntimeError):
    pass


def write_json(path, value):
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")


def function_body(path, architecture, symbol):
    text = path.read_text(encoding="utf-8")
    images = list(re.finditer(r"^\s*arch\s*=\s*(\S+)\s*$", text,
                              re.MULTILINE))
    candidates = []
    if images:
        for index, image in enumerate(images):
            if image.group(1) != architecture:
                continue
            end = images[index + 1].start() if index + 1 < len(images) else len(text)
            candidates.append(text[image.end():end])
    else:
        candidates.append(text)
    pattern = re.compile(r"^\s*Function\s*:\s*[^\n]*" + re.escape(symbol) +
                         r"[^\n]*$", re.MULTILINE)
    for candidate in candidates:
        found = pattern.search(candidate)
        if found is None:
            continue
        following = re.search(r"^\s*Function\s*:", candidate[found.end():],
                              re.MULTILINE)
        end = found.end() + following.start() if following else len(candidate)
        return candidate[found.end():end]
    raise CampaignError("%s SASS has no %s function" % (architecture, symbol))


def check_sass(path, architecture, symbol, expected_clocks):
    body = function_body(path, architecture, symbol)
    loads = len(re.findall(r"\bLDG(?:\.|\s)", body))
    clocks = len(re.findall(r"SR_CLOCK", body))
    warp_sync = len(re.findall(r"\bWARPSYNC\b", body))
    spills = len(re.findall(r"^\s*/\*[0-9a-f]+\*/\s+(?:LDL|STL)(?:\.|\s)",
                            body, re.MULTILINE | re.IGNORECASE))
    blockers = []
    if loads == 0:
        blockers.append("no retained dependent global load")
    if clocks != expected_clocks:
        blockers.append("clock read count is %d, expected %d" %
                        (clocks, expected_clocks))
    if warp_sync == 0:
        blockers.append("no retained warp completion barrier")
    if spills:
        blockers.append("local-memory spills are present")
    return {"kernel": symbol, "architecture": architecture, "loads": loads,
            "clock_reads": clocks, "warp_sync": warp_sync, "spills": spills,
            "eligible": not blockers, "blockers": blockers}


def parse_policy(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    metadata_line = next((line for line in lines if line.startswith("# schema=")), None)
    if metadata_line is None:
        raise CampaignError("policy output has no metadata: %s" % path)
    metadata = {}
    for item in metadata_line[2:].split():
        name, value = item.split("=", 1)
        metadata[name] = value if name in ("refresh", "target") else int(value, 0)
    try:
        first = lines.index("sample,cycles")
    except ValueError as problem:
        raise CampaignError("policy output has no sample rows: %s" % path) from problem
    samples = [int(row["cycles"], 0) for row in csv.DictReader(lines[first:])]
    if metadata.get("schema") != 1 or len(samples) != metadata.get("trials"):
        raise CampaignError("policy output is incomplete: %s" % path)
    return {"metadata": metadata, "samples": samples}


def parse_topology(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    metadata_line = next((line for line in lines if line.startswith("# schema=")), None)
    if metadata_line is None:
        raise CampaignError("topology output has no metadata: %s" % path)
    metadata = {}
    for item in metadata_line[2:].split():
        name, value = item.split("=", 1)
        metadata[name] = value if name == "mode" else int(value, 0)
    try:
        first = lines.index("sm_id,cold,warm,delta")
    except ValueError as problem:
        raise CampaignError("topology output has no per-SM rows: %s" % path) from problem
    rows = [{name: int(value, 0) for name, value in row.items()}
            for row in csv.DictReader(lines[first:])]
    if metadata.get("schema") != 1 or metadata.get("placement_eligible") != 1 or \
            len(rows) != metadata.get("samples"):
        raise CampaignError("topology output is incomplete or ineligible: %s" % path)
    return {"metadata": metadata, "rows": rows}


def percentile(values, numerator, denominator=10):
    held = sorted(values)
    return held[(len(held) * numerator) // denominator]


def classify(samples, hit_upper, miss_lower):
    p10 = percentile(samples, 1)
    p90 = percentile(samples, 9)
    if p90 < miss_lower:
        return "hit"
    if p10 > hit_upper:
        return "miss"
    return "unclassified"


def analyze(campaign_path, policy_sass, topology_sass, output):
    campaign = json.loads(campaign_path.read_text(encoding="utf-8"))
    if campaign.get("schema_version") != 1 or \
            campaign.get("policy_cases") != list(POLICY_CASES) or \
            campaign.get("topology_modes") != list(TOPOLOGY_MODES):
        raise CampaignError("campaign does not contain the declared matrix")
    architecture = campaign["target"]["architecture"]
    expected = TARGETS[architecture]
    expected_capability = int(float(expected["compute_capability"]) * 10)
    expected_sm_count = expected["sm_count"]
    expected_mapping_bytes = 2 * 1024 * 1024
    root = campaign_path.parent
    policy = []
    for case in POLICY_CASES:
        samples = []
        for repetition in range(campaign["repetitions"]):
            measured = parse_policy(
                root / "policy" / case["id"] / ("repetition-%d.txt" % repetition))
            metadata = measured["metadata"]
            if metadata["prime_pages"] != case["prime"] or \
                    metadata["refresh"] != case["refresh"] or \
                    metadata["target"] != case["target"]:
                raise CampaignError("policy output disagrees with case %s" % case["id"])
            if metadata["compute_capability"] != expected_capability or \
                    metadata["sm_count"] != expected_sm_count or \
                    metadata["mapping_bytes"] != expected_mapping_bytes:
                raise CampaignError("policy output target identity disagrees with campaign")
            samples.extend(measured["samples"])
        policy.append(dict(case, samples=samples))

    hit_control = next(item for item in policy if item["id"] == "hit-control")
    miss_control = next(item for item in policy if item["id"] == "full-p0")
    hit_upper = percentile(hit_control["samples"], 9)
    miss_lower = percentile(miss_control["samples"], 1)
    controls_separate = hit_upper < miss_lower
    policy_rows = []
    for item in policy:
        policy_rows.append({"id": item["id"], "prime": item["prime"],
                            "refresh": item["refresh"], "target": item["target"],
                            "p10": percentile(item["samples"], 1),
                            "median": percentile(item["samples"], 5),
                            "p90": percentile(item["samples"], 9),
                            "classification": (classify(item["samples"], hit_upper,
                                                        miss_lower)
                                               if controls_separate else "unclassified")})
    classes = {row["id"]: row["classification"] for row in policy_rows}
    fifo_rejected = (classes["full-p0"] == "miss" and
                     classes["refresh-p0-target-p0"] == "hit")
    victim_shift = (classes["refresh-p0-target-p1"] == "miss" and
                    classes["refresh-p0-target-p2"] == "hit" and
                    classes["full-p1"] == "hit" and
                    classes["full-p2"] == "hit")
    non_refreshed_oldest = (classes["full-p7"] == "hit" and
                            classes["refresh-p7-target-p0"] == "miss" and
                            classes["refresh-p7-target-p7"] == "hit")

    topology_rows = []
    topology_samples = {}
    for mode in TOPOLOGY_MODES:
        deltas = []
        for repetition in range(campaign["repetitions"]):
            measured = parse_topology(
                root / "topology" / mode / ("repetition-%d.txt" % repetition))
            if measured["metadata"]["mode"] != mode:
                raise CampaignError("topology output disagrees with mode %s" % mode)
            if measured["metadata"]["compute_capability"] != expected_capability or \
                    measured["metadata"]["sm_count"] != expected_sm_count or \
                    measured["metadata"]["mapping_bytes"] != expected_mapping_bytes or \
                    measured["metadata"].get("faults") != 0:
                raise CampaignError("topology output identity or fault state is invalid")
            deltas.extend(row["delta"] for row in measured["rows"])
        topology_samples[mode] = deltas
        topology_rows.append({"mode": mode, "minimum": min(deltas),
                              "p10": percentile(deltas, 1),
                              "median": percentile(deltas, 5),
                              "p90": percentile(deltas, 9),
                              "maximum": max(deltas), "samples": len(deltas)})
    same_sm = topology_samples["same-sm"]
    adjacent = topology_samples["adjacent-sm"]
    same_sm_inherits = max(same_sm) < 0
    same_p90 = percentile(same_sm, 9)
    adjacent_p10 = percentile(adjacent, 1)
    adjacent_p90 = percentile(adjacent, 9)
    adjacent_separate = (same_sm_inherits and same_p90 < adjacent_p10 and
                         adjacent_p10 <= 0 <= adjacent_p90)

    report = {
        "schema_version": 1,
        "target": campaign["target"],
        "repetitions": campaign["repetitions"],
        "page_bytes": expected_mapping_bytes,
        "sass": {
            "policy": check_sass(policy_sass, architecture, POLICY_KERNEL, 2),
            "topology": check_sass(topology_sass, architecture, TOPOLOGY_KERNEL, 4),
        },
        "policy": {"controls_separate": controls_separate,
                   "hit_control_p90": hit_upper,
                   "miss_control_p10": miss_lower,
                   "rows": policy_rows,
                   "fifo_rejected": fifo_rejected,
                   "refresh_moves_victim": victim_shift,
                   "non_refreshed_oldest_evicted": non_refreshed_oldest,
                   "conclusion": ("recency-sensitive; exact replacement remains open"
                                  if fifo_rejected and victim_shift and
                                  non_refreshed_oldest else "unresolved")},
        "topology": {"rows": topology_rows,
                     "same_sm_inherits": same_sm_inherits,
                     "adjacent_sm_separate": adjacent_separate,
                     "same_sm_p90": same_p90,
                     "adjacent_sm_p10": adjacent_p10,
                     "adjacent_sm_p90": adjacent_p90,
                     "scope": ("consecutive physical SM ids only; TPC/GPC identity is not inferred"
                               )},
        "qualified_structure": {
            "page_class": "2mib",
            "near_entries": 16,
            "scope": "per_sm",
            "replacement_evidence": "recency-sensitive; exact policy unresolved",
            "downstream_timing": "unresolved",
        },
        "analyzer_change": {"applied": False,
                            "reason": "the analyzer reports evidence and never edits simulator configuration"},
    }
    blockers = []
    if not report["sass"]["policy"]["eligible"]:
        blockers.extend(report["sass"]["policy"]["blockers"])
    if not report["sass"]["topology"]["eligible"]:
        blockers.extend(report["sass"]["topology"]["blockers"])
    if not controls_separate:
        blockers.append("policy hit/miss controls overlap")
    if report["policy"]["conclusion"] == "unresolved":
        blockers.append("replacement counterexamples do not agree")
    if not same_sm_inherits or not adjacent_separate:
        blockers.append("sharing-domain delta distributions are not separated")
    report["evidence"] = {"eligible": not blockers, "blockers": blockers}
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "analysis.json", report)
    write_markdown(output / "analysis.md", report)
    return report


def write_markdown(path, report):
    policy = report["policy"]
    topology = report["topology"]
    lines = ["# %s uTLB microarchitecture campaign" % report["target"]["sku"], "",
             "Evidence eligibility: `%s`." %
             ("pass" if report["evidence"]["eligible"] else "fail"), "",
             "Policy controls: hit p90 `%d`, miss p10 `%d`." %
             (policy["hit_control_p90"], policy["miss_control_p10"]), "",
             "Replacement conclusion: `%s`; FIFO rejected: `%s`." %
             (policy["conclusion"], policy["fifo_rejected"]), "",
             "| Policy case | Refresh | Target | p10 | Median | p90 | Class |",
             "|---|---|---|---:|---:|---:|---|"]
    for row in policy["rows"]:
        lines.append("| %s | %s | %s | %d | %d | %d | %s |" %
                     (row["id"], row["refresh"], row["target"], row["p10"],
                      row["median"], row["p90"], row["classification"]))
    lines.extend(["", "| Topology mode | Samples | Min | p10 | Median | p90 | Max |",
                  "|---|---:|---:|---:|---:|---:|---:|"])
    for row in topology["rows"]:
        lines.append("| %s | %d | %d | %d | %d | %d | %d |" %
                     (row["mode"], row["samples"], row["minimum"], row["p10"],
                      row["median"], row["p90"], row["maximum"]))
    lines.extend(["", "Same-SM prime inherited: `%s`; consecutive-SM state separate: `%s`." %
                  (topology["same_sm_inherits"],
                   topology["adjacent_sm_separate"]), "",
                  topology["scope"] + ".", "",
                  "The qualified structure is a 16-entry near cache for explicitly mapped"
                  " 2 MiB pages with per-SM sharing. Exact replacement, latency, page walk and"
                  " GPC mapping remain unresolved. This analyzer does not edit the simulator."])
    if report["evidence"]["blockers"]:
        lines.extend(["", "## Blockers", ""] +
                     ["- %s" % item for item in report["evidence"]["blockers"]])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def validate_target(device, environment, architecture, sku=None):
    profile = TARGETS[architecture]
    selected_sku = sku or profile["sku"]
    if selected_sku != profile["sku"]:
        raise CampaignError("SKU %s is not compatible with %s" %
                            (selected_sku, architecture))
    completed = subprocess.run(
        ["nvidia-smi", "--id=%d" % device,
         "--query-gpu=name,compute_cap,driver_version", "--format=csv,noheader"],
        check=False, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        env=environment)
    if completed.returncode != 0:
        raise CampaignError("nvidia-smi failed: %s" % completed.stderr.strip())
    fields = [field.strip() for field in completed.stdout.strip().split(",")]
    if len(fields) != 3 or not fields[0].startswith(profile["gpu_prefix"]) or \
            fields[1] != profile["compute_capability"]:
        raise CampaignError("device identity is %r, expected %s %s" %
                            (fields, profile["gpu_prefix"],
                             profile["compute_capability"]))
    return {"sku": selected_sku, "architecture": architecture,
            "gpu": fields[0], "compute_capability": fields[1],
            "driver": fields[2], "sm_count": profile["sm_count"],
            "device": device}


def run_one(command, stdout_path, stderr_path, environment):
    began = time.monotonic()
    with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
        completed = subprocess.run(command, check=False, stdout=stdout, stderr=stderr,
                                   env=environment, timeout=180)
    return {"command": command, "exit_code": completed.returncode,
            "stderr_bytes": stderr_path.stat().st_size,
            "wall_seconds": time.monotonic() - began}


def run_campaign(arguments):
    if arguments.output.exists():
        raise CampaignError("output exists: %s" % arguments.output)
    policy_binary = arguments.policy_binary.resolve()
    topology_binary = arguments.topology_binary.resolve()
    policy_sass = arguments.policy_sass.resolve()
    topology_sass = arguments.topology_sass.resolve()
    for path in (policy_binary, topology_binary, policy_sass, topology_sass):
        if not path.is_file():
            raise CampaignError("required input is absent: %s" % path)
    if not os.access(policy_binary, os.X_OK) or not os.access(topology_binary, os.X_OK):
        raise CampaignError("probe binary is not executable")
    policy_check = check_sass(policy_sass, arguments.architecture, POLICY_KERNEL, 2)
    topology_check = check_sass(topology_sass, arguments.architecture,
                                TOPOLOGY_KERNEL, 4)
    if not policy_check["eligible"] or not topology_check["eligible"]:
        raise CampaignError("retained SASS is ineligible")
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = str(arguments.device)
    target = validate_target(arguments.device, environment, arguments.architecture,
                             arguments.sku)
    arguments.output.mkdir(parents=True)
    shutil.copy2(policy_sass, arguments.output / "tlb-policy-probe.sass")
    shutil.copy2(topology_sass, arguments.output / "tlb-topology-probe.sass")
    repository = Path(__file__).resolve().parents[1]
    shutil.copy2(repository / "microbench" / "tlb_policy_probe.cu",
                 arguments.output / "tlb_policy_probe.cu")
    shutil.copy2(repository / "microbench" / "tlb_topology_probe.cu",
                 arguments.output / "tlb_topology_probe.cu")
    shutil.copy2(Path(__file__).resolve(),
                 arguments.output / "tlb-microarchitecture-campaign.py")
    campaign = {"schema_version": 1, "target": target,
                "repetitions": arguments.repetitions,
                "policy_cases": list(POLICY_CASES),
                "topology_modes": list(TOPOLOGY_MODES), "runs": []}
    for case in POLICY_CASES:
        directory = arguments.output / "policy" / case["id"]
        directory.mkdir(parents=True)
        for repetition in range(arguments.repetitions):
            command = [str(policy_binary), str(case["prime"]), case["refresh"],
                       case["target"]]
            run = run_one(command, directory / ("repetition-%d.txt" % repetition),
                          directory / ("repetition-%d.stderr" % repetition), environment)
            campaign["runs"].append(dict(run, kind="policy", case=case["id"],
                                         repetition=repetition))
            write_json(arguments.output / "campaign.json", campaign)
            if run["exit_code"] != 0 or run["stderr_bytes"] != 0:
                raise CampaignError("policy case %s repetition %d failed" %
                                    (case["id"], repetition))
    for mode in TOPOLOGY_MODES:
        directory = arguments.output / "topology" / mode
        directory.mkdir(parents=True)
        for repetition in range(arguments.repetitions):
            command = [str(topology_binary), mode]
            run = run_one(command, directory / ("repetition-%d.txt" % repetition),
                          directory / ("repetition-%d.stderr" % repetition), environment)
            campaign["runs"].append(dict(run, kind="topology", mode=mode,
                                         repetition=repetition))
            write_json(arguments.output / "campaign.json", campaign)
            if run["exit_code"] != 0 or run["stderr_bytes"] != 0:
                raise CampaignError("topology mode %s repetition %d failed" %
                                    (mode, repetition))
    return analyze(arguments.output / "campaign.json",
                   arguments.output / "tlb-policy-probe.sass",
                   arguments.output / "tlb-topology-probe.sass",
                   arguments.output)


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    commands = result.add_subparsers(dest="action", required=True)
    run = commands.add_parser("run")
    run.add_argument("--policy-binary", type=Path, required=True)
    run.add_argument("--policy-sass", type=Path, required=True)
    run.add_argument("--topology-binary", type=Path, required=True)
    run.add_argument("--topology-sass", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--architecture", default="sm_80", choices=tuple(TARGETS))
    run.add_argument("--sku", choices=("a800", "rtx4090"))
    run.add_argument("--device", type=int, default=0)
    run.add_argument("--repetitions", type=int, default=3)
    report = commands.add_parser("report")
    report.add_argument("--campaign", type=Path, required=True)
    report.add_argument("--policy-sass", type=Path, required=True)
    report.add_argument("--topology-sass", type=Path, required=True)
    report.add_argument("--output", type=Path, required=True)
    return result


def main(argv):
    arguments = parser().parse_args(argv[1:])
    try:
        if arguments.action == "run":
            report = run_campaign(arguments)
        else:
            report = analyze(arguments.campaign, arguments.policy_sass,
                             arguments.topology_sass, arguments.output)
        print(json.dumps(report["evidence"], sort_keys=True))
        return 0 if report["evidence"]["eligible"] else 1
    except (CampaignError, OSError, ValueError, json.JSONDecodeError,
            subprocess.TimeoutExpired) as problem:
        sys.stderr.write("tlb-microarchitecture-campaign: %s\n" % problem)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
