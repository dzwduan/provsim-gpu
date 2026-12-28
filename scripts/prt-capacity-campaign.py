#!/usr/bin/env python3
"""Run and qualify the retained-SASS RTX 4090 PRT capacity experiment."""

import argparse
import csv
import json
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys


SCHEMA_VERSION = 1
CANDIDATE = 64
WARMUPS = 3
REPETITIONS = 15
MODES = ("l1", "l2")
KERNELS = {"l1": "prt_capacity_l1", "l2": "prt_capacity_l2"}
EXPECTED_THREADS = 640
WARPS_PER_SMSP = 5
MAX_MEASURED_ISSUE_SLOTS_PER_SMSP = 240
MAX_GAP_CONTROL_STALL = 4
# The directly measured dependent .cg L2 endpoint is about 290--296 cycles.
# Keeping 50 cycles of margin makes this a reject-only precondition, not a
# capacity verdict; the named throttle and traffic counters still decide one.

# Nsight Compute names this as warps waiting for the local/global L1
# instruction queue to have a free entry. It is an indirect downstream
# backpressure observation, not a PRT occupancy counter. The paired L1-hit
# control and the sub-five-entry waves are therefore mandatory qualification.
GATE_METRIC = "smsp__warps_issue_stalled_lg_throttle"
GATE_DESCRIPTION = (
    "warps waiting for the L1 local/global instruction queue to be not full"
)
REQUEST_METRIC = "l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum"
L1_HIT_METRIC = "l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_hit.sum"
L1_MISS_METRIC = "l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_miss.sum"
LTS_READ_METRIC = "lts__t_sectors_op_read.sum"
DRAM_READ_METRIC = "dram__bytes_read.sum"
NCU_METRICS = (
    GATE_METRIC,
    REQUEST_METRIC,
    L1_HIT_METRIC,
    L1_MISS_METRIC,
    LTS_READ_METRIC,
    DRAM_READ_METRIC,
)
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


def parse_points(text):
    points = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" in part:
            first_text, last_text = part.split(":", 1)
            first = int(first_text)
            last = int(last_text)
            if first > last:
                raise ValueError("point range starts after it ends")
            points.extend(range(first, last + 1))
        else:
            points.append(int(part))
    points = sorted(set(points))
    if not points or points[0] < 60 or points[-1] > 68:
        raise ValueError("points must be within 60..68")
    return points


def numeric_metric(text):
    cleaned = text.replace(",", "").strip()
    try:
        value = float(cleaned)
    except ValueError:
        return cleaned
    return int(value) if value.is_integer() else value


def parse_ncu_csv(path):
    reject_fatal_ncu_output([path])
    lines = path.read_text(encoding="utf-8").splitlines()
    first = next((index for index, line in enumerate(lines) if line.startswith('"ID"')), None)
    if first is None:
        raise CampaignError("NCU output has no CSV header: %s" % path)
    profiles = []
    by_id = {}
    for row in csv.DictReader(lines[first:]):
        identifier = int(row["ID"])
        if identifier not in by_id:
            profile = {
                "id": identifier,
                "kernel": row["Kernel Name"],
                "grid": row["Grid Size"],
                "block": row["Block Size"],
                "metrics": {},
            }
            by_id[identifier] = profile
            profiles.append(profile)
        by_id[identifier]["metrics"][row["Metric Name"]] = numeric_metric(
            row["Metric Value"]
        )
    profiles.sort(key=lambda profile: profile["id"])
    return profiles


def parse_probe_output(path, mode, point):
    pattern = re.compile(
        r"^mode=(l1|l2) accesses=([0-9]+) repetition=([0-9]+) cycles=([0-9]+)$"
    )
    samples = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        match = pattern.match(raw.strip())
        if not match:
            continue
        if match.group(1) != mode or int(match.group(2)) != point:
            raise CampaignError("probe output identifies the wrong mode or point: %s" % raw)
        samples.append(
            {"repetition": int(match.group(3)), "cycles": int(match.group(4))}
        )
    expected = list(range(REPETITIONS))
    if [sample["repetition"] for sample in samples] != expected:
        raise CampaignError(
            "%s point %d did not emit repetitions 0..%d" % (mode, point, REPETITIONS - 1)
        )
    return samples


def sass_functions(text):
    functions = {}
    architecture = ""
    current = None
    for raw in text.splitlines():
        stripped = raw.strip()
        if stripped.startswith("arch") and "=" in stripped:
            architecture = stripped.split("=", 1)[1].strip()
            current = None
            continue
        if stripped.startswith("code for "):
            architecture = stripped.split("code for ", 1)[1].strip()
            current = None
            continue
        if stripped.startswith("Function :"):
            symbol = stripped.split(":", 1)[1].strip()
            current = symbol if architecture == "sm_89" else None
            if current is not None:
                functions[current] = []
            continue
        if current is not None:
            functions[current].append(raw)
    return {symbol: "\n".join(lines) for symbol, lines in functions.items()}


def sass_instructions(body):
    instructions = []
    pattern = re.compile(r"^/\*([0-9a-fA-F]+)\*/\s+(.*?)\s*;(?:\s*/\*.*)?$")
    encoding = re.compile(r"^/\*\s*(0x[0-9a-fA-F]+)\s*\*/$")
    for raw in body.splitlines():
        stripped = raw.strip()
        match = pattern.match(stripped)
        if match:
            instructions.append({"address": int(match.group(1), 16),
                                 "text": match.group(2).strip(),
                                 "encoding_high": None})
            continue
        encoded = encoding.match(stripped)
        if encoded and instructions and instructions[-1]["encoding_high"] is None:
            instructions[-1]["encoding_high"] = int(encoded.group(1), 16)
    return instructions


def control_stall(instruction):
    high = instruction.get("encoding_high")
    return ((high >> 41) & 0xf) if high is not None else None


def opcode_of(text):
    words = text.split()
    if not words:
        return ""
    return words[1] if words[0].startswith("@") and len(words) > 1 else words[0]


def gap_iadd_operands(text):
    match = re.match(
        r"^IADD3\s+(R[0-9]+),\s*(R[0-9]+)(?:\.reuse)?,\s*"
        r"(R[0-9]+)(?:\.reuse)?,\s*RZ$",
        text,
    )
    return match.groups() if match else None


def branch_target(text):
    if opcode_of(text) != "BRA":
        return None
    match = re.search(r"\b0x([0-9a-fA-F]+)\b", text)
    return int(match.group(1), 16) if match else None


def inspect_sass(path):
    functions = sass_functions(path.read_text(encoding="utf-8"))
    blockers = []
    details = {}
    for mode in MODES:
        symbol = KERNELS[mode]
        body = functions.get(symbol)
        if body is None:
            blockers.append("sm_89 SASS has no %s function" % symbol)
            continue
        instructions = sass_instructions(body)
        all_loads = [instruction for instruction in instructions
                     if opcode_of(instruction["text"]).split(".", 1)[0] == "LDG"]
        expected_scope = "STRONG.SM" if mode == "l1" else "STRONG.GPU"
        clock_positions = [index for index, instruction in enumerate(instructions)
                           if opcode_of(instruction["text"]) == "CS2R" and
                           re.search(r"SR_(?:CLOCK|GLOBALTIMER)LO", instruction["text"])]
        clocks = len(clock_positions)
        spills = len(re.findall(r"\b(?:LDL|STL)(?:\.|\s)", body))
        measured = (instructions[clock_positions[0] + 1:clock_positions[1]]
                    if clocks == 2 else [])
        load_positions = [index for index, instruction in enumerate(measured)
                          if opcode_of(instruction["text"]).split(".", 1)[0] == "LDG"]
        measured_loads = [measured[index] for index in load_positions]
        barriers = sum(1 for instruction in measured
                       if opcode_of(instruction["text"]).split(".", 1)[0] == "BAR")
        issue_span = (load_positions[-1] - load_positions[0] + 1
                      if len(load_positions) == 4 else None)
        issue_slots = issue_span * WARPS_PER_SMSP if issue_span is not None else None
        gap_stalls = []
        details[mode] = {
            "symbol": symbol,
            "all_ldg_sites": len(all_loads),
            "measured_ldg_sites": len(measured_loads),
            "clock_reads": clocks,
            "measured_barriers": barriers,
            "measured_first_to_last_ldg_instructions": issue_span,
            "measured_issue_slots_per_smsp_upper_bound": issue_slots,
            "gap_iadd_control_stalls": gap_stalls,
            "local_memory_sites": spills,
            "scope": expected_scope,
        }
        if len(measured_loads) != 4:
            blockers.append("%s has %d LDG sites between its clocks, expected four" %
                            (symbol, len(measured_loads)))
        wrong_scope = [instruction["text"] for instruction in all_loads
                       if expected_scope not in instruction["text"]]
        if wrong_scope:
            blockers.append("%s does not retain %s on every LDG" % (symbol, expected_scope))
        if clocks != 2:
            blockers.append("%s has %d clock reads, expected exactly two" % (symbol, clocks))
        if barriers < 2:
            blockers.append("%s has %d measured barrier sites, expected at least two" %
                            (symbol, barriers))
        if issue_slots is not None and issue_slots > MAX_MEASURED_ISSUE_SLOTS_PER_SMSP:
            blockers.append("%s has a %d-slot SMSP static upper bound from first to last LDG, "
                            "above the build limit %d" %
                            (symbol, issue_slots, MAX_MEASURED_ISSUE_SLOTS_PER_SMSP))
        backward = []
        for instruction in measured:
            target = branch_target(instruction["text"])
            if target is not None and target <= instruction["address"]:
                backward.append(instruction["text"])
        if backward:
            blockers.append("%s measured region contains a backward branch" % symbol)
        if len(load_positions) == 4:
            previous_gap_result = None
            for wave in range(3):
                first = load_positions[wave]
                second = load_positions[wave + 1]
                candidates = [(index, gap_iadd_operands(measured[index]["text"]),
                               measured[index])
                              for index in range(first + 1, second)]
                candidates = [(index, operands, instruction)
                              for index, operands, instruction in candidates if operands]
                valid = len(candidates) == 4
                if valid:
                    positions = [index for index, _, _ in candidates]
                    valid = positions == list(range(positions[0], positions[0] + 4))
                if valid:
                    increments = {operands[2] for _, operands, _ in candidates}
                    valid = len(increments) == 1
                if not valid:
                    blockers.append("%s measured gap %d is not one consecutive four-IADD "
                                    "register dependency chain" % (symbol, wave))
                    continue
                stalls = [control_stall(instruction) for _, _, instruction in candidates]
                gap_stalls.extend(stalls)
                if any(stall is None for stall in stalls):
                    blockers.append("%s measured gap %d has no retained control encoding" %
                                    (symbol, wave))
                    continue
                if any(stall > MAX_GAP_CONTROL_STALL for stall in stalls):
                    blockers.append("%s measured gap %d has IADD3 control stall above %d: %s" %
                                    (symbol, wave, MAX_GAP_CONTROL_STALL, stalls))
                    continue
                dependency_valid = True
                for index, (_, operands, _) in enumerate(candidates):
                    destination, source, _ = operands
                    if index == 0:
                        if previous_gap_result is not None and source != previous_gap_result:
                            dependency_valid = False
                    elif source != candidates[index - 1][1][0]:
                        dependency_valid = False
                    previous_gap_result = destination
                if not dependency_valid:
                    blockers.append("%s measured gap %d is not one consecutive four-IADD "
                                    "register dependency chain" % (symbol, wave))
            if previous_gap_result is not None:
                tail = measured[load_positions[-1] + 1:]
                consumed = any(opcode_of(instruction["text"]) == "IADD3" and
                               re.search(r"\b%s\b" % previous_gap_result,
                                         instruction["text"])
                               for instruction in tail)
                if not consumed:
                    blockers.append("%s does not consume the final gap result before its "
                                    "ending clock" % symbol)
        if spills:
            blockers.append("%s contains %d local-memory load/store sites" % (symbol, spills))
    return {"eligible": not blockers, "blockers": blockers, "kernels": details}


def dimensions(text):
    values = [int(value.replace(",", ""))
              for value in re.findall(r"[0-9]+(?:,[0-9]{3})*", text)]
    return values if values else [0]


def metric(profile, name):
    return profile.get("metrics", {}).get(name)


def add_blocker(blockers, text):
    if text not in blockers:
        blockers.append(text)


def traffic_issues(mode, point, profile):
    issues = []
    expected = {
        REQUEST_METRIC: 2 * point,
        L1_HIT_METRIC: point if mode == "l1" else 0,
        L1_MISS_METRIC: point if mode == "l1" else 2 * point,
        LTS_READ_METRIC: point if mode == "l1" else 2 * point,
    }
    for name, wanted in expected.items():
        observed = metric(profile, name)
        if observed != wanted:
            issues.append("%s=%s, expected %d" % (name, observed, wanted))
    dram = metric(profile, DRAM_READ_METRIC)
    if not isinstance(dram, (int, float)) or dram < 0 or dram > point * 32:
        issues.append("%s=%s exceeds one 32-byte warm sector per access" %
                      (DRAM_READ_METRIC, dram))
    return issues


def evaluate_campaign(campaign):
    blockers = list(campaign.get("sass", {}).get("blockers", []))
    by_key = {(run["mode"], run["point"]): run for run in campaign.get("runs", [])}
    points = campaign.get("points", [])
    candidate = campaign.get("candidate", CANDIDATE)
    for required in (candidate - 1, candidate, candidate + 1):
        if required not in points:
            add_blocker(blockers, "point %d is required to bracket candidate %d" %
                        (required, candidate))

    summaries = []
    gates = {}
    for mode in MODES:
        for point in points:
            run = by_key.get((mode, point))
            if run is None:
                add_blocker(blockers, "missing %s point %d" % (mode, point))
                continue
            timings = run.get("timing_samples", [])
            if len(timings) != REPETITIONS:
                add_blocker(blockers, "%s point %d has %d timing samples, expected %d" %
                            (mode, point, len(timings), REPETITIONS))
            profiles = run.get("profiles", [])
            if len(profiles) != REPETITIONS:
                add_blocker(blockers, "%s point %d has %d NCU launches, expected %d" %
                            (mode, point, len(profiles), REPETITIONS))
            gate_values = []
            run_traffic_issues = set()
            for profile in profiles:
                if KERNELS[mode] not in profile.get("kernel", ""):
                    run_traffic_issues.add("profile names the wrong kernel")
                if dimensions(profile.get("grid", ""))[:3] != [1, 1, 1]:
                    run_traffic_issues.add("profile is not a one-CTA grid")
                block = dimensions(profile.get("block", ""))
                product = 1
                for value in block[:3]:
                    product *= value
                if product != EXPECTED_THREADS:
                    run_traffic_issues.add("profile block does not contain %d threads" %
                                           EXPECTED_THREADS)
                for issue in traffic_issues(mode, point, profile):
                    run_traffic_issues.add(issue)
                gate = metric(profile, GATE_METRIC)
                if not isinstance(gate, (int, float)):
                    run_traffic_issues.add("named throttle metric is absent or non-numeric")
                else:
                    gate_values.append(gate)
            for issue in sorted(run_traffic_issues):
                add_blocker(blockers, "%s point %d: %s" % (mode, point, issue))
            gates[(mode, point)] = gate_values
            cycle_values = [sample["cycles"] for sample in timings if "cycles" in sample]
            summaries.append({
                "mode": mode,
                "point": point,
                "timing_median": statistics.median(cycle_values) if cycle_values else None,
                "gate_min": min(gate_values) if gate_values else None,
                "gate_median": statistics.median(gate_values) if gate_values else None,
                "gate_max": max(gate_values) if gate_values else None,
                "traffic_eligible": not run_traffic_issues,
            })

    for point in points:
        control = gates.get(("l1", point), [])
        if len(control) == REPETITIONS and any(value != 0 for value in control):
            add_blocker(
                blockers,
                "L1-hit control throttles at point %d, so the front LG queue was not isolated" %
                point,
            )
    for point in points:
        if point > candidate:
            continue
        observed = gates.get(("l2", point), [])
        if len(observed) == REPETITIONS and any(value != 0 for value in observed):
            add_blocker(
                blockers,
                "L2-hit path already throttles at point %d; candidate %d is not a discrete boundary" %
                (point, candidate),
            )
    after = gates.get(("l2", candidate + 1), [])
    if len(after) == REPETITIONS and any(value <= 0 for value in after):
        add_blocker(
            blockers,
            "named LG throttle is not positive in every repetition at point %d" %
            (candidate + 1),
        )

    if any("throttle" in blocker or "discrete boundary" in blocker
           for blocker in blockers):
        add_blocker(
            blockers,
            "timing samples are supplemental; a timing-only knee is not PRT-capacity evidence",
        )
    return {
        "eligible": not blockers,
        "candidate": candidate,
        "blockers": blockers,
        "timing_used_for_verdict": False,
        "summaries": summaries,
    }


def write_report(path, campaign, verdict):
    status = "ELIGIBLE" if verdict["eligible"] else "INELIGIBLE"
    lines = [
        "# RTX 4090 pending request table capacity probe",
        "",
        "Status: **%s**" % status,
        "",
        "Candidate capacity: `%d` warp accesses; required transition: `%d -> %d`." %
        (verdict["candidate"], verdict["candidate"], verdict["candidate"] + 1),
        "",
        "Named observation: `%s` (%s)." % (GATE_METRIC, GATE_DESCRIPTION),
        "",
        "Timing is reported for context and is never used in the verdict.",
        "",
        "| Mode | Accesses | Timing median cycles | Throttle min | Throttle median | Throttle max | Traffic eligible |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in verdict["summaries"]:
        lines.append("| %s | %d | %s | %s | %s | %s | %s |" % (
            row["mode"], row["point"], row["timing_median"], row["gate_min"],
            row["gate_median"], row["gate_max"],
            "yes" if row["traffic_eligible"] else "no"))
    lines.extend(["", "## Qualification", ""])
    if verdict["eligible"]:
        lines.append(
            "The retained SASS, traffic counters, zero-throttle L1 control, and repeatable "
            "64/65 throttle transition make the 64-entry candidate eligible for review. "
            "The campaign does not edit the simulator configuration."
        )
    else:
        lines.append("No PRT capacity may be inferred from this campaign:")
        lines.append("")
        for blocker in verdict["blockers"]:
            lines.append("- %s" % blocker)
    lines.extend([
        "",
        "The `.cg` mode uses one-line L2-hit accesses to avoid L1 MSHR allocation. "
        "The `.ca` mode is a same-shape L1-hit control. Each measured wave places five "
        "warps on each SMSP, equal to the independently measured LG queue capacity.",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def run_logged(command, cwd, stdout_path, stderr_path):
    with stdout_path.open("w", encoding="utf-8") as stdout_handle:
        with stderr_path.open("w", encoding="utf-8") as stderr_handle:
            completed = subprocess.run(
                command, cwd=str(cwd), stdout=stdout_handle, stderr=stderr_handle,
                check=False, text=True
            )
    return completed.returncode


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run_campaign(arguments):
    arguments.probe = arguments.probe.resolve()
    arguments.sass = arguments.sass.resolve()
    arguments.source = arguments.source.resolve()
    arguments.ncu = arguments.ncu.resolve()
    arguments.output = arguments.output.resolve()
    points = parse_points(arguments.points)
    for required in (arguments.candidate - 1, arguments.candidate, arguments.candidate + 1):
        if required not in points:
            raise CampaignError("--points must include %d" % required)
    for path, label in ((arguments.probe, "probe"), (arguments.sass, "SASS"),
                        (arguments.source, "source"), (arguments.ncu, "ncu")):
        if not path.is_file():
            raise CampaignError("%s is not a readable file: %s" % (label, path))
    arguments.output.mkdir(parents=True, exist_ok=True)
    campaign_path = arguments.output / "campaign.json"
    if campaign_path.exists():
        raise CampaignError("output already contains campaign.json: %s" % arguments.output)

    binary = arguments.output / "prt-capacity-probe"
    sass = arguments.output / "prt-capacity-probe.sass"
    source = arguments.output / "prt_capacity_probe.cu"
    shutil.copy2(arguments.probe, binary)
    shutil.copy2(arguments.sass, sass)
    shutil.copy2(arguments.source, source)

    sass_result = inspect_sass(sass)
    campaign = {
        "schema_version": SCHEMA_VERSION,
        "candidate": arguments.candidate,
        "points": points,
        "gate": {"metric": GATE_METRIC, "description": GATE_DESCRIPTION,
                 "kind": "named-throttle"},
        "sass": sass_result,
        "runs": [],
    }
    if not sass_result["eligible"]:
        verdict = evaluate_campaign(campaign)
        write_json(campaign_path, campaign)
        write_report(arguments.output / "report.md", campaign, verdict)
        return 3

    version_command = [str(arguments.ncu), "--version"]
    version_status = run_logged(
        version_command, arguments.output,
        arguments.output / "ncu-version.stdout",
        arguments.output / "ncu-version.stderr",
    )
    if version_status != 0:
        raise CampaignError("ncu --version failed with %d" % version_status)

    for mode in MODES:
        for point in points:
            stem = "%s-%03d" % (mode, point)
            direct_stdout = arguments.output / (stem + ".timing.stdout")
            direct_stderr = arguments.output / (stem + ".timing.stderr")
            direct_command = [str(binary), mode, str(point)]
            direct_status = run_logged(
                direct_command, arguments.output, direct_stdout, direct_stderr
            )
            if direct_status != 0:
                raise CampaignError("%s direct run failed with %d" % (stem, direct_status))

            ncu_csv = arguments.output / (stem + ".ncu.csv")
            ncu_stdout = arguments.output / (stem + ".ncu.stdout")
            ncu_stderr = arguments.output / (stem + ".ncu.stderr")
            ncu_command = [
                str(arguments.ncu),
                "--target-processes", "all",
                "--replay-mode", "application",
                "--cache-control", "all",
                "--clock-control", "none",
                "--launch-skip", str(WARMUPS),
                "--launch-count", str(REPETITIONS),
                "--metrics", ",".join(NCU_METRICS),
                "--csv",
                "--log-file", str(ncu_csv),
                str(binary), mode, str(point),
            ]
            ncu_status = run_logged(ncu_command, arguments.output, ncu_stdout, ncu_stderr)
            reject_fatal_ncu_output([ncu_csv, ncu_stdout, ncu_stderr])
            if ncu_status != 0:
                raise CampaignError("%s NCU run failed with %d" % (stem, ncu_status))
            campaign["runs"].append({
                "mode": mode,
                "point": point,
                "direct_command": direct_command,
                "ncu_command": ncu_command,
                "timing_samples": parse_probe_output(direct_stdout, mode, point),
                "profiles": parse_ncu_csv(ncu_csv),
            })

    verdict = evaluate_campaign(campaign)
    campaign["verdict"] = verdict
    write_json(campaign_path, campaign)
    write_report(arguments.output / "report.md", campaign, verdict)
    return 0


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--sass", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--ncu", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--points", default="60:68")
    parser.add_argument("--candidate", type=int, default=CANDIDATE)
    arguments = parser.parse_args(argv[1:])
    try:
        return run_campaign(arguments)
    except (CampaignError, OSError, ValueError) as problem:
        print("error: %s" % problem, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
