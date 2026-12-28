#!/usr/bin/env python3
"""Collect and qualify controlled target-specific CTA completion feedback."""

import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time


SCHEMA_VERSION = 2
KERNEL = "cta_completion_feedback_probe"
REPETITIONS = 5
RUN_TIMEOUT_SECONDS = 60

SEQUENTIAL_SCOPE = (
    "one release is outstanding at a time, so the later CTA enters the SM "
    "whose capacity that release created; this identifies completion-created "
    "capacity as the placement source, not an arbitration order"
)
BATCHED_SCOPE = (
    "the rank delay is far longer than CTA teardown and dispatch, so a batch "
    "still keeps at most one slot free at a time. These points are a "
    "command-order control: placement follows the last instrumented exit event "
    "rather than command position. They do not exercise arbitration among "
    "several ready credits, and the completion ticket precedes retirement"
)
TIMING_SCOPE = (
    "placement matching is the evidence; the globaltimer classification below "
    "is a separate consistency check. Equal samples are at the timer sampling "
    "resolution and carry no strict ordering information"
)

POINTS = (
    {"id": "c1-sequential-spread", "split": "training", "capacity": 1,
     "steps": 32, "batch_size": 1, "pattern": "spread", "delay_cycles": 0},
    {"id": "c1-paired-alternating", "split": "training", "capacity": 1,
     "steps": 32, "batch_size": 2, "pattern": "alternating",
     "delay_cycles": 200_000},
    {"id": "c2-paired-spread", "split": "training", "capacity": 2,
     "steps": 32, "batch_size": 2, "pattern": "spread",
     "delay_cycles": 200_000},
    {"id": "c2-sequential-descending", "split": "heldout", "capacity": 2,
     "steps": 32, "batch_size": 1, "pattern": "descending", "delay_cycles": 0},
    {"id": "c4-sequential-alternating", "split": "heldout", "capacity": 4,
     "steps": 32, "batch_size": 1, "pattern": "alternating", "delay_cycles": 0},
    {"id": "c4-quad-spread", "split": "heldout", "capacity": 4,
     "steps": 32, "batch_size": 4, "pattern": "spread",
     "delay_cycles": 150_000},
)

STAMP_HEADER = (
    "linear,entry_ticket,sm_entry,sm_exit,release_step,completion_ticket,"
    "timer_entry,timer_exit"
)
PAIR_HEADER = (
    "step,batch,command_timer,target_ticket,target_linear,target_sm_entry,"
    "target_sm_exit,target_timer_exit,target_completion_ticket,"
    "follower_ticket,follower_linear,follower_sm_entry,follower_timer_entry,"
    "reused_sm"
)
TARGET_PROFILES = {
    "sm_89": {"sku": "rtx4090", "compute_capability": "8.9",
              "gpu_prefix": "NVIDIA GeForce RTX 4090", "sm_count": 128,
              "raster_bundle_max": 3},
    "sm_80": {"sku": "a800", "compute_capability": "8.0",
              "gpu_prefix": "NVIDIA A800", "sm_count": 108,
              "raster_bundle_max": 2},
}
NUMERIC_METADATA = {
    "schema", "requested_capacity", "resident_capacity",
    "dynamic_shared_bytes", "sm_count", "first_wave_ctas", "grid_total",
    "steps", "batch_size", "completion_delay_cycles", "probe_fault",
}


class CampaignError(RuntimeError):
    pass


def declared_points():
    return [dict(point) for point in POINTS]


def write_json(path, value):
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")


def release_order(pattern, first_wave, steps):
    if steps <= 0 or steps >= first_wave:
        raise CampaignError("release steps must be within the first resident wave")
    if pattern == "ascending":
        order = list(range(1, steps + 1))
    elif pattern == "descending":
        order = list(range(first_wave - 1, first_wave - steps - 1, -1))
    elif pattern == "alternating":
        order = []
        low = 1
        high = first_wave - 1
        while len(order) < steps:
            order.append(low)
            low += 1
            if len(order) < steps:
                order.append(high)
                high -= 1
    elif pattern == "spread":
        if steps == 1:
            order = [first_wave // 2]
        else:
            order = [1 + step * (first_wave - 2) // (steps - 1)
                     for step in range(steps)]
    else:
        raise CampaignError("unknown release pattern: %s" % pattern)
    if len(set(order)) != steps or 0 in order:
        raise CampaignError("release pattern repeats a target or selects the controller")
    return order


def sass_functions(text, target_architecture="sm_89"):
    functions = {}
    architecture = ""
    current = None
    for raw in text.splitlines():
        stripped = raw.strip()
        if stripped.startswith("arch") and "=" in stripped:
            architecture = stripped.split("=", 1)[1].strip()
            current = None
        elif stripped.startswith("Function :"):
            symbol = stripped.split(":", 1)[1].strip()
            current = symbol if architecture == target_architecture else None
            if current is not None:
                functions[current] = []
        elif current is not None:
            functions[current].append(raw)
    return {symbol: "\n".join(lines) for symbol, lines in functions.items()}


def sass_instructions(body):
    instructions = []
    pattern = re.compile(r"^/\*([0-9a-fA-F]+)\*/\s+(.*?)\s*;(?:\s*/\*.*)?$")
    for raw in body.splitlines():
        match = pattern.match(raw.strip())
        if match:
            instructions.append({"address": int(match.group(1), 16),
                                 "text": match.group(2).strip()})
    return instructions


def inspect_sass(path, architecture="sm_89"):
    functions = sass_functions(path.read_text(encoding="utf-8"), architecture)
    body = functions.get(KERNEL)
    if body is None:
        return {"eligible": False,
                "blockers": ["%s SASS has no %s function" %
                             (architecture, KERNEL)]}
    instructions = sass_instructions(body)

    def positions(fragment):
        return [index for index, instruction in enumerate(instructions)
                if fragment in instruction["text"]]

    ctaids = positions("SR_CTAID.X")
    tids = positions("SR_TID.X")
    smids = positions("SR_VIRTUALSMID")
    timers = positions("SR_GLOBALTIMER")
    clocks = positions("SR_CLOCKLO")
    adds = [index for index, instruction in enumerate(instructions)
            if re.search(r"\b(?:ATOMG|RED).*\.ADD\.", instruction["text"])]
    exchanges = [index for index, instruction in enumerate(instructions)
                 if re.search(r"\b(?:ATOMG|RED).*\.EXCH\.",
                              instruction["text"])]
    barriers = [index for index, instruction in enumerate(instructions)
                if instruction["text"].startswith("BAR.SYNC")]
    membars = positions("MEMBAR.SC.GPU")
    spills = sum(1 for instruction in instructions
                 if re.match(r"^(?:LDL|STL)(?:\.|\s)", instruction["text"]))
    blockers = []
    if len(ctaids) != 1 or len(tids) != 1:
        blockers.append("probe must retain one CTAID.X and one TID.X read")
    if len(smids) != 2:
        blockers.append("probe must retain entry and exit SMID reads")
    if len(timers) < 3:
        blockers.append("probe must retain entry, command and exit global timers")
    if len(clocks) != 2:
        blockers.append("probe must retain both completion-delay clock reads")
    if len(adds) != 3:
        blockers.append("probe must retain entry, ready and completion ADD atomics")
    if len(exchanges) < 2:
        blockers.append("probe must retain release and finish EXCH atomics")
    if len(barriers) != 2:
        blockers.append("probe must retain entry and exit CTA barriers")
    if len(membars) < 4:
        blockers.append("probe must retain GPU publication fences")
    if spills:
        blockers.append("probe SASS contains local-memory spill traffic")
    if not blockers:
        delay_target = instructions[clocks[1]]["address"]
        delay_back_edges = [
            instruction for instruction in instructions[clocks[1] + 1:smids[-1]]
            if re.search(r"\bBRA\s+0x%x\b" % delay_target,
                         instruction["text"])
        ]
        entry_order = (ctaids[0] < adds[0] < smids[0] < timers[0] <
                       adds[1] < barriers[0])
        exit_order = (barriers[0] < exchanges[0] < exchanges[-1] < clocks[0] <
                      clocks[1] < smids[-1] < timers[-1] < adds[-1] <
                      membars[-1] < barriers[-1])
        if not entry_order:
            blockers.append("entry ticket, SMID, timer, ready and barrier are unordered")
        if not delay_back_edges:
            blockers.append("completion-delay clock loop has no retained back edge")
        if not exit_order:
            blockers.append("release, exit stamp, completion ticket and barrier are unordered")
    return {
        "eligible": not blockers,
        "blockers": blockers,
        "kernel": KERNEL,
        "architecture": architecture,
        "counts": {"ctaid": len(ctaids), "tid": len(tids),
                   "smid": len(smids), "globaltimer": len(timers),
                   "clock": len(clocks),
                   "add_atomics": len(adds),
                   "exchange_atomics": len(exchanges),
                   "barriers": len(barriers), "gpu_membars": len(membars),
                   "spills": spills},
    }


def parse_metadata(line):
    if not line.startswith("# "):
        raise CampaignError("probe output has no metadata line")
    metadata = {}
    for item in line[2:].split():
        if "=" not in item:
            raise CampaignError("probe metadata is malformed")
        name, value = item.split("=", 1)
        try:
            metadata[name] = int(value, 0) if name in NUMERIC_METADATA else value
        except ValueError as problem:
            raise CampaignError("probe metadata field %s is not numeric" % name) from problem
    required = NUMERIC_METADATA | {"pattern"}
    if not required.issubset(metadata) or metadata["schema"] != SCHEMA_VERSION:
        raise CampaignError("probe metadata is incomplete or has an unknown schema")
    return metadata


def numeric_rows(lines, header, stop=None):
    try:
        first = lines.index(header)
    except ValueError as problem:
        raise CampaignError("probe output has no %s section" % header) from problem
    last = len(lines)
    if stop is not None:
        try:
            last = lines.index(stop, first + 1)
        except ValueError as problem:
            raise CampaignError("probe output has no %s marker" % stop) from problem
    rows = []
    for row in csv.DictReader(lines[first:last]):
        if None in row or any(value is None or value == "" for value in row.values()):
            raise CampaignError("probe CSV row is incomplete")
        try:
            rows.append({name: int(value, 0) for name, value in row.items()})
        except ValueError as problem:
            raise CampaignError("probe CSV row contains a non-numeric field") from problem
    return rows


def read_probe(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    metadata_line = next((line for line in lines if line.startswith("# schema=")), None)
    if metadata_line is None:
        raise CampaignError("probe output has no metadata: %s" % path)
    stamps = numeric_rows(lines, STAMP_HEADER, "# pairs")
    pairs = numeric_rows(lines, PAIR_HEADER)
    return parse_metadata(metadata_line), stamps, pairs


def classify_timing(target_exit, follower_entry):
    """Classify one target-exit/follower-entry globaltimer pair.

    `equal` means the two samples fall in the same globaltimer tick. It is not
    a strict ordering observation and is reported separately from success.
    """
    if target_exit < follower_entry:
        return "strictly_earlier"
    if target_exit == follower_entry:
        return "equal"
    return "reversed"


def timing_counts(observations):
    counts = {"positions": 0, "strictly_earlier": 0, "equal": 0, "reversed": 0}
    for observation in observations:
        for position in observation["positions"]:
            counts["positions"] += 1
            counts[position["timing"]] += 1
    counts["inconclusive_at_timer_resolution"] = counts["equal"]
    return counts


def verify_repetition(point, repetition, metadata, stamps, pairs,
                      expected_sm_count=None):
    failures = []
    sequential = []
    batched = []
    expected = {
        "schema": SCHEMA_VERSION,
        "requested_capacity": point["capacity"],
        "resident_capacity": point["capacity"],
        "steps": point["steps"],
        "batch_size": point["batch_size"],
        "pattern": point["pattern"],
        "completion_delay_cycles": point["delay_cycles"],
    }
    for name, value in expected.items():
        if metadata.get(name) != value:
            failures.append("%s repetition %d metadata %s is %r, expected %r" %
                            (point["id"], repetition, name,
                             metadata.get(name), value))
    if metadata.get("probe_fault") != 0:
        failures.append("%s repetition %d reports probe fault %r" %
                        (point["id"], repetition, metadata.get("probe_fault")))
    sm_count = metadata.get("sm_count", 0)
    if expected_sm_count is not None and sm_count != expected_sm_count:
        failures.append("%s repetition %d reports sm_count=%s, expected %s" %
                        (point["id"], repetition, sm_count, expected_sm_count))
    first_wave = sm_count * point["capacity"]
    grid_total = first_wave + point["steps"]
    if sm_count <= 0 or metadata.get("first_wave_ctas") != first_wave or \
            metadata.get("grid_total") != grid_total:
        failures.append("%s repetition %d has inconsistent grid geometry" %
                        (point["id"], repetition))
    if len(stamps) != grid_total or len(pairs) != point["steps"]:
        failures.append("%s repetition %d has incomplete stamp or pair rows" %
                        (point["id"], repetition))
        return failures, sequential, batched

    linears = [stamp["linear"] for stamp in stamps]
    tickets = [stamp["entry_ticket"] for stamp in stamps]
    if sorted(linears) != list(range(grid_total)):
        failures.append("%s repetition %d has missing or duplicate CTA ids" %
                        (point["id"], repetition))
    if sorted(tickets) != list(range(grid_total)):
        failures.append("%s repetition %d has missing or duplicate entry tickets" %
                        (point["id"], repetition))
    if failures:
        return failures, sequential, batched

    by_ticket = {stamp["entry_ticket"]: stamp for stamp in stamps}
    for stamp in stamps:
        if not (0 <= stamp["sm_entry"] < sm_count) or \
                stamp["sm_entry"] != stamp["sm_exit"]:
            failures.append("%s repetition %d migrates CTA %d or names an invalid SM" %
                            (point["id"], repetition, stamp["linear"]))
            break
        if stamp["timer_entry"] > stamp["timer_exit"]:
            failures.append("%s repetition %d has a reversed CTA interval" %
                            (point["id"], repetition))
            break

    first_counts = Counter(by_ticket[ticket]["sm_entry"]
                           for ticket in range(first_wave))
    if sorted(first_counts.get(sm, 0) for sm in range(sm_count)) != \
            [point["capacity"]] * sm_count:
        failures.append("%s repetition %d does not fill every SM to capacity" %
                        (point["id"], repetition))

    targets = [stamp for stamp in stamps if stamp["release_step"] != 0]
    if sorted(stamp["release_step"] for stamp in targets) != \
            list(range(1, point["steps"] + 1)):
        failures.append("%s repetition %d has missing or duplicate release steps" %
                        (point["id"], repetition))
    if sorted(stamp["completion_ticket"] for stamp in targets) != \
            list(range(point["steps"])):
        failures.append("%s repetition %d has missing or duplicate completion tickets" %
                        (point["id"], repetition))
    if failures:
        return failures, sequential, batched

    by_step = {stamp["release_step"]: stamp for stamp in targets}
    pair_by_step = {pair["step"]: pair for pair in pairs}
    if sorted(pair_by_step) != list(range(1, point["steps"] + 1)):
        failures.append("%s repetition %d has missing or duplicate pair steps" %
                        (point["id"], repetition))
        return failures, sequential, batched
    expected_order = release_order(point["pattern"], first_wave, point["steps"])

    for step in range(1, point["steps"] + 1):
        target = by_step[step]
        follower = by_ticket[first_wave + step - 1]
        pair = pair_by_step[step]
        reused = target["sm_exit"] == follower["sm_entry"]
        fields = {
            "batch": (step - 1) // point["batch_size"],
            "target_ticket": target["entry_ticket"],
            "target_linear": target["linear"],
            "target_sm_entry": target["sm_entry"],
            "target_sm_exit": target["sm_exit"],
            "target_timer_exit": target["timer_exit"],
            "target_completion_ticket": target["completion_ticket"],
            "follower_ticket": follower["entry_ticket"],
            "follower_linear": follower["linear"],
            "follower_sm_entry": follower["sm_entry"],
            "follower_timer_entry": follower["timer_entry"],
            "reused_sm": int(reused),
        }
        if target["entry_ticket"] != expected_order[step - 1]:
            failures.append("%s repetition %d release step %d targets ticket %d, expected %d" %
                            (point["id"], repetition, step,
                             target["entry_ticket"], expected_order[step - 1]))
        for name, value in fields.items():
            if pair.get(name) != value:
                failures.append("%s repetition %d pair %d disagrees on %s" %
                                (point["id"], repetition, step, name))
                break
        if pair["command_timer"] > target["timer_exit"]:
            failures.append("%s repetition %d release command follows target exit" %
                            (point["id"], repetition))
        if point["batch_size"] == 1:
            sequential.append({"point": point["id"], "split": point["split"],
                               "repetition": repetition, "step": step,
                               "target_sm": target["sm_exit"],
                               "follower_sm": follower["sm_entry"],
                               "positions": [{
                                   "timing": classify_timing(
                                       target["timer_exit"],
                                       follower["timer_entry"]),
                                   "matched": reused,
                               }],
                               "matched": reused})

    if point["batch_size"] > 1:
        for begin in range(0, point["steps"], point["batch_size"]):
            end = min(begin + point["batch_size"], point["steps"])
            batch_targets = sorted((by_step[step] for step in range(begin + 1, end + 1)),
                                   key=lambda stamp: stamp["completion_ticket"])
            followers = [by_ticket[first_wave + step] for step in range(begin, end)]
            target_sms = [stamp["sm_exit"] for stamp in batch_targets]
            follower_sms = [stamp["sm_entry"] for stamp in followers]
            expected_tickets = list(range(begin, end))
            completion_tickets = [stamp["completion_ticket"]
                                  for stamp in batch_targets]
            # Position i pairs the i-th completing target with the i-th
            # entering follower. The command-rank pairing keeps the original
            # command position instead, and is the control this point exists
            # for. Its match count is reported but never gated: above capacity
            # one, two targets of a batch can share an SM, so the command-rank
            # pairing can name the right SM by coincidence.
            positions = []
            for index, follower in enumerate(followers):
                completion_target = batch_targets[index]
                command_target = by_step[begin + index + 1]
                positions.append({
                    "timing": classify_timing(completion_target["timer_exit"],
                                              follower["timer_entry"]),
                    "matched": completion_target["sm_exit"] ==
                               follower["sm_entry"],
                    "command_rank_matched": command_target["sm_exit"] ==
                                            follower["sm_entry"],
                })
            batched.append({"point": point["id"], "split": point["split"],
                            "repetition": repetition,
                            "batch": begin // point["batch_size"],
                            "completion_tickets": completion_tickets,
                            "release_steps": [stamp["release_step"]
                                              for stamp in batch_targets],
                            "target_sms": target_sms,
                            "follower_sms": follower_sms,
                            "positions": positions,
                            "completion_ordered":
                                completion_tickets == expected_tickets,
                            "discriminating":
                                [stamp["release_step"] for stamp in batch_targets] !=
                                list(range(begin + 1, end + 1)),
                            "matched": target_sms == follower_sms})
    return failures, sequential, batched


def relation_report(observations, evidence_eligible, name, scope):
    """Report one placement relation and, separately, its timer classification.

    Qualification rests on placement matching. A reversed globaltimer sample
    would contradict the relation and therefore blocks it, but equal samples
    are reported as inconclusive and never counted as strict evidence.
    """
    matched = sum(1 for observation in observations if observation["matched"])
    timing = timing_counts(observations)
    by_split = {}
    for split in ("training", "heldout"):
        selected = [observation for observation in observations
                    if observation["split"] == split]
        by_split[split] = {
            "observations": len(selected),
            "matched": sum(1 for observation in selected if observation["matched"]),
        }
    qualified = (evidence_eligible and bool(observations) and
                 matched == len(observations) and timing["reversed"] == 0 and
                 all(value["observations"] > 0 for value in by_split.values()))
    return {"name": name, "scope": scope, "qualified": qualified,
            "observations": len(observations), "matched": matched,
            "timing": timing, "timing_scope": TIMING_SCOPE,
            "by_split": by_split,
            "counterexamples": [observation for observation in observations
                                if not observation["matched"]],
            "timer_reversed": [observation for observation in observations
                               if any(position["timing"] == "reversed"
                                      for position in observation["positions"])]}


def analyze_measurements(points, measurements, sass, stderr_clean=None,
                         expected_sm_count=None):
    failures = []
    sequential = []
    batched = []
    summaries = []
    # Every declared point stays in the matrix. A point that cannot be
    # classified is retained and labelled, so the reported matrix is never a
    # silently shortened version of the declared one.
    for point in points:
        repetitions = measurements.get(point["id"], [])
        if len(repetitions) != REPETITIONS:
            reason = "%d of %d repetitions are present" % (len(repetitions),
                                                           REPETITIONS)
            failures.append("%s has %s" % (point["id"], reason))
            summaries.append(dict(point, classification="unclassified",
                                  reason=reason))
            continue
        point_failures = []
        for repetition, measurement in enumerate(repetitions):
            found, sequential_found, batched_found = verify_repetition(
                point, repetition, *measurement, expected_sm_count)
            point_failures.extend(found)
            sequential.extend(sequential_found)
            batched.extend(batched_found)
        failures.extend(point_failures)
        summaries.append(dict(
            point,
            classification="measured" if not point_failures else "unclassified",
            reason="" if not point_failures else point_failures[0]))
    evidence_eligible = (sass.get("eligible", False) and not failures and
                         stderr_clean is not False)
    sequential_report = relation_report(
        sequential, evidence_eligible,
        "one released slot supplies the next CTA", SEQUENTIAL_SCOPE)
    batched_report = relation_report(
        batched, evidence_eligible,
        "placement follows the last instrumented exit event, not command "
        "position", BATCHED_SCOPE)
    discriminating = sum(1 for observation in batched
                         if observation["discriminating"])
    command_rank_matches = sum(
        1 for observation in batched for position in observation["positions"]
        if position["command_rank_matched"])
    batched_report["discriminating"] = discriminating
    batched_report["command_rank_matches"] = command_rank_matches
    batched_report["completion_ordered"] = sum(
        1 for observation in batched if observation["completion_ordered"])
    batched_report["qualified"] = (
        batched_report["qualified"] and discriminating == len(batched) and
        batched_report["completion_ordered"] == len(batched)
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "kernel": KERNEL,
        "sass": sass,
        "matrix": summaries,
        "measurement": {"eligible": evidence_eligible,
                        "failures": failures,
                        "stderr_clean": stderr_clean,
                        "repetitions_per_point": REPETITIONS},
        "sequential_feedback": sequential_report,
        "batched_command_order_control": batched_report,
        "simulator_change": {
            "applied": False,
            "reason": "the campaign reports direct placement evidence only",
        },
    }


def timing_line(label, timing):
    return ("%s timing: `%d` strictly earlier, `%d` equal at timer resolution "
            "(inconclusive), `%d` reversed, of `%d` positions." %
            (label, timing["strictly_earlier"], timing["equal"],
             timing["reversed"], timing["positions"]))


def write_markdown(path, report):
    measurement = report["measurement"]
    sequential = report["sequential_feedback"]
    batched = report["batched_command_order_control"]
    unclassified = [point for point in report["matrix"]
                    if point["classification"] != "measured"]
    target_label = report.get("target_sku", report.get("architecture", "unknown"))
    lines = [
        "# %s CTA completion feedback campaign" % target_label, "",
        "Probe architecture: `%s`; expected SM count: `%s`." %
        (report.get("architecture", "unknown"),
         report.get("expected_sm_count", "unspecified")), "",
        "Measurement eligibility: `%s`." %
        ("pass" if measurement["eligible"] else "fail"), "",
        "Declared matrix points: `%d` measured, `%d` unclassified." %
        (len(report["matrix"]) - len(unclassified), len(unclassified)), "",
        "Probe stderr clean: `%s`." % measurement["stderr_clean"], "",
        "Sequential completion feedback: `%s` (%d/%d matched)." %
        ("qualified" if sequential["qualified"] else "not qualified",
         sequential["matched"], sequential["observations"]), "",
        sequential["scope"] + ".", "",
        timing_line("Sequential", sequential["timing"]), "",
        "Batched command-order control: `%s` (%d/%d batches matched)." %
        ("qualified" if batched["qualified"] else "not qualified",
         batched["matched"], batched["observations"]), "",
        "Batches whose completion order reverses command order: `%d/%d`." %
        (batched["discriminating"], batched["observations"]), "",
        "Batched positions matched by original command rank: `%d/%d`." %
        (batched["command_rank_matches"], batched["timing"]["positions"]), "",
        batched["scope"] + ".", "",
        timing_line("Batched", batched["timing"]), "",
        sequential["timing_scope"] + ".", "",
        "The analyzer does not change simulator placement.",
    ]
    if unclassified:
        lines.extend(["", "## Unclassified matrix points", ""] +
                     ["- `%s`: %s" % (point["id"], point["reason"])
                      for point in unclassified])
    if report["sass"].get("blockers"):
        lines.extend(["", "## SASS blockers", ""] +
                     ["- %s" % blocker for blocker in report["sass"]["blockers"]])
    if measurement["failures"]:
        lines.extend(["", "## Measurement failures", ""] +
                     ["- %s" % failure for failure in measurement["failures"]])
    if sequential["counterexamples"]:
        lines.extend(["", "## Sequential counterexamples", ""] +
                     ["- `%s`" % observation
                      for observation in sequential["counterexamples"]])
    if batched["counterexamples"]:
        lines.extend(["", "## Batched counterexamples", ""] +
                     ["- `%s`" % observation
                      for observation in batched["counterexamples"]])
    for label, relation in (("Sequential", sequential), ("Batched", batched)):
        if relation["timer_reversed"]:
            lines.extend(["", "## %s timer reversals" % label, ""] +
                         ["- `%s`" % observation
                          for observation in relation["timer_reversed"]])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def runs_are_clean(campaign):
    """Decide whether every recorded run exited zero and wrote no stderr.

    Returns None when the manifest predates stderr accounting, so an unchecked
    campaign is never reported as a checked one.
    """
    runs = campaign.get("runs")
    if not isinstance(runs, list) or not runs:
        return None
    if any("stderr_bytes" not in run for run in runs):
        return None
    return all(run.get("exit_code") == 0 and run["stderr_bytes"] == 0
               for run in runs)


def analyze_campaign(campaign_path, sass_path, output, architecture_override=None):
    campaign = json.loads(campaign_path.read_text(encoding="utf-8"))
    points = declared_points()
    if campaign.get("schema_version") != SCHEMA_VERSION or \
            campaign.get("points") != points or \
            campaign.get("repetitions") != REPETITIONS:
        raise CampaignError("campaign does not contain the predeclared matrix")
    root = campaign_path.parent
    measurements = {}
    for point in points:
        measurements[point["id"]] = [
            read_probe(root / point["id"] / ("repetition-%d.csv" % repetition))
            for repetition in range(REPETITIONS)
        ]
    target = campaign.get("target", {})
    manifest_architecture = target.get("architecture")
    if architecture_override is not None and manifest_architecture is not None and \
            architecture_override != manifest_architecture:
        raise CampaignError("analysis architecture %s disagrees with campaign target %s" %
                            (architecture_override, manifest_architecture))
    architecture = architecture_override or manifest_architecture or "sm_89"
    if architecture not in TARGET_PROFILES:
        raise CampaignError("campaign has unsupported architecture: %s" % architecture)
    expected_sm_count = target.get("expected_sm_count",
                                   TARGET_PROFILES[architecture]["sm_count"])
    report = analyze_measurements(points, measurements,
                                  inspect_sass(sass_path, architecture),
                                  runs_are_clean(campaign), expected_sm_count)
    report["architecture"] = architecture
    report["target_sku"] = target.get("sku", TARGET_PROFILES[architecture]["sku"])
    report["expected_sm_count"] = target.get("expected_sm_count",
                                              TARGET_PROFILES[architecture]["sm_count"])
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "analysis.json", report)
    write_markdown(output / "analysis.md", report)
    return report


def output_of(command, environment=None):
    completed = subprocess.run(command, check=False, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, text=True,
                               env=environment)
    if completed.returncode != 0:
        raise CampaignError("%s failed: %s" %
                            (" ".join(command), completed.stderr.strip()))
    return completed.stdout.strip()


def validate_target(device, environment, architecture="sm_89", sku=None,
                    expected_sm_count=None, raster_bundle_max=None):
    if architecture not in TARGET_PROFILES:
        raise CampaignError("unsupported probe architecture: %s" % architecture)
    profile = TARGET_PROFILES[architecture]
    expected_sku = sku or profile["sku"]
    if expected_sku != profile["sku"]:
        raise CampaignError("SKU %s is not compatible with %s" %
                            (expected_sku, architecture))
    fields = [field.strip() for field in output_of(
        ["nvidia-smi", "--id=%d" % device,
         "--query-gpu=name,compute_cap,driver_version",
         "--format=csv,noheader"], environment).split(",")]
    expected_name = profile["gpu_prefix"]
    if len(fields) != 3 or not fields[0].startswith(expected_name) or \
            fields[1] != profile["compute_capability"]:
        raise CampaignError("device %d is %r, expected %s cc %s" %
                            (device, fields, expected_name,
                             profile["compute_capability"]))
    return {"host": output_of(["hostname"], environment), "sku": expected_sku,
            "architecture": architecture, "device": device, "gpu": fields[0],
            "compute_capability": fields[1], "driver": fields[2],
            "expected_sm_count": expected_sm_count or profile["sm_count"],
            "raster_bundle_max": (raster_bundle_max
                                   if raster_bundle_max is not None
                                   else profile["raster_bundle_max"])}


def run_campaign(arguments):
    binary = arguments.binary.resolve()
    sass = arguments.sass.resolve()
    nvcc = arguments.nvcc.resolve()
    for path in (binary, sass, nvcc):
        if not path.is_file():
            raise CampaignError("required input is absent: %s" % path)
    if not os.access(binary, os.X_OK):
        raise CampaignError("CTA completion feedback probe is not executable")
    architecture = getattr(arguments, "architecture", "sm_89")
    sass_result = inspect_sass(sass, architecture)
    if not sass_result["eligible"]:
        raise CampaignError("retained SASS is ineligible: %s" %
                            "; ".join(sass_result["blockers"]))
    if arguments.output.exists():
        raise CampaignError("output directory already exists: %s" % arguments.output)
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = str(arguments.device)
    target = validate_target(arguments.device, environment, architecture,
                             getattr(arguments, "sku", None),
                             getattr(arguments, "expected_sm_count", None),
                             getattr(arguments, "raster_bundle_max", None))
    nvcc_version = output_of([str(nvcc), "--version"], environment)
    target["nvcc"] = str(nvcc)
    target["nvcc_version"] = nvcc_version.splitlines()[-1]

    arguments.output.mkdir(parents=True)
    copied_binary = arguments.output / "cta-completion-feedback-probe"
    copied_sass = arguments.output / "cta-completion-feedback-probe.sass"
    shutil.copy2(binary, copied_binary)
    shutil.copy2(sass, copied_sass)
    repository = Path(__file__).resolve().parent.parent
    shutil.copy2(repository / "microbench" / "cta_completion_feedback_probe.cu",
                 arguments.output / "cta_completion_feedback_probe.cu")
    shutil.copy2(Path(__file__).resolve(),
                 arguments.output / "cta-completion-feedback-campaign.py")
    (arguments.output / "nvcc-version.txt").write_text(
        nvcc_version + "\n", encoding="utf-8")
    write_json(arguments.output / "sass-check.json", sass_result)

    campaign = {"schema_version": SCHEMA_VERSION, "target": target,
                "points": declared_points(), "repetitions": REPETITIONS,
                "runs": []}
    for point in campaign["points"]:
        point_dir = arguments.output / point["id"]
        point_dir.mkdir()
        for repetition in range(REPETITIONS):
            command = [str(copied_binary), str(point["capacity"]),
                       str(point["steps"]), str(point["batch_size"]),
                       point["pattern"], str(point["delay_cycles"])]
            stdout_path = point_dir / ("repetition-%d.csv" % repetition)
            stderr_path = point_dir / ("repetition-%d.stderr" % repetition)
            began = time.monotonic()
            try:
                with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
                    completed = subprocess.run(
                        command, check=False, stdout=stdout, stderr=stderr,
                        env=environment, timeout=RUN_TIMEOUT_SECONDS)
            except subprocess.TimeoutExpired as problem:
                raise CampaignError("%s repetition %d timed out" %
                                    (point["id"], repetition)) from problem
            stderr_bytes = stderr_path.stat().st_size
            run = {"point": point["id"], "repetition": repetition,
                   "command": command, "exit_code": completed.returncode,
                   "stderr_bytes": stderr_bytes,
                   "wall_seconds": time.monotonic() - began}
            campaign["runs"].append(run)
            write_json(arguments.output / "campaign.json", campaign)
            if completed.returncode != 0:
                raise CampaignError("%s repetition %d returned %d" %
                                    (point["id"], repetition,
                                     completed.returncode))
            if stderr_bytes != 0:
                raise CampaignError("%s repetition %d wrote %d bytes to stderr" %
                                    (point["id"], repetition, stderr_bytes))
            read_probe(stdout_path)
    return analyze_campaign(arguments.output / "campaign.json", copied_sass,
                            arguments.output)


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    commands = result.add_subparsers(dest="action", required=True)
    analyze = commands.add_parser("analyze")
    analyze.add_argument("--campaign", type=Path, required=True)
    analyze.add_argument("--sass", type=Path, required=True)
    analyze.add_argument("--output", type=Path, required=True)
    analyze.add_argument("--architecture", choices=tuple(TARGET_PROFILES),
                         help="override the architecture when analyzing a legacy manifest")
    run = commands.add_parser("run")
    run.add_argument("--binary", type=Path, required=True)
    run.add_argument("--sass", type=Path, required=True)
    run.add_argument("--nvcc", type=Path, required=True)
    run.add_argument("--device", type=int, default=0)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--architecture", default="sm_89", choices=tuple(TARGET_PROFILES))
    run.add_argument("--sku", choices=("rtx4090", "a800"))
    run.add_argument("--expected-sm-count", type=int)
    run.add_argument("--raster-bundle-max", type=int)
    return result


def main(argv):
    arguments = parser().parse_args(argv[1:])
    try:
        report = (run_campaign(arguments) if arguments.action == "run" else
                  analyze_campaign(arguments.campaign, arguments.sass,
                                   arguments.output, arguments.architecture))
        sys.stdout.write(json.dumps(report, sort_keys=True) + "\n")
        return 0
    except (CampaignError, OSError, json.JSONDecodeError) as problem:
        sys.stderr.write("cta-completion-feedback-campaign: %s\n" % problem)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
