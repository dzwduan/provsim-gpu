#!/usr/bin/env python3
"""Collect and analyze a target-specific CTA/CWD placement matrix."""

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


KERNEL = "cta_mapping_probe"
THREADS_PER_CTA = 128
HOLD_CYCLES = 1_000_000
REPETITIONS = 3
RASTER_BUNDLE_MAX = 3

# The probe is intentionally run against one physical target at a time.  The
# profile only supplies an identity gate; it is not a timing or placement
# claim.  A caller can override the name and SM-count checks when bringing up a
# new SKU, but must record those values in the campaign manifest.
TARGET_PROFILES = {
    "sm_89": {"sku": "rtx4090", "compute_capability": "8.9",
              "gpu_prefix": "NVIDIA GeForce RTX 4090", "sm_count": 128,
              "raster_bundle_max": 3},
    "sm_80": {"sku": "a800", "compute_capability": "8.0",
              "gpu_prefix": "NVIDIA A800", "sm_count": 108,
              "raster_bundle_max": 2},
}

GRID_POINTS = [
    ("grid-384", "train", 384),
    ("grid-512", "holdout", 512),
    ("grid-768", "train", 768),
    ("grid-1024", "holdout", 1024),
    ("grid-1152", "train", 1152),
    ("grid-1280", "holdout", 1280),
    ("grid-1536", "train", 1536),
    ("grid-1664", "holdout", 1664),
    ("grid-1920", "train", 1920),
]

CAPACITY_POINTS = [
    ("capacity-12", "train", 12),
    ("capacity-8", "holdout", 8),
    ("capacity-6", "train", 6),
    ("capacity-4", "holdout", 4),
    ("capacity-3", "train", 3),
    ("capacity-2", "holdout", 2),
    ("capacity-1", "train", 1),
]


def declared_matrix():
    points = [{"id": name, "axis": "grid_total", "split": split,
               "grid_total": total, "resident_capacity": 12}
              for name, split, total in GRID_POINTS]
    points.extend({"id": name, "axis": "resident_capacity", "split": split,
                   "grid_total": 528, "resident_capacity": capacity}
                  for name, split, capacity in CAPACITY_POINTS)
    return points


class CampaignError(RuntimeError):
    pass


def write_json(path, value):
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")


def sass_check(path, architecture="sm_89"):
    text = path.read_text(encoding="utf-8")
    images = list(re.finditer(r"^\s*arch\s*=\s*(\S+)\s*$", text,
                              re.MULTILINE))
    selected_images = [image for image in images
                       if image.group(1) == architecture]
    if not selected_images and images:
        raise CampaignError("retained SASS has no %s image" % architecture)
    if selected_images:
        # cuobjdump commonly emits a PTX image followed by the ELF image for
        # the same architecture.  Select the image that actually retains the
        # probe function instead of assuming the first marker is executable.
        selected_text = None
        for selected in selected_images:
            image_end = next((image.start() for image in images
                              if image.start() > selected.start()), len(text))
            candidate = text[selected.end():image_end]
            if re.search(r"^\s*Function\s*:\s*" + re.escape(KERNEL) +
                         r"\s*$", candidate, re.MULTILINE):
                selected_text = candidate
                break
        if selected_text is None:
            raise CampaignError("%s image has no %s function" %
                                (architecture, KERNEL))
        text = selected_text
    marker = re.compile(r"^\s*Function\s*:\s*" + re.escape(KERNEL) + r"\s*$", re.MULTILINE)
    found = marker.search(text)
    if found is None:
        raise CampaignError("retained SASS has no %s function" % KERNEL)
    following = re.search(r"^\s*Function\s*:", text[found.end():], re.MULTILINE)
    end = found.end() + following.start() if following else len(text)
    lines = [line.strip() for line in text[found.end():end].splitlines() if line.strip()]

    def positions(fragment):
        return [index for index, line in enumerate(lines) if fragment in line]

    cta = {axis: positions("SR_CTAID.%s" % axis) for axis in ("X", "Y", "Z")}
    smid = positions("SR_VIRTUALSMID")
    timer = positions("SR_GLOBALTIMER")
    atomic = [index for index, line in enumerate(lines)
              if "ATOM" in line and ".ADD" in line]
    barriers = positions("BAR.SYNC")
    if any(len(indices) != 1 for indices in cta.values()):
        raise CampaignError("%s must retain one CTAID.X/Y/Z read" % KERNEL)
    if len(smid) != 2 or len(timer) != 2 or len(atomic) != 1 or len(barriers) != 2:
        raise CampaignError("%s must retain two SMID/timer reads, one ticket atomic, "
                            "and two barriers" % KERNEL)
    cta_last = max(indices[0] for indices in cta.values())
    if atomic[0] < smid[0]:
        entry_order = ["ticket_atomic", "smid_entry"]
    else:
        entry_order = ["smid_entry", "ticket_atomic"]
    ordered = (cta_last < min(atomic[0], smid[0]) and
               max(atomic[0], smid[0]) < timer[0] < barriers[0] < barriers[1] <
               smid[1] < timer[1])
    if not ordered:
        raise CampaignError("%s retained operations are not in the measured order" % KERNEL)
    return {"kernel": KERNEL, "architecture": architecture,
            "measured_order": (["ctaid"] + entry_order +
                               ["timer_entry", "barrier_entry", "barrier_exit",
                                "smid_exit", "timer_exit"]),
            "ctaid": {axis: lines[indices[0]] for axis, indices in cta.items()},
            "smid": [lines[index] for index in smid],
            "timer": [lines[index] for index in timer],
            "atomic": lines[atomic[0]],
            "barriers": [lines[index] for index in barriers]}


def read_metadata(line):
    if not line.startswith("# "):
        raise CampaignError("probe output has no metadata line")
    fields = {}
    try:
        for item in line[2:].strip().split():
            name, value = item.split("=", 1)
            fields[name] = int(value, 0)
    except (TypeError, ValueError) as problem:
        raise CampaignError("probe metadata is malformed") from problem
    required = {"schema", "grid_total", "threads_per_cta", "requested_capacity",
                "resident_capacity", "dynamic_shared_bytes", "sm_count", "hold_cycles"}
    if not required.issubset(fields) or fields["schema"] != 1:
        raise CampaignError("probe metadata is incomplete or has an unknown schema")
    return fields


def read_probe(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    metadata_line = next((line for line in lines if line.startswith("# ")), None)
    if metadata_line is None:
        raise CampaignError("probe output has no metadata: %s" % path)
    header = next((index for index, line in enumerate(lines)
                   if line.startswith("x,y,z,linear,sm_entry,")), None)
    if header is None:
        raise CampaignError("probe output has no stamp CSV header: %s" % path)
    rows = []
    for row in csv.DictReader(lines[header:]):
        if not row.get("linear"):
            continue
        try:
            rows.append({name: int(value, 0) for name, value in row.items()})
        except (TypeError, ValueError) as problem:
            raise CampaignError("probe stamp row is missing a numeric field") from problem
    return read_metadata(metadata_line), rows


def tpc_order(sm_count):
    return list(range(0, sm_count, 2)) + list(range(1, sm_count, 2))


def cyclic_rule(total, capacity, sm_count):
    del capacity
    order = tpc_order(sm_count)
    return [order[linear % sm_count] for linear in range(total)]


def balanced_segment(count, sm_count, extras_at_tail):
    order = tpc_order(sm_count)
    quotient, remainder = divmod(count, sm_count)
    quotas = [quotient] * sm_count
    if extras_at_tail:
        selected = range(sm_count - remainder, sm_count)
    else:
        selected = range(remainder)
    for index in selected:
        quotas[index] += 1
    result = []
    for smid, quota in zip(order, quotas):
        result.extend([smid] * quota)
    return result


def balanced_global_front_rule(total, capacity, sm_count):
    del capacity
    return balanced_segment(total, sm_count, False)


def balanced_waves_rule(total, capacity, sm_count, extras_at_tail):
    result = []
    wave_size = capacity * sm_count
    for began in range(0, total, wave_size):
        result.extend(balanced_segment(min(wave_size, total - began), sm_count,
                                       extras_at_tail))
    return result


def balanced_waves_front_rule(total, capacity, sm_count):
    return balanced_waves_rule(total, capacity, sm_count, False)


def balanced_waves_tail_rule(total, capacity, sm_count):
    return balanced_waves_rule(total, capacity, sm_count, True)


def resident_chunks_rule(total, capacity, sm_count):
    result = []
    order = tpc_order(sm_count)
    wave_size = capacity * sm_count
    for began in range(0, total, wave_size):
        remaining = min(wave_size, total - began)
        for smid in order:
            assigned = min(capacity, remaining)
            result.extend([smid] * assigned)
            remaining -= assigned
            if remaining == 0:
                break
    return result


def feedback_raster_bundle(total, capacity, sm_count,
                           raster_bundle_max=RASTER_BUNDLE_MAX):
    grid_share = (total + sm_count - 1) // sm_count
    return min(raster_bundle_max, capacity, max(1, grid_share - 1))


def bounded_feedback_rule(total, capacity, sm_count,
                          raster_bundle_max=RASTER_BUNDLE_MAX):
    order = tpc_order(sm_count)
    first_count = min(total, capacity * sm_count)
    quotient, remainder = divmod(first_count, sm_count)
    remaining = [quotient + (1 if rank < remainder else 0)
                 for rank in range(sm_count)]
    bundle = feedback_raster_bundle(total, capacity, sm_count,
                                    raster_bundle_max)
    result = []
    while len(result) < first_count:
        for rank, smid in enumerate(order):
            assigned = min(bundle, remaining[rank])
            result.extend([smid] * assigned)
            remaining[rank] -= assigned
    # The exact later-wave permutation is outside this bounded rule. A cyclic
    # suffix makes synthetic analyzer fixtures complete without claiming that
    # this suffix predicts hardware.
    result.extend(order[index % sm_count]
                  for index in range(total - first_count))
    return result


def bounded_feedback_failures(point, repetition, mapping, sm_count,
                              raster_bundle_max=RASTER_BUNDLE_MAX,
                              require_first_run=True):
    failures = []
    first_count = min(point["grid_total"], point["resident_capacity"] * sm_count)
    if len(mapping) < first_count or first_count == 0:
        return ["%s repetition %d has no complete first wave for bounded placement" %
                (point["id"], repetition)]
    first_wave = mapping[:first_count]
    order = tpc_order(sm_count)
    if first_wave[0] != order[0]:
        failures.append("%s repetition %d starts first-wave raster on SM %d, expected %d" %
                        (point["id"], repetition, first_wave[0], order[0]))
    runs = []
    began = 0
    for index in range(1, len(first_wave) + 1):
        if index == len(first_wave) or first_wave[index] != first_wave[began]:
            runs.append(index - began)
            began = index
    expected = feedback_raster_bundle(point["grid_total"],
                                      point["resident_capacity"], sm_count,
                                      raster_bundle_max)
    if not runs:
        failures.append("%s repetition %d has no first raster bundle" %
                        (point["id"], repetition))
    elif require_first_run and runs[0] != expected:
        failures.append("%s repetition %d has first raster bundle %s, expected %d" %
                        (point["id"], repetition, runs[0] if runs else None, expected))
    if runs and max(runs) > expected:
        failures.append("%s repetition %d has raster bundle %d above measured bound %d" %
                        (point["id"], repetition, max(runs), expected))
    return failures


CANDIDATES = {
    "tpc_cyclic": cyclic_rule,
    "balanced_global_front": balanced_global_front_rule,
    "balanced_waves_front": balanced_waves_front_rule,
    "balanced_waves_tail": balanced_waves_tail_rule,
    "resident_chunks": resident_chunks_rule,
}


def verify_repetition(point, repetition, metadata, rows, expected_sm_count=None):
    failures = []
    total = point["grid_total"]
    capacity = point["resident_capacity"]
    expected_meta = {"grid_total": total, "threads_per_cta": THREADS_PER_CTA,
                     "requested_capacity": capacity, "resident_capacity": capacity,
                     "hold_cycles": HOLD_CYCLES}
    for name, expected in expected_meta.items():
        if metadata.get(name) != expected:
            failures.append("%s repetition %d reports %s=%s, expected %s" %
                            (point["id"], repetition, name, metadata.get(name), expected))
    sm_count = metadata["sm_count"]
    if expected_sm_count is not None and sm_count != expected_sm_count:
        failures.append("%s repetition %d reports sm_count=%s, expected %s" %
                        (point["id"], repetition, sm_count, expected_sm_count))
    if len(rows) != total:
        failures.append("%s repetition %d has %d of %d CTA rows" %
                        (point["id"], repetition, len(rows), total))
        return failures, []
    rows = sorted(rows, key=lambda row: row["linear"])
    if [row["linear"] for row in rows] != list(range(total)):
        failures.append("%s repetition %d has non-consecutive linear CTA ids" %
                        (point["id"], repetition))
    if [row["ticket"] for row in sorted(rows, key=lambda row: row["ticket"])] != \
            list(range(total)):
        failures.append("%s repetition %d has missing or duplicate entry tickets" %
                        (point["id"], repetition))
    for row in rows:
        if row["x"] != row["linear"] or row["y"] != 0 or row["z"] != 0:
            failures.append("%s repetition %d has a non-1D CTA coordinate at %d" %
                            (point["id"], repetition, row["linear"]))
            break
        if row["migrated"] != 0 or row["sm_entry"] != row["sm_exit"]:
            failures.append("%s repetition %d migrates CTA %d" %
                            (point["id"], repetition, row["linear"]))
            break
        if not 0 <= row["sm_entry"] < sm_count:
            failures.append("%s repetition %d records invalid SM %d" %
                            (point["id"], repetition, row["sm_entry"]))
            break
        if row["timer_entry"] >= row["timer_exit"]:
            failures.append("%s repetition %d has a non-positive held interval" %
                            (point["id"], repetition))
            break

    first_count = min(total, capacity * sm_count)
    first_wave = [row for row in rows if row["ticket"] < first_count]
    if len(first_wave) == first_count:
        if sorted(row["linear"] for row in first_wave) != list(range(first_count)):
            failures.append("%s repetition %d first resident wave is not the "
                            "x-fastest CTA prefix" % (point["id"], repetition))
        if max(row["timer_entry"] for row in first_wave) >= \
                min(row["timer_exit"] for row in first_wave):
            failures.append("%s repetition %d retires a CTA before the first wave enters" %
                            (point["id"], repetition))
        counts = Counter(row["sm_entry"] for row in first_wave)
        quotient, remainder = divmod(first_count, sm_count)
        expected = sorted([quotient + 1] * remainder +
                          [quotient] * (sm_count - remainder))
        observed = sorted(counts.get(smid, 0) for smid in range(sm_count))
        if observed != expected:
            failures.append("%s repetition %d has an unbalanced first wave" %
                            (point["id"], repetition))
    return failures, [row["sm_entry"] for row in rows]


def mismatch(point, observed, predicted):
    differences = [index for index, values in enumerate(zip(observed, predicted))
                   if values[0] != values[1]]
    if not differences:
        return None
    first = differences[0]
    return {"point": point["id"], "axis": point["axis"],
            "grid_total": point["grid_total"],
            "resident_capacity": point["resident_capacity"],
            "first_cta": first, "observed": observed[first],
            "predicted": predicted[first], "differing_ctas": len(differences)}


def characterize_first_wave(point, mapping, sm_count):
    first_count = min(point["grid_total"], point["resident_capacity"] * sm_count)
    prefix = mapping[:first_count]
    order = tpc_order(sm_count)
    lane_of = {smid: position for position, smid in enumerate(order)}
    quotas = Counter(prefix)
    quota_vector = [quotas.get(smid, 0) for smid in order]
    floor_quota, remainder = divmod(first_count, sm_count)
    extra_positions = [position for position, quota in enumerate(quota_vector)
                       if quota > floor_quota]
    runs = []
    began = 0
    for index in range(1, len(prefix) + 1):
        if index == len(prefix) or prefix[index] != prefix[began]:
            smid = prefix[began]
            runs.append({"cta_begin": began, "cta_end_exclusive": index,
                         "count": index - began, "physical_sm": smid,
                         "lane_position": lane_of[smid]})
            began = index
    return {"id": point["id"], "axis": point["axis"], "split": point["split"],
            "grid_total": point["grid_total"],
            "resident_capacity": point["resident_capacity"],
            "first_count": first_count, "physical_sm_order": order,
            "physical_sm_quota_vector": quota_vector,
            "cta_to_lane_sequence": [lane_of[smid] for smid in prefix],
            "contiguous_runs": runs,
            "remainder": {"floor_quota": floor_quota,
                          "ctas_above_floor": remainder,
                          "lane_positions_above_floor": extra_positions,
                          "physical_sms_above_floor":
                              [order[position] for position in extra_positions]}}


def contiguous_run_lengths(sequence):
    """Return the lengths of contiguous equal-SM runs in an observed prefix."""
    if not sequence:
        return []
    runs = []
    began = 0
    for index in range(1, len(sequence) + 1):
        if index == len(sequence) or sequence[index] != sequence[began]:
            runs.append(index - began)
            began = index
    return runs


def summarize_first_wave_runs(points, measurements):
    """Retain per-repetition run bounds even when prefix order is unstable."""
    result = []
    for point in points:
        observations = []
        for repetition, measurement in enumerate(measurements.get(point["id"], [])):
            metadata, rows = measurement
            if not rows:
                continue
            first_count = min(point["grid_total"],
                              point["resident_capacity"] * metadata.get("sm_count", 0))
            first_rows = sorted((row for row in rows if row["ticket"] < first_count),
                                key=lambda row: row["linear"])
            if first_count <= 0 or len(first_rows) != first_count:
                continue
            runs = contiguous_run_lengths(
                [row["sm_entry"] for row in first_rows])
            if runs:
                observations.append({"repetition": repetition,
                                     "first_wave_count": first_count,
                                     "run_count": len(runs),
                                     "first_run": runs[0],
                                     "max_run": max(runs),
                                     "min_run": min(runs)})
        values = [observation["max_run"] for observation in observations]
        result.append({"id": point["id"], "axis": point["axis"],
                       "split": point["split"],
                       "observations": observations,
                       "max_run_min": min(values) if values else None,
                       "max_run_max": max(values) if values else None})
    return result


def analyze_measurements(points, measurements, sass, architecture="sm_89",
                         expected_sm_count=None, raster_bundle_max=None):
    if raster_bundle_max is None and architecture == "sm_89":
        raster_bundle_max = RASTER_BUNDLE_MAX
    gate_failures = []
    first_wave_determinism_failures = []
    complete_map_determinism_failures = []
    representative = {}
    summaries = []
    sm_counts = set()
    bounded_training_failures = []
    bounded_heldout_failures = []
    run_lengths = summarize_first_wave_runs(points, measurements)
    for point in points:
        summary = {"id": point["id"], "axis": point["axis"],
                   "split": point["split"], "grid_total": point["grid_total"],
                   "resident_capacity": point["resident_capacity"],
                   "first_wave_count": None,
                   "first_wave_deterministic": None,
                   "complete_map_deterministic": None,
                   "dynamic_shared_bytes": None}
        repetitions = measurements.get(point["id"], [])
        if len(repetitions) != REPETITIONS:
            failure = "%s has %d of %d repetitions" % \
                (point["id"], len(repetitions), REPETITIONS)
            gate_failures.append(failure)
            summaries.append(summary)
            continue
        mappings = []
        first_wave_mappings = []
        dynamic_sizes = set()
        point_gate_failures = []
        for index, (metadata, rows) in enumerate(repetitions):
            found, mapping = verify_repetition(point, index, metadata, rows,
                                               expected_sm_count)
            gate_failures.extend(found)
            point_gate_failures.extend(found)
            mappings.append(mapping)
            first_count = min(point["grid_total"],
                              point["resident_capacity"] * metadata["sm_count"])
            first_wave_mappings.append(mapping[:first_count])
            if raster_bundle_max is not None:
                bounded = bounded_feedback_failures(
                    point, index, mapping, metadata["sm_count"],
                    raster_bundle_max,
                    require_first_run=(architecture != "sm_80"))
                if point["split"] == "train":
                    bounded_training_failures.extend(bounded)
                else:
                    bounded_heldout_failures.extend(bounded)
            dynamic_sizes.add(metadata["dynamic_shared_bytes"])
            sm_counts.add(metadata["sm_count"])
        if len(dynamic_sizes) != 1:
            failure = "%s selected different dynamic shared sizes across repetitions" % \
                point["id"]
            gate_failures.append(failure)
            point_gate_failures.append(failure)
        first_wave_stable = None
        complete_map_stable = None
        if not point_gate_failures:
            first_wave_stable = not any(
                mapping != first_wave_mappings[0]
                for mapping in first_wave_mappings[1:])
            complete_map_stable = not any(
                mapping != mappings[0] for mapping in mappings[1:])
        if first_wave_stable is False:
            first_wave_determinism_failures.append(
                "%s first-wave prefix is not deterministic across repetitions" % point["id"])
        if complete_map_stable is False:
            complete_map_determinism_failures.append(
                "%s complete mapping is not deterministic across repetitions" % point["id"])
        if mappings:
            representative[point["id"]] = mappings[0]
        summary["first_wave_count"] = len(first_wave_mappings[0])
        summary["first_wave_deterministic"] = first_wave_stable
        summary["complete_map_deterministic"] = complete_map_stable
        summary["dynamic_shared_bytes"] = next(iter(dynamic_sizes)) \
            if len(dynamic_sizes) == 1 else None
        summaries.append(summary)
    if len(sm_counts) != 1:
        failure = "matrix repetitions do not report one SM count"
        gate_failures.append(failure)

    measurement_eligible = not gate_failures
    first_wave_eligible = measurement_eligible and not first_wave_determinism_failures
    complete_map_eligible = measurement_eligible and not complete_map_determinism_failures

    candidates = []
    accepted = []
    if complete_map_eligible:
        sm_count = next(iter(sm_counts))
        training = [point for point in points if point["split"] == "train"]
        heldout = [point for point in points if point["split"] == "holdout"]
        for name, rule in CANDIDATES.items():
            training_mismatches = []
            for point in training:
                predicted = rule(point["grid_total"], point["resident_capacity"], sm_count)
                found = mismatch(point, representative[point["id"]], predicted)
                if found:
                    training_mismatches.append(found)
            heldout_mismatches = []
            if not training_mismatches:
                for point in heldout:
                    predicted = rule(point["grid_total"], point["resident_capacity"], sm_count)
                    found = mismatch(point, representative[point["id"]], predicted)
                    if found:
                        heldout_mismatches.append(found)
            if training_mismatches:
                status = "rejected_on_training"
            elif heldout_mismatches:
                status = "rejected_on_heldout"
            else:
                status = "accepted_on_matrix"
                accepted.append(name)
            candidates.append({"name": name, "status": status,
                               "training_mismatches": training_mismatches,
                               "heldout_mismatches": heldout_mismatches})

    unique = accepted[0] if len(accepted) == 1 else None
    if not measurement_eligible:
        selection_reason = "measurement gates failed"
    elif not complete_map_eligible:
        selection_reason = "complete mappings are not deterministic across repetitions"
    elif not accepted:
        selection_reason = "no explicit rule predicts both training and held-out points"
    elif len(accepted) > 1:
        selection_reason = "multiple rules remain indistinguishable on the matrix"
    else:
        selection_reason = "%s uniquely predicts every declared point" % unique
    bounded_per_run_eligible = (raster_bundle_max is not None and
                                measurement_eligible and
                                not bounded_training_failures and
                                not bounded_heldout_failures)
    # SM80 direct observations establish a per-run envelope while larger
    # prefixes can vary in their exact CTA order. The envelope is deliberately
    # weaker than the deterministic first-wave claim used by the Ada model.
    bounded_eligible = (bounded_per_run_eligible and
                        (first_wave_eligible or architecture == "sm_80"))
    characterization = []
    if first_wave_eligible:
        sm_count = next(iter(sm_counts))
        characterization = [characterize_first_wave(
            point, representative[point["id"]], sm_count)
            for point in points if point["split"] == "train"]
    if expected_sm_count is not None:
        for summary in summaries:
            if summary["first_wave_count"] is not None:
                # The per-row gate below is added by verify_repetition through
                # the metadata supplied by the physical probe.  Keeping the
                # expected count in the report makes a mismatched target
                # visible even when no point reached characterization.
                summary["expected_sm_count"] = expected_sm_count
    return {"schema_version": 3, "kernel": KERNEL, "sass": sass,
            "architecture": architecture,
            "expected_sm_count": expected_sm_count,
            "matrix": summaries,
            "measurement_gates": {"eligible": measurement_eligible,
                                  "failures": gate_failures,
                                  "repetitions_per_point": REPETITIONS},
            "first_wave": {
                "eligible": first_wave_eligible,
                "measurement_failures": gate_failures,
                "determinism_failures": first_wave_determinism_failures,
                "stable_points": [item["id"] for item in summaries
                                  if item["first_wave_deterministic"] is True],
                "nondeterministic_points": [item["id"] for item in summaries
                                            if item["first_wave_deterministic"] is False],
                "unclassified_points": [item["id"] for item in summaries
                                        if item["first_wave_deterministic"] is None]},
            "complete_map": {
                "eligible": complete_map_eligible,
                "measurement_failures": gate_failures,
                "determinism_failures": complete_map_determinism_failures,
                "stable_points": [item["id"] for item in summaries
                                  if item["complete_map_deterministic"] is True],
                "nondeterministic_points": [item["id"] for item in summaries
                                            if item["complete_map_deterministic"] is False],
                "unclassified_points": [item["id"] for item in summaries
                                        if item["complete_map_deterministic"] is None]},
            "first_wave_characterization": {
                "eligible": first_wave_eligible,
                "scope": "training points only",
                "candidate_rule_evaluated": False,
                "points": characterization},
            "first_wave_run_lengths": run_lengths,
            "candidates": candidates,
            "selection": {"accepted_rules": accepted, "unique_rule": unique,
                          "eligible_on_matrix": unique is not None,
                          "gap_open": unique is None, "reason": selection_reason},
            "bounded_model": {
                "kind": "cwd_feedback",
                "raster_bundle_max": raster_bundle_max,
                "training_failures": bounded_training_failures,
                "heldout_failures": bounded_heldout_failures,
                "measurement_failures": gate_failures,
                "determinism_failures": first_wave_determinism_failures,
                "eligible": bounded_eligible,
                "per_run_eligible": bounded_per_run_eligible,
                "eligibility_basis":
                    ("per-run envelope; exact prefix may vary"
                     if architecture == "sm_80" else "deterministic prefix"),
                "scope": "first-wave bundle envelope",
                "later_wave_policy": "completion feedback is not observed by this probe",
                "reason": ("no target-specific bundle bound was validated"
                           if raster_bundle_max is None else "")},
            "methodology": {
                "first_wave_window_selected_after_complete_map_nondeterminism": True,
                "original_holdout_role":
                    "may screen future frozen candidates but cannot alone authorize a simulator change",
                "characterization_scope": "training points only"},
            "simulator_change": {"applied": False,
                                 "reason": "this experiment reports evidence only"}}


def write_markdown(path, report):
    gates = report["measurement_gates"]
    first_wave = report["first_wave"]
    complete_map = report["complete_map"]
    selection = report["selection"]
    target_label = report.get("target_sku", report.get("architecture", "unknown"))
    lines = ["# %s CTA/CWD matrix" % target_label, "",
             "- Probe architecture: `%s`; expected SM count: `%s`." %
             (report.get("architecture", "unknown"),
              report.get("expected_sm_count", "unspecified")),
             "- Points: `%d`, repetitions per point: `%d`." %
             (len(report["matrix"]), gates["repetitions_per_point"]),
             "- Measurement gates: `%s`." %
             ("pass" if gates["eligible"] else "fail"),
             "- First-wave determinism: `%s` (%d stable, %d nondeterministic, "
             "%d unclassified)." %
             ("eligible" if first_wave["eligible"] else "ineligible",
              len(first_wave["stable_points"]),
              len(first_wave["nondeterministic_points"]),
              len(first_wave["unclassified_points"])),
             "- Complete-map determinism: `%s` (%d stable, %d nondeterministic, "
             "%d unclassified)." %
             ("eligible" if complete_map["eligible"] else "ineligible",
              len(complete_map["stable_points"]),
              len(complete_map["nondeterministic_points"]),
              len(complete_map["unclassified_points"])),
             "- Accepted rules: `%s`." %
             (", ".join(selection["accepted_rules"]) or "none"),
             "- Open placement gap: `%s` - %s." %
             ("yes" if selection["gap_open"] else "no", selection["reason"]),
             "- Bounded feedback model: `%s`." %
             ("eligible" if report["bounded_model"]["eligible"] else "ineligible"),
             "- Bundle bound: `%s` (%s)." %
             (report["bounded_model"].get("raster_bundle_max", "none"),
              report["bounded_model"].get("reason", "validated")),
             "- Per-repetition run lengths: `first-wave-run-lengths.json`.",
             "- Analyzer mutates simulator placement: `no`.", "",
             "Candidate rules use only the declared microbenchmark matrix; no workload CTA "
             "array or timing error is an input.", "",
             "The first-wave window was selected after complete-map nondeterminism was "
             "observed. Original held-out points may screen a future frozen candidate, "
             "but cannot alone authorize a simulator change."]
    if gates["failures"]:
        lines.extend(["", "## Measurement-gate failures", ""] +
                     ["- %s" % failure for failure in gates["failures"]])
    if first_wave["determinism_failures"]:
        lines.extend(["", "## First-wave determinism failures", ""] +
                     ["- %s" % failure
                      for failure in first_wave["determinism_failures"]])
    if complete_map["determinism_failures"]:
        lines.extend(["", "## Complete-map determinism failures", ""] +
                     ["- %s" % failure
                      for failure in complete_map["determinism_failures"]])
    characterized = report["first_wave_characterization"]["points"]
    if characterized:
        lines.extend(["", "## Training-only first-wave characterization", "",
                      "Exact quota vectors, CTA-to-lane arrays, contiguous runs, and "
                      "remainder positions are retained in `analysis.json`.", "",
                      "| Point | First-wave CTAs | Runs | Maximum run | Remainder positions |",
                      "|---|---:|---:|---:|---|"])
        for point in characterized:
            runs = point["contiguous_runs"]
            positions = point["remainder"]["lane_positions_above_floor"]
            lines.append("| %s | %d | %d | %d | %s |" %
                         (point["id"], point["first_count"], len(runs),
                          max(run["count"] for run in runs),
                          ", ".join(str(position) for position in positions) or "none"))
    bounded_failures = (report["bounded_model"]["training_failures"] +
                        report["bounded_model"]["heldout_failures"])
    if bounded_failures:
        lines.extend(["", "## Bounded-model failures", ""] +
                     ["- %s" % failure for failure in bounded_failures])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def analyze_campaign(campaign_path, sass_path, output, architecture_override=None):
    campaign = json.loads(campaign_path.read_text(encoding="utf-8"))
    expected = declared_matrix()
    if campaign.get("schema_version") != 1 or campaign.get("points") != expected or \
            campaign.get("repetitions") != REPETITIONS:
        raise CampaignError("campaign does not contain the predeclared matrix")
    measurements = {}
    root = campaign_path.parent
    for point in expected:
        measurements[point["id"]] = []
        for repetition in range(REPETITIONS):
            path = root / point["id"] / ("repetition-%d.csv" % repetition)
            measurements[point["id"]].append(read_probe(path))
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
    raster_bundle_max = target.get("raster_bundle_max")
    report = analyze_measurements(expected, measurements,
                                   sass_check(sass_path, architecture),
                                   architecture, expected_sm_count,
                                   raster_bundle_max)
    report["target_sku"] = target.get("sku", TARGET_PROFILES[architecture]["sku"])
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "analysis.json", report)
    write_json(output / "first-wave-run-lengths.json",
               report["first_wave_run_lengths"])
    write_markdown(output / "analysis.md", report)
    return report


def output_of(command, environment=None):
    completed = subprocess.run(command, check=False, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, text=True, env=environment)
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
    query = ["nvidia-smi", "--id=%d" % device,
             "--query-gpu=name,compute_cap,driver_version", "--format=csv,noheader"]
    fields = [field.strip() for field in output_of(query, environment).split(",")]
    expected_name = profile["gpu_prefix"]
    if len(fields) != 3 or not fields[0].startswith(expected_name) or \
            fields[1] != profile["compute_capability"]:
        raise CampaignError("device %d is %r, expected %s cc %s" %
                            (device, fields, expected_name,
                             profile["compute_capability"]))
    return {"sku": expected_sku, "architecture": architecture,
            "device": device, "gpu": fields[0],
            "compute_capability": fields[1], "driver": fields[2],
            "expected_sm_count": expected_sm_count or profile["sm_count"],
            "raster_bundle_max": (raster_bundle_max
                                   if raster_bundle_max is not None
                                   else profile["raster_bundle_max"])}


def run_campaign(arguments):
    binary = arguments.binary.resolve()
    sass = arguments.sass.resolve()
    for path in (binary, sass):
        if not path.is_file():
            raise CampaignError("required input is absent: %s" % path)
    if not os.access(binary, os.X_OK):
        raise CampaignError("CTA mapping probe is not executable")
    architecture = getattr(arguments, "architecture", "sm_89")
    sass_result = sass_check(sass, architecture)
    if arguments.output.exists():
        raise CampaignError("output directory already exists: %s" % arguments.output)
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = str(arguments.device)
    target = validate_target(arguments.device, environment, architecture,
                             getattr(arguments, "sku", None),
                             getattr(arguments, "expected_sm_count", None),
                             getattr(arguments, "raster_bundle_max", None))

    arguments.output.mkdir(parents=True)
    copied_binary = arguments.output / "cta-mapping-probe"
    copied_sass = arguments.output / "cta-mapping-probe.sass"
    shutil.copy2(binary, copied_binary)
    shutil.copy2(sass, copied_sass)
    repository = Path(__file__).resolve().parent.parent
    shutil.copy2(repository / "microbench" / "cta_mapping_probe.cu",
                 arguments.output / "cta_mapping_probe.cu")
    shutil.copy2(Path(__file__).resolve(), arguments.output / "cta-mapping-campaign.py")
    write_json(arguments.output / "sass-check.json", sass_result)

    campaign = {"schema_version": 1, "target": target, "points": declared_matrix(),
                "repetitions": REPETITIONS, "threads_per_cta": THREADS_PER_CTA,
                "hold_cycles": HOLD_CYCLES, "runs": []}
    for point in campaign["points"]:
        point_dir = arguments.output / point["id"]
        point_dir.mkdir()
        for repetition in range(REPETITIONS):
            command = [str(copied_binary), str(point["grid_total"]), "1", "1",
                       str(THREADS_PER_CTA), "1", "1", str(HOLD_CYCLES),
                       str(point["resident_capacity"])]
            stdout_path = point_dir / ("repetition-%d.csv" % repetition)
            stderr_path = point_dir / ("repetition-%d.stderr" % repetition)
            began = time.monotonic()
            with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
                completed = subprocess.run(command, check=False, stdout=stdout,
                                           stderr=stderr, env=environment)
            run = {"point": point["id"], "repetition": repetition,
                   "command": command, "exit_code": completed.returncode,
                   "wall_seconds": time.monotonic() - began}
            campaign["runs"].append(run)
            write_json(arguments.output / "campaign.json", campaign)
            if completed.returncode != 0:
                raise CampaignError("%s repetition %d returned %d" %
                                    (point["id"], repetition, completed.returncode))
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
        if arguments.action == "run":
            report = run_campaign(arguments)
        else:
            report = analyze_campaign(arguments.campaign, arguments.sass, arguments.output,
                                      arguments.architecture)
        sys.stdout.write(json.dumps(report, sort_keys=True) + "\n")
        return 0
    except (CampaignError, OSError, json.JSONDecodeError) as problem:
        sys.stderr.write("cta-mapping-campaign: %s\n" % problem)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
