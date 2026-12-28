#!/usr/bin/env python3
"""Host-only checks for the CTA/CWD matrix analyzer."""

import argparse
import importlib.util
from pathlib import Path
import sys
import tempfile


def load_subject(path):
    specification = importlib.util.spec_from_file_location("cta_mapping_campaign", path)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def expect(condition, detail):
    if not condition:
        raise AssertionError(detail)


def point(name, axis, split, total, capacity):
    return {"id": name, "axis": axis, "split": split,
            "grid_total": total, "resident_capacity": capacity}


def rows_for(mapping, capacity, migrated=False):
    rows = []
    for linear, smid in enumerate(mapping):
        rows.append({"x": linear, "y": 0, "z": 0, "linear": linear,
                     "sm_entry": smid, "sm_exit": smid + (1 if migrated and linear == 0 else 0),
                     "migrated": 1 if migrated and linear == 0 else 0,
                     "ticket": linear, "timer_entry": linear,
                     "timer_exit": 10_000 + linear})
    metadata = {"schema": 1, "grid_total": len(mapping),
                "threads_per_cta": 128, "requested_capacity": capacity,
                "resident_capacity": capacity, "dynamic_shared_bytes": 0,
                "sm_count": 4, "hold_cycles": 1_000_000}
    return metadata, rows


def measurements(subject, points):
    held = {}
    for selected in points:
        mapping = subject.cyclic_rule(selected["grid_total"],
                                      selected["resident_capacity"], 4)
        held[selected["id"]] = [rows_for(mapping, selected["resident_capacity"])
                                for _ in range(subject.REPETITIONS)]
    return held


def main(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--subject", type=Path, required=True)
    parser.add_argument("--sass", type=Path, required=True)
    parser.add_argument("--source-order-sass", type=Path, required=True)
    arguments = parser.parse_args(argv[1:])
    subject = load_subject(arguments.subject)

    matrix = subject.declared_matrix()
    grid = [selected for selected in matrix if selected["axis"] == "grid_total"]
    capacity = [selected for selected in matrix if selected["axis"] ==
                "resident_capacity"]
    expect(len({selected["resident_capacity"] for selected in grid}) == 1,
           "grid-total axis changes resident capacity")
    expect(len({selected["grid_total"] for selected in capacity}) == 1,
           "resident-capacity axis changes grid total")
    expect({selected["split"] for selected in grid} == {"train", "holdout"},
           "grid-total axis has no fixed held-out points")
    expect({selected["split"] for selected in capacity} == {"train", "holdout"},
           "capacity axis has no fixed held-out points")

    points = [point("grid-train", "grid_total", "train", 7, 2),
              point("grid-held", "grid_total", "holdout", 9, 2),
              point("capacity-train", "resident_capacity", "train", 7, 2),
              point("capacity-held", "resident_capacity", "holdout", 7, 1)]
    held = measurements(subject, points)
    report = subject.analyze_measurements(points, held, {"kernel": subject.KERNEL})
    expect(report["measurement_gates"]["eligible"],
           "valid synthetic measurements failed a raw-data gate")
    expect("sass_check" not in report["measurement_gates"],
           "direct measurement analysis claimed that it ran the SASS gate")
    expect(report["first_wave"]["eligible"],
           "valid deterministic first waves were rejected")
    expect(report["complete_map"]["eligible"],
           "valid deterministic complete mappings were rejected")
    expect(report["selection"]["unique_rule"] == "tpc_cyclic",
           "the exact cyclic rule was not selected")
    expect(report["selection"]["eligible_on_matrix"],
           "an exact training and held-out rule was not matrix-eligible")
    expect(subject.feedback_raster_bundle(100, 4, 4, 4) == 4,
           "a target bundle bound above the legacy Ada value was truncated")
    expect(report["first_wave_run_lengths"][0]["max_run_max"] == 1,
           "per-repetition first-wave run lengths were not retained")
    interleaved = rows_for([0, 0, 2, 2, 1, 1, 3], 2)
    interleaved_rows = interleaved[1]
    for row, ticket in zip(interleaved_rows, [0, 2, 4, 6, 1, 3, 5]):
        row["ticket"] = ticket
    run_summary = subject.summarize_first_wave_runs(
        [point("interleaved", "grid_total", "train", 7, 2)],
        {"interleaved": [interleaved] * subject.REPETITIONS})
    expect(run_summary[0]["max_run_max"] == 2,
           "first-wave runs followed atomic ticket order instead of CTA order")
    expect(not report["simulator_change"]["applied"],
           "an analyzer result changed simulator placement")
    characterization = report["first_wave_characterization"]
    expect(characterization["candidate_rule_evaluated"] is False,
           "characterization evaluated a placement candidate")
    expect({entry["id"] for entry in characterization["points"]} ==
           {"grid-train", "capacity-train"},
           "training-only characterization included a held-out point")
    grid_characterization = next(entry for entry in characterization["points"]
                                 if entry["id"] == "grid-train")
    expect(grid_characterization["first_count"] == 7,
           "characterization reported the wrong first-wave size")
    expect(grid_characterization["physical_sm_order"] == [0, 2, 1, 3],
           "characterization lost measured physical lane order")
    expect(grid_characterization["physical_sm_quota_vector"] == [2, 2, 2, 1],
           "characterization reported the wrong physical-SM quotas")
    expect(grid_characterization["cta_to_lane_sequence"] == [0, 1, 2, 3, 0, 1, 2],
           "characterization reported the wrong CTA-to-lane positions")
    expect([run["count"] for run in grid_characterization["contiguous_runs"]] ==
           [1] * 7,
           "characterization reported the wrong contiguous run sequence")
    expect(grid_characterization["remainder"] == {
        "floor_quota": 1, "ctas_above_floor": 3,
        "lane_positions_above_floor": [0, 1, 2],
        "physical_sms_above_floor": [0, 2, 1]},
        "characterization reported the wrong observed remainder positions")
    expect(report["methodology"][
        "first_wave_window_selected_after_complete_map_nondeterminism"],
        "the post-observation first-wave rescoping debt was not reported")

    target_report = subject.analyze_measurements(
        points, measurements(subject, points), {"kernel": subject.KERNEL},
        architecture="sm_80", expected_sm_count=4, raster_bundle_max=2)
    expect(target_report["architecture"] == "sm_80" and
           target_report["bounded_model"]["raster_bundle_max"] == 2 and
           target_report["bounded_model"]["eligible"],
           "the target-specific bounded envelope was not accepted")

    mismatched_target = subject.analyze_measurements(
        points, held, {"kernel": subject.KERNEL}, expected_sm_count=5)
    expect(not mismatched_target["measurement_gates"]["eligible"] and
           any("expected 5" in failure
               for failure in mismatched_target["measurement_gates"]["failures"]),
           "an unexpected physical SM count remained eligible")

    held = measurements(subject, points)
    held["grid-held"].pop()
    report = subject.analyze_measurements(points, held, {"kernel": subject.KERNEL})
    expect([entry["id"] for entry in report["matrix"]] ==
           [selected["id"] for selected in points],
           "a point with a missing repetition disappeared from the matrix")
    missing = next(entry for entry in report["matrix"]
                   if entry["id"] == "grid-held")
    expect(missing["first_wave_deterministic"] is None and
           missing["complete_map_deterministic"] is None,
           "a point with incomplete repetitions received a determinism verdict")
    expect(report["first_wave"]["unclassified_points"] == ["grid-held"] and
           report["complete_map"]["unclassified_points"] == ["grid-held"],
           "a point with incomplete repetitions was not reported as unclassified")
    expect(len(report["first_wave"]["stable_points"]) +
           len(report["first_wave"]["nondeterministic_points"]) +
           len(report["first_wave"]["unclassified_points"]) == len(points),
           "first-wave partitions do not cover every declared point")
    expect(len(report["complete_map"]["stable_points"]) +
           len(report["complete_map"]["nondeterministic_points"]) +
           len(report["complete_map"]["unclassified_points"]) == len(points),
           "complete-map partitions do not cover every declared point")
    with tempfile.TemporaryDirectory() as directory_name:
        markdown = Path(directory_name) / "analysis.md"
        subject.write_markdown(markdown, report)
        expect("3 stable, 0 nondeterministic, 1 unclassified" in
               markdown.read_text(encoding="utf-8"),
               "generated Markdown omitted the unclassified point count")

    bounded_points = [point("bounded-train", "grid_total", "train", 7, 2),
                      point("bounded-held", "grid_total", "holdout", 9, 2)]
    bounded_measurements = {}
    for selected in bounded_points:
        mapping = subject.bounded_feedback_rule(
            selected["grid_total"], selected["resident_capacity"], 4)
        bounded_measurements[selected["id"]] = [
            rows_for(mapping, selected["resident_capacity"])
            for _ in range(subject.REPETITIONS)]
    bounded_report = subject.analyze_measurements(
        bounded_points, bounded_measurements, {"kernel": subject.KERNEL})
    expect(bounded_report["bounded_model"]["eligible"],
           "the bounded feedback model rejected valid training/held-out envelopes")
    expect(subject.feedback_raster_bundle(384, 12, 128) == 2,
           "the measured grid-384 bundle was not reproduced")
    expect(subject.feedback_raster_bundle(512, 12, 128) == 3,
           "the held-out grid-512 bundle was not reproduced")
    expect(subject.feedback_raster_bundle(528, 2, 128) == 2,
           "resident capacity did not bound the raster bundle")

    held = {name: [(metadata, [dict(row) for row in rows])
                   for metadata, rows in repetitions]
            for name, repetitions in bounded_measurements.items()}
    metadata, rows = held["bounded-held"][2]
    for index, smid in zip(range(2, 6), [1, 1, 2, 2]):
        rows[index]["sm_entry"] = smid
        rows[index]["sm_exit"] = smid
    held["bounded-held"][2] = (metadata, rows)
    report = subject.analyze_measurements(
        bounded_points, held, {"kernel": subject.KERNEL})
    expect(report["measurement_gates"]["eligible"],
           "a valid bounded first-wave permutation failed a per-run gate")
    expect(not report["bounded_model"]["eligible"],
           "bounded eligibility ignored first-wave cross-repetition determinism")
    expect(report["bounded_model"]["training_failures"] == [] and
           report["bounded_model"]["heldout_failures"] == [],
           "the determinism fixture unexpectedly failed a per-run bounded check")
    expect(report["bounded_model"]["determinism_failures"] == [
        "bounded-held first-wave prefix is not deterministic across repetitions"],
        "bounded eligibility did not report its first-wave determinism failure")

    held = measurements(subject, points)
    metadata, rows = held["capacity-held"][0]
    rows[0]["sm_entry"], rows[1]["sm_entry"] = rows[1]["sm_entry"], rows[0]["sm_entry"]
    rows[0]["sm_exit"], rows[1]["sm_exit"] = rows[0]["sm_entry"], rows[1]["sm_entry"]
    held["capacity-held"] = [(metadata, [dict(row) for row in rows])
                             for _ in range(subject.REPETITIONS)]
    report = subject.analyze_measurements(points, held, {"kernel": subject.KERNEL})
    cyclic = next(candidate for candidate in report["candidates"]
                  if candidate["name"] == "tpc_cyclic")
    expect(cyclic["status"] == "rejected_on_heldout",
           "a held-out mapping mismatch was accepted")
    expect(report["selection"]["gap_open"], "held-out rejection did not keep the gap open")

    held = {name: [(metadata, [dict(row) for row in rows])
                   for metadata, rows in repetitions]
            for name, repetitions in bounded_measurements.items()}
    metadata, rows = held["bounded-held"][2]
    rows[-1]["sm_entry"] = 2
    rows[-1]["sm_exit"] = 2
    held["bounded-held"][2] = (metadata, rows)
    report = subject.analyze_measurements(
        bounded_points, held, {"kernel": subject.KERNEL})
    expect(report["measurement_gates"]["eligible"],
           "a valid suffix variation failed a raw-data gate")
    expect(report["first_wave"]["eligible"],
           "suffix nondeterminism invalidated a stable first wave")
    expect(not report["complete_map"]["eligible"],
           "suffix nondeterminism left complete-map inference eligible")
    expect(report["bounded_model"]["eligible"],
           "suffix nondeterminism invalidated the existing bounded check")
    expect(report["complete_map"]["nondeterministic_points"] == ["bounded-held"],
           "the suffix-nondeterministic point was not isolated")
    expect(not report["candidates"],
           "exact complete-map candidates ran after complete-map determinism failed")
    expect({entry["id"] for entry in report["first_wave_characterization"]["points"]} ==
           {"bounded-train"},
           "suffix variation changed training-only characterization scope")

    held = measurements(subject, points)
    metadata, rows = held["grid-train"][2]
    rows[0]["sm_entry"], rows[1]["sm_entry"] = rows[1]["sm_entry"], rows[0]["sm_entry"]
    rows[0]["sm_exit"], rows[1]["sm_exit"] = rows[0]["sm_entry"], rows[1]["sm_entry"]
    held["grid-train"][2] = (metadata, rows)
    report = subject.analyze_measurements(points, held, {"kernel": subject.KERNEL})
    expect(report["measurement_gates"]["eligible"],
           "a balanced first-wave ordering change failed a raw-data gate")
    expect(not report["first_wave"]["eligible"],
           "non-deterministic first-wave repetitions remained eligible")
    expect(not report["complete_map"]["eligible"],
           "first-wave nondeterminism left complete mapping eligible")
    expect(not report["candidates"], "candidate rules ran after an eligibility failure")
    expect(not report["first_wave_characterization"]["points"],
           "characterization ran after first-wave determinism failed")
    determinism_failure = report["first_wave"]["determinism_failures"][0]
    with tempfile.TemporaryDirectory() as directory_name:
        markdown = Path(directory_name) / "analysis.md"
        subject.write_markdown(markdown, report)
        expect(markdown.read_text(encoding="utf-8").count(determinism_failure) == 1,
               "generated Markdown duplicated a first-wave determinism failure")

    held = measurements(subject, points)
    for metadata, rows in held["grid-train"]:
        rows[0]["sm_entry"] = rows[1]["sm_entry"]
        rows[0]["sm_exit"] = rows[0]["sm_entry"]
    report = subject.analyze_measurements(points, held, {"kernel": subject.KERNEL})
    expect(any("unbalanced first wave" in failure
               for failure in report["measurement_gates"]["failures"]),
           "an unbalanced first wave remained eligible")
    expect(not report["first_wave"]["eligible"],
           "an unbalanced first wave remained first-wave eligible")

    held = measurements(subject, points)
    mapping = subject.cyclic_rule(7, 2, 4)
    held["grid-train"][0] = rows_for(mapping, 2, migrated=True)
    report = subject.analyze_measurements(points, held, {"kernel": subject.KERNEL})
    expect(any("migrates CTA" in failure
               for failure in report["measurement_gates"]["failures"]),
           "an SM migration remained eligible")

    held = measurements(subject, points)
    held["grid-train"][0][1][1]["ticket"] = 0
    report = subject.analyze_measurements(points, held, {"kernel": subject.KERNEL})
    expect(any("missing or duplicate entry tickets" in failure
               for failure in report["measurement_gates"]["failures"]),
           "duplicate atomic tickets remained eligible")
    expect(not report["first_wave"]["eligible"],
           "a failed ticket gate left first-wave inference eligible")
    expect(not report["first_wave_characterization"]["points"],
           "characterization ran after a failed ticket gate")
    expect(not report["bounded_model"]["eligible"],
           "the bounded envelope ignored a failed measurement gate")
    measurement_failure = next(
        failure for failure in report["measurement_gates"]["failures"]
        if "missing or duplicate entry tickets" in failure)
    with tempfile.TemporaryDirectory() as directory_name:
        markdown = Path(directory_name) / "analysis.md"
        subject.write_markdown(markdown, report)
        expect(markdown.read_text(encoding="utf-8").count(measurement_failure) == 1,
               "generated Markdown duplicated a measurement-gate failure")

    held = measurements(subject, points)
    rows = held["grid-held"][0][1]
    rows[0]["ticket"], rows[-1]["ticket"] = rows[-1]["ticket"], rows[0]["ticket"]
    report = subject.analyze_measurements(points, held, {"kernel": subject.KERNEL})
    expect(any("first resident wave is not the x-fastest CTA prefix" in failure
               for failure in report["measurement_gates"]["failures"]),
           "a ticket-selected non-prefix resident wave remained eligible")
    expect(not report["first_wave"]["eligible"],
           "a non-prefix resident wave left first-wave inference eligible")
    expect(not report["first_wave_characterization"]["points"],
           "a non-prefix resident wave was characterized as an x-fastest prefix")

    held = measurements(subject, points)
    held["grid-train"][0][1][0]["timer_exit"] = 3
    report = subject.analyze_measurements(points, held, {"kernel": subject.KERNEL})
    expect(any("before the first wave enters" in failure
               for failure in report["measurement_gates"]["failures"]),
           "a non-overlapping first-ticket wave remained eligible")

    with tempfile.TemporaryDirectory() as directory_name:
        directory = Path(directory_name)
        listing = directory / "probe.sass"
        actual_sass = arguments.sass.read_text(encoding="utf-8")
        listing.write_text(actual_sass, encoding="utf-8")
        check = subject.sass_check(listing)
        expect(len(check["smid"]) == 2, "two ordered SMID reads were not retained")
        expect(check["measured_order"] == [
            "ctaid", "ticket_atomic", "smid_entry", "timer_entry",
            "barrier_entry", "barrier_exit", "smid_exit", "timer_exit"],
            "actual CUDA 12.6 operation order was not reported")
        source_check = subject.sass_check(arguments.source_order_sass)
        expect(source_check["measured_order"] == [
            "ctaid", "smid_entry", "ticket_atomic", "timer_entry",
            "barrier_entry", "barrier_exit", "smid_exit", "timer_exit"],
            "source-level entry SMID/atomic order was not retained as a valid alternative")

        sm80_listing = directory / "probe-sm80.sass"
        sm80_listing.write_text(actual_sass.replace("arch = sm_89", "arch = sm_80"),
                                encoding="utf-8")
        sm80_check = subject.sass_check(sm80_listing, "sm_80")
        expect(sm80_check["architecture"] == "sm_80",
               "target-specific SASS selection did not retain sm_80")
        try:
            subject.sass_check(listing, "sm_80")
        except subject.CampaignError:
            pass
        else:
            raise AssertionError("sm_89 listing was accepted for an sm_80 campaign")

        def swapped(first, second):
            first_line = next(line for line in actual_sass.splitlines() if first in line)
            second_line = next(line for line in actual_sass.splitlines() if second in line)
            return actual_sass.replace(first_line, "CTA_SASS_SWAP").replace(
                second_line, first_line).replace("CTA_SASS_SWAP", second_line)

        invalid_orders = [
            ("ATOMG.E.ADD", "SR_CTAID.X"),
            ("ATOMG.E.ADD", "/*0160*/"),
            ("SR_VIRTUALSMID", "SR_GLOBALTIMERLO"),
            ("/*0160*/", "/*01e0*/"),
            ("/*03a0*/", "/*0400*/"),
            ("/*0400*/", "/*0410*/"),
        ]
        for first, second in invalid_orders:
            listing.write_text(swapped(first, second), encoding="utf-8")
            try:
                subject.sass_check(listing)
            except subject.CampaignError:
                pass
            else:
                raise AssertionError("SASS gate accepted swapped %s / %s" %
                                     (first, second))

        output = directory / "probe.csv"
        metadata, rows = rows_for(subject.cyclic_rule(7, 2, 4), 2)
        with output.open("w", encoding="utf-8") as handle:
            handle.write("# " + " ".join("%s=%s" % item
                                           for item in metadata.items()) + "\n")
            handle.write("x,y,z,linear,sm_entry,sm_exit,migrated,ticket,"
                         "timer_entry,timer_exit\n")
            for row in rows:
                handle.write("{x},{y},{z},{linear},{sm_entry},{sm_exit},{migrated},"
                             "{ticket},{timer_entry},{timer_exit}\n".format(**row))
        parsed_metadata, parsed_rows = subject.read_probe(output)
        expect(parsed_metadata == metadata and parsed_rows == rows,
               "probe metadata/stamp CSV did not round trip")

    sys.stdout.write("cta-mapping-campaign: split determinism, characterization, "
                     "held-out and SASS checks pass\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
