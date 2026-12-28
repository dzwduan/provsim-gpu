#!/usr/bin/env python3
"""Host-only checks for the CTA completion feedback campaign."""

import argparse
import importlib.util
from pathlib import Path
import sys
import tempfile


def load_subject(path):
    specification = importlib.util.spec_from_file_location(
        "cta_completion_feedback_campaign", path)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def expect(condition, detail):
    if not condition:
        raise AssertionError(detail)


def point(name, split, capacity, steps, batch_size, pattern, delay_cycles):
    return {"id": name, "split": split, "capacity": capacity,
            "steps": steps, "batch_size": batch_size, "pattern": pattern,
            "delay_cycles": delay_cycles}


def measurement(subject, selected, sm_count=4, mismatched_step=None,
                timing=None, probe_fault=0, share_first_batch_sm=False):
    """Build one synthetic probe result.

    `timing` selects how each follower entry timestamp relates to its target
    exit timestamp: `strictly_earlier` (the default), `equal` to model the
    globaltimer sampling resolution, or `reversed` to model a sample that
    contradicts the relation.

    `share_first_batch_sm` puts the first batch's targets on one SM, which the
    hardware does above capacity one. The command-rank pairing then names the
    right SM by coincidence without explaining it.
    """
    capacity = selected["capacity"]
    steps = selected["steps"]
    first_wave = sm_count * capacity
    grid_total = first_wave + steps
    order = subject.release_order(selected["pattern"], first_wave, steps)
    offset = {"equal": 0, "reversed": -1}.get(timing, 1)
    stamps = []
    for ticket in range(grid_total):
        smid = (ticket // capacity) % sm_count
        stamps.append({"linear": ticket, "entry_ticket": ticket,
                       "sm_entry": smid, "sm_exit": smid,
                       "release_step": 0,
                       "completion_ticket": 0xFFFFFFFF,
                       "timer_entry": 10 + ticket, "timer_exit": 10_000})

    targets = []
    for index, target_ticket in enumerate(order):
        step = index + 1
        target = stamps[target_ticket]
        target["release_step"] = step
        targets.append(target)

    if share_first_batch_sm:
        # Swap with a non-target first-wave CTA already on the shared SM, so
        # the first wave keeps exactly `capacity` CTAs on every SM.
        home = targets[0]["sm_exit"]
        for target in targets[1:selected["batch_size"]]:
            partner = next(stamp for stamp in stamps[:first_wave]
                           if stamp["sm_exit"] == home
                           and stamp["release_step"] == 0)
            partner["sm_entry"] = target["sm_exit"]
            partner["sm_exit"] = target["sm_exit"]
            target["sm_entry"] = home
            target["sm_exit"] = home

    completion_order = []
    for begin in range(0, steps, selected["batch_size"]):
        batch = targets[begin:begin + selected["batch_size"]]
        completion_order.extend(reversed(batch) if selected["delay_cycles"] else batch)
    for completion_ticket, target in enumerate(completion_order):
        target["completion_ticket"] = completion_ticket
        target["timer_exit"] = 1_000 + 10 * completion_ticket
        follower = stamps[first_wave + completion_ticket]
        follower["sm_entry"] = target["sm_exit"]
        follower["sm_exit"] = follower["sm_entry"]
        if mismatched_step == target["release_step"]:
            follower["sm_entry"] = (follower["sm_entry"] + 1) % sm_count
            follower["sm_exit"] = follower["sm_entry"]
        follower["timer_entry"] = target["timer_exit"] + offset

    pairs = []
    for index, target in enumerate(targets):
        step = index + 1
        follower = stamps[first_wave + index]
        reused = target["sm_exit"] == follower["sm_entry"]
        pairs.append({
            "step": step,
            "batch": index // selected["batch_size"],
            "command_timer": 100 + step,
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
        })
    metadata = {
        "schema": subject.SCHEMA_VERSION,
        "requested_capacity": capacity,
        "resident_capacity": capacity,
        "dynamic_shared_bytes": 0,
        "sm_count": sm_count,
        "first_wave_ctas": first_wave,
        "grid_total": grid_total,
        "steps": steps,
        "batch_size": selected["batch_size"],
        "pattern": selected["pattern"],
        "completion_delay_cycles": selected["delay_cycles"],
        "probe_fault": probe_fault,
    }
    return metadata, stamps, pairs


def repeated(subject, selected, **arguments):
    return [measurement(subject, selected, **arguments)
            for _ in range(subject.REPETITIONS)]


def write_probe(path, subject, held):
    metadata, stamps, pairs = held
    with path.open("w", encoding="utf-8") as handle:
        handle.write("# " + " ".join("%s=%s" % item
                                      for item in metadata.items()) + "\n")
        handle.write("# stamps\n")
        handle.write(subject.STAMP_HEADER + "\n")
        for stamp in stamps:
            handle.write(("{linear},{entry_ticket},{sm_entry},{sm_exit},"
                          "{release_step},{completion_ticket},{timer_entry},"
                          "{timer_exit}\n").format(**stamp))
        handle.write("# pairs\n")
        handle.write(subject.PAIR_HEADER + "\n")
        for pair in pairs:
            handle.write(("{step},{batch},{command_timer},{target_ticket},"
                          "{target_linear},{target_sm_entry},{target_sm_exit},"
                          "{target_timer_exit},{target_completion_ticket},"
                          "{follower_ticket},{follower_linear},"
                          "{follower_sm_entry},{follower_timer_entry},"
                          "{reused_sm}\n").format(**pair))


def main(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--subject", type=Path, required=True)
    parser.add_argument("--sass", type=Path, required=True)
    arguments = parser.parse_args(argv[1:])
    subject = load_subject(arguments.subject)

    # The fixture is a trimmed excerpt of a CUDA 12.6 listing that keeps only
    # the instructions the gate reads. It is not the retained full listing.
    sass = subject.inspect_sass(arguments.sass)
    expect(sass["eligible"], "the CUDA 12.6 SASS gate excerpt was rejected")
    expect(sass["counts"]["add_atomics"] == 3,
           "entry, ready and completion atomics were not distinguished")
    expect(sass["counts"]["smid"] == 2,
           "entry and exit SMID reads were not retained")
    expect(sass["counts"]["clock"] == 2,
           "the completion-delay clock loop was not retained")

    points = [
        point("sequential-train", "training", 1, 2, 1, "spread", 0),
        point("batched-train", "training", 1, 2, 2, "alternating", 100),
        point("sequential-held", "heldout", 2, 2, 1, "descending", 0),
        point("batched-held", "heldout", 2, 2, 2, "spread", 100),
    ]
    measurements = {selected["id"]: repeated(subject, selected)
                    for selected in points}
    report = subject.analyze_measurements(points, measurements, sass, True)
    batched = report["batched_command_order_control"]
    expect(report["measurement"]["eligible"],
           "valid controlled measurements were rejected")
    expect(report["sequential_feedback"]["qualified"],
           "matching sequential feedback did not qualify")
    expect(batched["qualified"],
           "a matching batched command-order control did not qualify")
    expect(batched["discriminating"] == batched["observations"],
           "the batched control did not record reversed completion order")
    expect(batched["command_rank_matches"] == 0,
           "command-rank pairing was miscounted on fully reordered batches")
    expect(report["sequential_feedback"]["timing"]["strictly_earlier"] ==
           report["sequential_feedback"]["timing"]["positions"],
           "strictly earlier timer samples were not classified as such")
    expect(all(summary["classification"] == "measured"
               for summary in report["matrix"]),
           "complete matrix points were not classified as measured")
    expect(not report["simulator_change"]["applied"],
           "the evidence analyzer changed simulator behavior")

    # Equal target-exit and follower-entry samples are at the globaltimer
    # sampling resolution. They must be reported as inconclusive rather than
    # counted as strict ordering evidence, and must not by themselves block a
    # placement relation that matched.
    tied = {selected["id"]: repeated(subject, selected, timing="equal")
            for selected in points}
    report = subject.analyze_measurements(points, tied, sass, True)
    timing = report["sequential_feedback"]["timing"]
    expect(timing["equal"] == timing["positions"] and
           timing["strictly_earlier"] == 0,
           "tied timer samples were counted as strict ordering evidence")
    expect(timing["inconclusive_at_timer_resolution"] == timing["positions"],
           "tied timer samples were not reported as inconclusive")
    expect(report["sequential_feedback"]["qualified"],
           "timer resolution ties invalidated a matching placement relation")

    # A follower that enters before its target's exit stamp contradicts the
    # relation and must block it.
    inverted = {selected["id"]: repeated(subject, selected)
                for selected in points}
    inverted[points[0]["id"]][0] = measurement(subject, points[0],
                                               timing="reversed")
    report = subject.analyze_measurements(points, inverted, sass, True)
    expect(not report["sequential_feedback"]["qualified"],
           "a reversed timer sample still qualified the relation")
    expect(report["sequential_feedback"]["timing"]["reversed"] > 0 and
           report["sequential_feedback"]["timer_reversed"],
           "the reversed timer sample was not reported")

    # Without a rank delay a batch completes in command order, so it cannot
    # separate the two explanations and must not qualify.
    aligned_point = point("batched-aligned", "training", 1, 2, 2,
                          "alternating", 0)
    aligned_points = [points[0], aligned_point, points[2],
                      point("batched-aligned-held", "heldout", 2, 2, 2,
                            "spread", 0)]
    aligned = {selected["id"]: repeated(subject, selected)
               for selected in aligned_points}
    report = subject.analyze_measurements(aligned_points, aligned, sass, True)
    expect(report["measurement"]["eligible"],
           "a non-discriminating batch was mislabeled as invalid measurement")
    expect(report["batched_command_order_control"]["discriminating"] == 0,
           "command-ordered completion was reported as discriminating")
    expect(not report["batched_command_order_control"]["qualified"],
           "a batch that never reverses command order still qualified")

    # Two targets of one batch on a single SM make the command-rank pairing
    # coincide with the completion pairing. The count must be reported, and it
    # must not fail a campaign whose placement relation held.
    coincident = {selected["id"]: repeated(subject, selected)
                  for selected in points}
    coincident[points[3]["id"]] = [
        measurement(subject, points[3], share_first_batch_sm=True)
        for _ in range(subject.REPETITIONS)]
    report = subject.analyze_measurements(points, coincident, sass, True)
    expect(report["measurement"]["eligible"],
           "a shared batch SM was mislabeled as invalid measurement")
    expect(report["batched_command_order_control"]["command_rank_matches"] > 0,
           "a coincidental command-rank match was not counted")
    expect(report["batched_command_order_control"]["qualified"],
           "a coincidental command-rank match failed a matching relation")

    faulted = {selected["id"]: repeated(subject, selected)
               for selected in points}
    faulted[points[0]["id"]][0] = measurement(subject, points[0],
                                              probe_fault=1)
    report = subject.analyze_measurements(points, faulted, sass, True)
    expect(not report["measurement"]["eligible"],
           "a probe that reported a fault remained measurement-eligible")
    expect(any("probe fault" in failure
               for failure in report["measurement"]["failures"]),
           "a probe fault produced no diagnostic")

    short = {selected["id"]: repeated(subject, selected)
             for selected in points}
    short[points[1]["id"]] = short[points[1]["id"]][:-1]
    report = subject.analyze_measurements(points, short, sass, True)
    expect(len(report["matrix"]) == len(points),
           "a missing repetition silently shortened the declared matrix")
    expect(any(summary["id"] == points[1]["id"] and
               summary["classification"] == "unclassified"
               for summary in report["matrix"]),
           "an incomplete matrix point was not retained as unclassified")

    unchecked = {selected["id"]: repeated(subject, selected)
                 for selected in points}
    report = subject.analyze_measurements(points, unchecked, sass, False)
    expect(not report["measurement"]["eligible"],
           "a campaign with probe stderr output remained eligible")

    counterexample = {selected["id"]: repeated(subject, selected)
                      for selected in points}
    heldout = points[2]
    counterexample[heldout["id"]][0] = measurement(
        subject, heldout, mismatched_step=1)
    report = subject.analyze_measurements(points, counterexample, sass)
    expect(report["measurement"]["eligible"],
           "a placement counterexample was mislabeled as invalid measurement")
    expect(not report["sequential_feedback"]["qualified"],
           "a placement counterexample still qualified the relation")
    expect(len(report["sequential_feedback"]["counterexamples"]) == 1,
           "the placement counterexample was not reported exactly once")

    malformed = {selected["id"]: repeated(subject, selected)
                 for selected in points}
    malformed[points[0]["id"]][0][1][1]["entry_ticket"] = 0
    report = subject.analyze_measurements(points, malformed, sass)
    expect(not report["measurement"]["eligible"],
           "duplicate entry tickets remained measurement-eligible")
    expect(any("entry tickets" in failure
               for failure in report["measurement"]["failures"]),
           "duplicate entry tickets produced no diagnostic")

    unbalanced = {selected["id"]: repeated(subject, selected)
                  for selected in points}
    changed = unbalanced[points[0]["id"]][0][1][1]
    changed["sm_entry"] = 0
    changed["sm_exit"] = 0
    report = subject.analyze_measurements(points, unbalanced, sass)
    expect(any("fill every SM" in failure
               for failure in report["measurement"]["failures"]),
           "an unbalanced first wave remained eligible")

    with tempfile.TemporaryDirectory() as directory_name:
        directory = Path(directory_name)
        listing = directory / "probe.sass"
        actual = arguments.sass.read_text(encoding="utf-8")
        sm80_listing = directory / "probe-sm80.sass"
        sm80_listing.write_text(actual.replace("arch = sm_89", "arch = sm_80"),
                                encoding="utf-8")
        sm80_check = subject.inspect_sass(sm80_listing, "sm_80")
        expect(sm80_check["eligible"] and sm80_check["architecture"] == "sm_80",
               "target-specific completion SASS did not select sm_80")
        expect(not subject.inspect_sass(arguments.sass, "sm_80")["eligible"],
               "sm_89 completion SASS was accepted for sm_80")
        # The mutated instruction is not counted by any other rule, so the
        # spill blocker has to be the only reason this listing is rejected.
        listing.write_text(actual.replace(
            "/*0020*/ IMAD.MOV.U32 R1, RZ, RZ, c[0x0][0x28] ;",
            "/*0020*/ LDL R1, [R2] ;"), encoding="utf-8")
        spilled = subject.inspect_sass(listing)
        expect(spilled["blockers"] ==
               ["probe SASS contains local-memory spill traffic"],
               "local-memory spill traffic was not the isolated SASS blocker")

        listing.write_text(actual.replace(
            "/*0f10*/ CS2R R8, SR_GLOBALTIMERLO ;",
            "/*0f10*/ NOP ;"), encoding="utf-8")
        expect(not subject.inspect_sass(listing)["eligible"],
               "an exit stamp without its timer passed the SASS gate")

        listing.write_text(actual.replace(
            "/*0e90*/ @!P0 BRA 0xe40 ;",
            "/*0e90*/ NOP ;"), encoding="utf-8")
        expect(not subject.inspect_sass(listing)["eligible"],
               "a delay region without its clock-loop back edge passed")

        output = directory / "probe.csv"
        held = measurement(subject, points[0])
        write_probe(output, subject, held)
        expect(subject.read_probe(output) == held,
               "probe metadata, stamps and pairs did not round trip")

    sys.stdout.write(
        "cta-completion-feedback-campaign: SASS, schema and relation checks pass\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
