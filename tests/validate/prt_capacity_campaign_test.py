#!/usr/bin/env python3
"""Host-only qualification tests for the PRT hardware campaign."""

import importlib.util
from pathlib import Path
import sys
import tempfile


def load_campaign(path):
    spec = importlib.util.spec_from_file_location("prt_capacity_campaign", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def sass_function(symbol, scope):
    lines = ["\tFunction : %s" % symbol]
    lines.append("/*0000*/ LDG.E.%s R4, [R2.64] ;" % scope)
    lines.append("/*0010*/ BAR.SYNC 0 ;")
    lines.append("/*0020*/ CS2R R2, SR_CLOCKLO ;")
    address = 0x30
    for wave in range(4):
        lines.append("/*%04x*/ LDG.E.%s R4, [R2.64] ;" % (address, scope))
        address += 0x10
        if wave != 3:
            for _ in range(4):
                lines.append("/*%04x*/ IADD3 R8, R8, R9, RZ ;" % address)
                lines.append("/* 0x0000080000000000 */")
                address += 0x10
    lines.extend([
        "/*%04x*/ IADD3 R10, R10, R8, RZ ;" % address,
        "/*0300*/ BAR.SYNC 0 ;",
        "/*0310*/ BAR.SYNC 0 ;",
        "/*0320*/ CS2R R6, SR_CLOCKLO ;",
    ])
    return "\n".join(lines)


def valid_sass():
    return "\n".join([
        "arch = sm_89",
        sass_function("prt_capacity_l1", "STRONG.SM"),
        sass_function("prt_capacity_l2", "STRONG.GPU"),
        "",
    ])


def profile(module, mode, point, gate):
    metrics = {
        module.GATE_METRIC: gate,
        module.REQUEST_METRIC: 2 * point,
        module.L1_HIT_METRIC: point if mode == "l1" else 0,
        module.L1_MISS_METRIC: point if mode == "l1" else 2 * point,
        module.LTS_READ_METRIC: point if mode == "l1" else 2 * point,
        module.DRAM_READ_METRIC: point * 32,
    }
    return {
        "id": 0,
        "kernel": module.KERNELS[mode],
        "grid": "1,1,1",
        "block": "640,1,1",
        "metrics": metrics,
    }


def run(module, mode, point, gate, timing=100):
    return {
        "mode": mode,
        "point": point,
        "timing_samples": [
            {"repetition": repetition, "cycles": timing}
            for repetition in range(module.REPETITIONS)
        ],
        "profiles": [
            profile(module, mode, point, gate) for _ in range(module.REPETITIONS)
        ],
    }


def campaign(module, sass, gate_at_65=1, control_gate=0, timing_at_65=10000):
    runs = []
    for mode in module.MODES:
        for point in (63, 64, 65):
            gate = control_gate if mode == "l1" else (gate_at_65 if point == 65 else 0)
            timing = timing_at_65 if mode == "l2" and point == 65 else 100
            runs.append(run(module, mode, point, gate, timing))
    return {
        "schema_version": module.SCHEMA_VERSION,
        "candidate": 64,
        "points": [63, 64, 65],
        "sass": sass,
        "runs": runs,
    }


def main(argv):
    if len(argv) != 2:
        print("usage: prt_capacity_campaign_test.py CAMPAIGN_SCRIPT", file=sys.stderr)
        return 2
    module = load_campaign(Path(argv[1]))
    fatal_ncu = (Path(__file__).parents[1] / "fixtures" / "validate" /
                 "ncu_zero_exit_lock_error.stderr").read_text(encoding="utf-8")
    with tempfile.TemporaryDirectory() as directory:
        listing = Path(directory) / "probe.sass"
        listing.write_text(valid_sass(), encoding="utf-8")
        sass = module.inspect_sass(listing)
        check(sass["eligible"], "the retained-shape fixture should pass")

        wrong_scope = Path(directory) / "wrong-scope.sass"
        wrong_scope.write_text(valid_sass().replace("STRONG.GPU", "STRONG.SM"),
                               encoding="utf-8")
        check(not module.inspect_sass(wrong_scope)["eligible"],
              "the L2 path must retain GPU scope")

        short_gap = Path(directory) / "short-gap.sass"
        short_gap.write_text(valid_sass().replace(
            "/*0040*/ IADD3 R8, R8, R9, RZ ;",
            "/*0040*/ IADD3 R10, R8, R9, RZ ;"),
                             encoding="utf-8")
        check(not module.inspect_sass(short_gap)["eligible"],
              "each measured LDG gap must retain four dependent IADD3s")

        folded = Path(directory) / "folded.sass"
        folded.write_text(valid_sass().replace(
            "/*0040*/ IADD3 R8, R8, R9, RZ ;\n/* 0x0000080000000000 */\n", ""),
                          encoding="utf-8")
        check(not module.inspect_sass(folded)["eligible"],
              "an optimized build with a folded gap must remain build-ineligible")

        spilled = Path(directory) / "spilled.sass"
        spilled.write_text(valid_sass().replace(
            "/*0040*/ IADD3 R8, R8, R9, RZ ;", "/*0040*/ LDL R4, [R2] ;"),
                           encoding="utf-8")
        check(any("local-memory" in blocker for blocker in
                  module.inspect_sass(spilled)["blockers"]),
              "local-memory traffic must fail the SASS gate")

        o0_stall = Path(directory) / "o0-stall.sass"
        o0_stall.write_text(valid_sass().replace(
            "/* 0x0000080000000000 */", "/* 0x003fde0000000000 */", 1),
                            encoding="utf-8")
        check(any("control stall above" in blocker for blocker in
                  module.inspect_sass(o0_stall)["blockers"]),
              "O0-style 15-cycle gap scheduling must be build-ineligible")

        stall_five = Path(directory) / "stall-five.sass"
        stall_five.write_text(valid_sass().replace(
            "/* 0x0000080000000000 */", "/* 0x00000a0000000000 */", 1),
                              encoding="utf-8")
        check(any("control stall above" in blocker for blocker in
                  module.inspect_sass(stall_five)["blockers"]),
              "stall_count 5 must be rejected immediately above the boundary")

        no_encoding = Path(directory) / "no-encoding.sass"
        no_encoding.write_text(valid_sass().replace(
            "/* 0x0000080000000000 */", "", 1), encoding="utf-8")
        check(any("no retained control encoding" in blocker for blocker in
                  module.inspect_sass(no_encoding)["blockers"]),
              "a gap instruction without its control word must fail closed")

        cross_gap = Path(directory) / "cross-gap.sass"
        cross_gap.write_text(valid_sass().replace(
            "/*0090*/ IADD3 R8, R8, R9, RZ ;",
            "/*0090*/ IADD3 R8, R12, R9, RZ ;"), encoding="utf-8")
        check(any("register dependency chain" in blocker for blocker in
                  module.inspect_sass(cross_gap)["blockers"]),
              "a broken cross-gap dependency must be rejected")

        unconsumed = Path(directory) / "unconsumed.sass"
        unconsumed.write_text(valid_sass().replace(
            "IADD3 R10, R10, R8, RZ", "IADD3 R10, R10, R11, RZ"),
                              encoding="utf-8")
        check(any("does not consume the final gap result" in blocker for blocker in
                  module.inspect_sass(unconsumed)["blockers"]),
              "an unconsumed final gap chain must be rejected")

        one_clock = Path(directory) / "one-clock.sass"
        one_clock.write_text(valid_sass().replace(
            "CS2R R6, SR_CLOCKLO", "S2R R6, SR_CLOCKLO", 1), encoding="utf-8")
        check(any("clock reads" in blocker for blocker in
                  module.inspect_sass(one_clock)["blockers"]),
              "a region without exactly two clocks must be rejected")

        long_region = Path(directory) / "long-region.sass"
        extra = "\n".join("/*%04x*/ MOV R11, R11 ;" % (0x1000 + 0x10 * index)
                          for index in range(40))
        long_region.write_text(valid_sass().replace(
            "/*0120*/ LDG.E.STRONG.SM R4, [R2.64] ;",
            extra + "\n/*0120*/ LDG.E.STRONG.SM R4, [R2.64] ;"),
                               encoding="utf-8")
        check(any("above the build limit" in blocker for blocker in
                  module.inspect_sass(long_region)["blockers"]),
              "a measured issue span too close to L2 return must be rejected")

        backward = Path(directory) / "backward.sass"
        backward.write_text(valid_sass().replace(
            "/*0300*/ BAR.SYNC 0 ;", "/*02f0*/ BRA 0x30 ;\n/*0300*/ BAR.SYNC 0 ;"),
                            encoding="utf-8")
        check(any("backward branch" in blocker for blocker in
                  module.inspect_sass(backward)["blockers"]),
              "a measured loop must invalidate the static issue bound")

    eligible = module.evaluate_campaign(campaign(module, sass))
    check(eligible["eligible"], "a clean named-throttle 64/65 bracket should qualify")
    check(not eligible["timing_used_for_verdict"], "timing must not enter the verdict")

    timing_only = module.evaluate_campaign(campaign(module, sass, gate_at_65=0))
    check(not timing_only["eligible"], "a timing-only knee must be rejected")
    check(any("timing-only" in blocker for blocker in timing_only["blockers"]),
          "the timing-only rejection must be explicit")

    queue_confounded = module.evaluate_campaign(
        campaign(module, sass, gate_at_65=1, control_gate=1)
    )
    check(not queue_confounded["eligible"], "a throttled L1 control must be rejected")
    check(any("front LG queue" in blocker for blocker in queue_confounded["blockers"]),
          "the queue-confound reason must be named")

    early_campaign = campaign(module, sass)
    early_run = next(run for run in early_campaign["runs"]
                     if run["mode"] == "l2" and run["point"] == 64)
    for held in early_run["profiles"]:
        held["metrics"][module.GATE_METRIC] = 1
    early = module.evaluate_campaign(early_campaign)
    check(not early["eligible"], "throttle at or below 64 must be rejected")
    check(any("not a discrete boundary" in blocker for blocker in early["blockers"]),
          "the early-throttle reason must be named")

    partial_campaign = campaign(module, sass)
    partial_run = next(run for run in partial_campaign["runs"]
                       if run["mode"] == "l2" and run["point"] == 65)
    partial_run["profiles"][-1]["metrics"][module.GATE_METRIC] = 0
    partial = module.evaluate_campaign(partial_campaign)
    check(not partial["eligible"], "14/15 positive throttle samples must be rejected")

    absent_campaign = campaign(module, sass)
    del absent_campaign["runs"][-1]["profiles"][0]["metrics"][module.GATE_METRIC]
    absent = module.evaluate_campaign(absent_campaign)
    check(not absent["eligible"], "a missing named throttle metric must be rejected")

    bad_traffic_campaign = campaign(module, sass)
    bad_traffic_campaign["runs"][-1]["profiles"][0]["metrics"][module.DRAM_READ_METRIC] += 32
    bad_traffic = module.evaluate_campaign(bad_traffic_campaign)
    check(not bad_traffic["eligible"], "a measured request reaching DRAM must be rejected")

    bad_control_campaign = campaign(module, sass)
    bad_control_campaign["runs"][0]["profiles"][0]["metrics"][module.REQUEST_METRIC] -= 1
    bad_control = module.evaluate_campaign(bad_control_campaign)
    check(not bad_control["eligible"], "an inexact L1-control request count must be rejected")

    check(module.dimensions("(1,024, 1, 1)") == [1024, 1, 1],
          "digit-grouped NCU dimensions must parse as three values")
    try:
        module.parse_points("59:65")
        raise AssertionError("campaign accepted a point below the probe's 60 lower bound")
    except ValueError:
        pass
    try:
        module.parse_points("64:69")
        raise AssertionError("campaign accepted a point above the probe's 68 upper bound")
    except ValueError:
        pass
    with tempfile.TemporaryDirectory() as directory:
        output = Path(directory) / "probe.out"
        output.write_text("\n".join(
            "mode=l2 accesses=64 repetition=%d cycles=%d" % (index, 100 + index)
            for index in range(module.REPETITIONS)) + "\n", encoding="utf-8")
        check(len(module.parse_probe_output(output, "l2", 64)) == module.REPETITIONS,
              "direct-output parsing must retain all repetitions")

        ncu = Path(directory) / "profile.csv"
        ncu.write_text(
            '"ID","Kernel Name","Grid Size","Block Size","Metric Name","Metric Value"\n'
            '"0","prt_capacity_l2","1, 1, 1","1,024, 1, 1",'
            '"smsp__warps_issue_stalled_lg_throttle","0"\n'
            '"0","prt_capacity_l2","1, 1, 1","1,024, 1, 1",'
            '"l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum","1,024"\n',
            encoding="utf-8")
        profiles = module.parse_ncu_csv(ncu)
        check(len(profiles) == 1, "NCU rows with one ID must group into one profile")
        check(profiles[0]["metrics"][module.REQUEST_METRIC] == 1024,
              "digit-grouped NCU metric values must parse numerically")
        ncu.write_text(ncu.read_text(encoding="utf-8") + fatal_ncu, encoding="utf-8")
        try:
            module.parse_ncu_csv(ncu)
        except module.CampaignError as problem:
            check("fatal NCU output" in str(problem) and "lock directory" in str(problem),
                  "parseable PRT CSV did not retain the fatal NCU line")
        else:
            raise AssertionError("parseable PRT CSV with fatal NCU output was accepted")
        for name in ("profile.ncu.stdout", "profile.ncu.stderr"):
            stream = Path(directory) / name
            stream.write_text(fatal_ncu, encoding="utf-8")
            try:
                module.reject_fatal_ncu_output([stream])
            except module.CampaignError:
                pass
            else:
                raise AssertionError("fatal NCU output in %s was accepted" % name)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
