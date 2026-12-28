#!/usr/bin/env python3
"""Host-only evidence-gate tests for the uniform fallback campaign."""

import importlib.util
import copy
import json
from pathlib import Path
import sys
import tempfile


def load_campaign(path):
    spec = importlib.util.spec_from_file_location("uniform_fallback_campaign", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def instruction(address, text):
    return "/*%04x*/ %s ;" % (address, text)


def sass_function(symbol, target_base):
    target_spelling = target_base
    if target_base == "UISETP":
        target_spelling = "UISETP.LT.AND"
    lines = ["\tFunction : %s" % symbol]
    address = 0

    def emit(text):
        nonlocal address
        lines.append(instruction(address, text))
        address += 0x10

    emit("CS2R R2, SR_CLOCKLO")
    emit("UIADD3 UR4, UR4, 0x1, URZ")
    emit("UISETP.NE.AND UP0, UPT, UR4, 0x40, UPT")
    for _ in range(8):
        emit("UPOPC UR6, UR6")
    emit("CS2R R4, SR_CLOCKLO")
    emit("CS2R R8, SR_CLOCKLO")
    emit("UIADD3 UR4, UR4, 0x1, URZ")
    emit("UISETP.NE.AND UP0, UPT, UR4, 0x40, UPT")
    for _ in range(8):
        emit("%s UR8, UR8, UR9" % target_spelling)
        emit("UPOPC UR6, UR6")
    emit("CS2R R10, SR_CLOCKLO")
    return "\n".join(lines)


def valid_sass(scope):
    lines = ["arch = sm_89"]
    for form in scope["forms"]:
        for style in ("dependency", "throughput"):
            for passes in scope["fit_passes"] + [scope["heldout_passes"]]:
                lines.append(sass_function(
                    "uniform_%s_%s_%d" % (form["name"], style, passes),
                    form["sass_base"]
                ))
    return "\n".join(lines) + "\n"


def replace_in_function(text, symbol, before, after):
    marker = "Function : %s" % symbol
    start = text.index(marker)
    end = text.find("Function :", start + len(marker))
    if end < 0:
        end = len(text)
    body = text[start:end]
    changed = body.replace(before, after, 1)
    if changed == body:
        raise AssertionError("%s contains no %r" % (symbol, before))
    return text[:start] + changed + text[end:]


def fake_profile(module, form, style, passes, repetition):
    return {
        "id": repetition,
        "kernel": "uniform_%s_%s_%d" % (form, style, passes),
        "grid": "1, 1, 1",
        "block": "1, 1, 1",
        "metrics": {
            module.NCU_METRICS[0]: passes * 100 + repetition,
            module.NCU_METRICS[1]: passes * 200 + repetition,
        },
    }


def fake_campaign(module, scope, sass):
    runs = []
    points = scope["fit_passes"] + [scope["heldout_passes"]]
    for form in scope["forms"]:
        for style in module.STYLES:
            slope = (form["predicted_latency_cycles"] if style == "dependency"
                     else form["predicted_interval_cycles"])
            for passes in points:
                delta = 10 + int(slope * scope["target_sites_per_pass"] * passes)
                runs.append({
                    "form": form["name"],
                    "style": style,
                    "passes": passes,
                    "samples": [
                        {"repetition": repetition, "control_cycles": 100,
                         "target_cycles": 100 + delta, "delta_cycles": delta}
                        for repetition in range(scope["repetitions"])
                    ],
                    "profiles": [
                        fake_profile(module, form["name"], style, passes, repetition)
                        for repetition in range(scope["repetitions"])
                    ],
                })
    return {"schema_version": 1, "sass": sass, "runs": runs}


def main(argv):
    if len(argv) != 3:
        print("usage: uniform_fallback_campaign_test.py SCRIPT SCOPE", file=sys.stderr)
        return 2
    module = load_campaign(Path(argv[1]))
    scope = module.load_scope(Path(argv[2]))
    with tempfile.TemporaryDirectory() as directory:
        bad_scope = copy.deepcopy(scope)
        bad_scope["forms"][0]["predicted_latency_cycles"] = 99
        bad_scope_path = Path(directory) / "bad-scope.json"
        bad_scope_path.write_text(json.dumps(bad_scope), encoding="utf-8")
        try:
            module.load_scope(bad_scope_path)
            check(False, "a changed pre-hardware prediction must be rejected")
        except module.CampaignError:
            pass

        listing = Path(directory) / "uniform.sass"
        listing.write_text(valid_sass(scope), encoding="utf-8")
        sass = module.inspect_sass(listing, scope)
        check(all(entry["eligible"] for entry in sass["entries"].values()),
              "the exact-base SASS fixture should qualify every entry")
        check(all(set(entry["passes"]) == {"64", "128", "192"}
                  for entry in sass["entries"].values()),
              "each style must qualify separate compile-time pass symbols")

        missing_pass = Path(directory) / "missing-pass.sass"
        missing_pass.write_text(valid_sass(scope).replace(
            "Function : uniform_uimad_dependency_128",
            "Function : removed_uimad_dependency_128"), encoding="utf-8")
        missing_result = module.inspect_sass(missing_pass, scope)
        check(not missing_result["entries"]["uimad/dependency"]["eligible"] and
              any("uniform_uimad_dependency_128" in blocker for blocker in
                  missing_result["entries"]["uimad/dependency"]["blockers"]),
              "a missing compile-time pass symbol must block its style")
        check(missing_result["entries"]["uimad/throughput"]["eligible"],
              "a missing dependency pass must not block the paired throughput style")
        check(not any("different target opcode spellings" in blocker for blocker in
                      missing_result["entries"]["uimad/dependency"]["blockers"]),
              "a missing pass must not also claim that observed spellings differ")

        changed_spelling = Path(directory) / "changed-spelling.sass"
        changed_spelling.write_text(replace_in_function(
            valid_sass(scope), "uniform_uimad_dependency_128",
            "UIMAD UR8, UR8, UR9", "UIMAD.X UR8, UR8, UR9"), encoding="utf-8")
        spelling_result = module.inspect_sass(changed_spelling, scope)
        check(any("pass points retain different target opcode spellings" in blocker
                  for blocker in spelling_result["entries"]["uimad/dependency"]["blockers"]),
              "one pass retaining a different target spelling must block the style")
        check(spelling_result["entries"]["uimad/throughput"]["eligible"],
              "a dependency spelling mismatch must not block throughput qualification")

        contaminated = Path(directory) / "contaminated.sass"
        contaminated.write_text(
            valid_sass(scope).replace(
                "UIMAD UR8, UR8, UR9 ;",
                "UIMAD UR8, UR8, UR9 ;\n/*0ff0*/ UMOV UR12, UR8 ;",
                1),
            encoding="utf-8")
        contaminated_result = module.inspect_sass(contaminated, scope)
        check(not contaminated_result["entries"]["uimad/dependency"]["eligible"],
              "an extra uniform helper must block only the contaminated entry")
        check(contaminated_result["entries"]["uimad/throughput"]["eligible"],
              "the paired entry must remain independently qualified")

        short_clock = Path(directory) / "short-clock.sass"
        short_clock.write_text(valid_sass(scope).replace(
            "CS2R R2, SR_CLOCKLO", "S2R R2, SR_CLOCKLO", 1), encoding="utf-8")
        short_clock_result = module.inspect_sass(short_clock, scope)
        check(not short_clock_result["entries"]["s2ur/dependency"]["eligible"],
              "an entry with only three clocks must be rejected")

        memory_body = sass_function("memory_subject", "UIMAD").replace(
            "UIADD3 UR4, UR4, 0x1, URZ ;",
            "LDG.E R20, [R2.64] ;\n/*0fe0*/ UIADD3 UR4, UR4, 0x1, URZ ;")
        memory_result = module.inspect_entry(memory_body, "UIMAD", 8)
        check(not memory_result["eligible"],
              "matched memory instructions in both regions must still be rejected")

        clean_log = Path(directory) / "clean.log"
        clean_log.write_text("==PROF== Connected\n", encoding="utf-8")
        check(module.profiler_fatal_reason((clean_log,)) is None,
              "ordinary profiler output must pass")
        fatal_log = Path(directory) / "fatal.log"
        fatal_log.write_text("==ERROR== ERR_NVGPUCTRPERM\n", encoding="utf-8")
        check(module.profiler_fatal_reason((fatal_log,)) is not None,
              "==ERROR== must be fatal even when a caller reports exit zero")
        lock_log = Path(directory) / "lock.log"
        lock_log.write_text("Failed to open/create lock directory /tmp/nvidia\n",
                            encoding="utf-8")
        check(module.profiler_fatal_reason((lock_log,)) is not None,
              "an NCU lock-directory failure must be fatal")

        output = Path(directory) / "probe.out"
        output.write_text("\n".join(
            "form=uimad style=dependency passes=64 repetition=%d control_cycles=100 "
            "target_cycles=2148 delta_cycles=2048" % repetition
            for repetition in range(scope["repetitions"])) + "\n", encoding="utf-8")
        check(len(module.parse_probe_output(
            output, "uimad", "dependency", 64, scope["repetitions"])) ==
            scope["repetitions"], "direct-output parsing must retain all repetitions")

        ncu = Path(directory) / "ncu.csv"
        ncu.write_text(
            '"ID","Kernel Name","Grid Size","Block Size","Metric Name","Metric Value"\n'
            '"0","uniform_uimad_dependency","1, 1, 1","1, 1, 1",'
            '"smsp__inst_executed.sum","1,024"\n'
            '"0","uniform_uimad_dependency","1, 1, 1","1, 1, 1",'
            '"sm__cycles_elapsed.max","2,048"\n', encoding="utf-8")
        profiles = module.parse_ncu_csv(ncu)
        check(profiles[0]["metrics"][module.NCU_METRICS[0]] == 1024,
              "digit-grouped NCU values must parse numerically")
        malformed = Path(directory) / "malformed.csv"
        malformed.write_text('"ID","Kernel Name"\n"0","kernel"\n', encoding="utf-8")
        try:
            module.parse_ncu_csv(malformed)
            check(False, "a missing NCU column must raise CampaignError")
        except module.CampaignError:
            pass

    campaign = fake_campaign(module, scope, sass)
    verdict = module.evaluate_campaign(campaign, scope)
    check(len(verdict["eligible_base_opcodes"]) == 8,
          "clean fit and held-out data should qualify all eight exact bases")
    check(not verdict["pipe_wide_override_eligible"],
          "no exact-base result may promote the generic uniform pipe")

    fatal_campaign = fake_campaign(module, scope, sass)
    fatal_campaign["fatal_profiler_output"] = "ncu.stderr: ==ERROR== lock failed"
    fatal_verdict = module.evaluate_campaign(fatal_campaign, scope)
    check(not fatal_verdict["eligible_base_opcodes"],
          "fatal profiler output must invalidate already collected opcode entries")

    spelling_campaign = fake_campaign(module, scope, copy.deepcopy(sass))
    spelling_campaign["sass"]["entries"]["uimad/throughput"]["extra_spellings"] = [
        "UIMAD.X"
    ] * 8
    spelling_verdict = module.evaluate_campaign(spelling_campaign, scope)
    spelling_uimad = next(form for form in spelling_verdict["forms"]
                          if form["name"] == "uimad")
    check(not spelling_uimad["override_eligible"],
          "dependency and throughput spelling mismatch must block the base")

    spread_campaign = fake_campaign(module, scope, sass)
    spread_run = next(run for run in spread_campaign["runs"]
                      if run["form"] == "ushf" and run["style"] == "throughput" and
                      run["passes"] == 128)
    spread_run["samples"][0]["target_cycles"] += 20
    spread_run["samples"][0]["delta_cycles"] += 20
    spread_verdict = module.evaluate_campaign(spread_campaign, scope)
    spread_ushf = next(form for form in spread_verdict["forms"] if form["name"] == "ushf")
    check(any("spread limit" in blocker for blocker in spread_ushf["blockers"]),
          "per-repetition slope instability must be explicit")

    nonpositive_campaign = fake_campaign(module, scope, sass)
    nonpositive_run = next(run for run in nonpositive_campaign["runs"]
                           if run["form"] == "usel" and run["style"] == "dependency" and
                           run["passes"] == 64)
    nonpositive_run["samples"][0]["target_cycles"] = 100
    nonpositive_run["samples"][0]["delta_cycles"] = 0
    nonpositive_verdict = module.evaluate_campaign(nonpositive_campaign, scope)
    nonpositive_usel = next(form for form in nonpositive_verdict["forms"]
                            if form["name"] == "usel")
    check(not nonpositive_usel["override_eligible"],
          "a non-positive target-control delta must block that base")

    fractional_campaign = fake_campaign(module, scope, sass)
    for run in fractional_campaign["runs"]:
        if run["form"] != "ulea" or run["style"] != "dependency":
            continue
        delta = 10 + int(3.5 * scope["target_sites_per_pass"] * run["passes"])
        for sample in run["samples"]:
            sample["target_cycles"] = sample["control_cycles"] + delta
            sample["delta_cycles"] = delta
    fractional_verdict = module.evaluate_campaign(fractional_campaign, scope)
    fractional_ulea = next(form for form in fractional_verdict["forms"]
                           if form["name"] == "ulea")
    check(not fractional_ulea["override_eligible"],
          "a stable fractional dependency slope cannot become an integer latency override")

    heldout_run = next(run for run in campaign["runs"]
                       if run["form"] == "uimad" and run["style"] == "dependency" and
                       run["passes"] == scope["heldout_passes"])
    heldout_run["samples"][0]["target_cycles"] += 10
    heldout_run["samples"][0]["delta_cycles"] += 10
    bad_heldout = module.evaluate_campaign(campaign, scope)
    uimad = next(form for form in bad_heldout["forms"] if form["name"] == "uimad")
    check(not uimad["override_eligible"], "a missed held-out prediction must block UIMAD")
    check(80 in bad_heldout["eligible_base_opcodes"],
          "one failed opcode must not block independently qualified S2UR")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
