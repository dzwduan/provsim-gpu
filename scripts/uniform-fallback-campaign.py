#!/usr/bin/env python3
"""Run and qualify exact-base RTX 4090 uniform fallback measurements."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys


SCHEMA_VERSION = 1
STYLES = ("dependency", "throughput")
NCU_METRICS = ("smsp__inst_executed.sum", "sm__cycles_elapsed.max")
UNIFORM_BASES = {
    "R2UR", "S2UR", "UFLO", "UIADD3", "UIMAD", "UISETP", "ULDC", "ULEA",
    "ULOP3", "UMOV", "UPLOP3", "UPOPC", "UPRMT", "USEL", "USHF", "VOTEU",
}
MEMORY_BASES = {"LDG", "LDL", "LDS", "STG", "STL", "STS", "ATOM", "ATOMS", "RED"}


class CampaignError(RuntimeError):
    pass


def load_json(path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_scope(path):
    scope = load_json(path)
    if scope.get("schema_version") != 1:
        raise CampaignError("scope schema_version must be 1")
    forms = scope.get("forms")
    if not isinstance(forms, list) or len(forms) != 8:
        raise CampaignError("scope must contain the eight fallback forms")
    names = [form.get("name") for form in forms]
    bases = [form.get("base_opcode") for form in forms]
    sass = [form.get("sass_base") for form in forms]
    if any(not name for name in names) or len(set(names)) != len(names):
        raise CampaignError("scope form names must be non-empty and unique")
    if any(not isinstance(base, int) for base in bases) or len(set(bases)) != len(bases):
        raise CampaignError("scope base opcodes must be unique integers")
    if any(base not in UNIFORM_BASES for base in sass):
        raise CampaignError("scope names a non-uniform SASS base")
    if any(form.get("predicted_latency_cycles") != 4 or
           form.get("predicted_interval_cycles") != 1 for form in forms):
        raise CampaignError("scope predictions must remain fixed at latency 4 and interval 1")
    fit = scope.get("fit_passes")
    heldout = scope.get("heldout_passes")
    if fit != [64, 128] or heldout != 192:
        raise CampaignError("scope must fix 64/128 fit points and held-out point 192")
    if scope.get("target_sites_per_pass") != 8 or scope.get("repetitions") != 15:
        raise CampaignError("scope must fix eight sites and fifteen repetitions")
    if scope.get("latency_integer_tolerance_cycles_per_op") != 0.02:
        raise CampaignError("scope must fix the dependency integer tolerance at 0.02")
    return scope


def numeric_metric(text):
    cleaned = text.replace(",", "").strip()
    try:
        value = float(cleaned)
    except ValueError:
        return cleaned
    return int(value) if value.is_integer() else value


def parse_ncu_csv(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    first = next((index for index, line in enumerate(lines) if line.startswith('"ID"')), None)
    if first is None:
        raise CampaignError("NCU output has no CSV header: %s" % path)
    reader = csv.DictReader(lines[first:])
    required = {"ID", "Kernel Name", "Grid Size", "Block Size", "Metric Name",
                "Metric Value"}
    missing = required - set(reader.fieldnames or [])
    if missing:
        raise CampaignError("NCU CSV is missing column(s): %s" % ", ".join(sorted(missing)))
    profiles = []
    by_id = {}
    for row in reader:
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


def parse_probe_output(path, form, style, passes, repetitions):
    pattern = re.compile(
        r"^form=([a-z0-9]+) style=(dependency|throughput) passes=([0-9]+) "
        r"repetition=([0-9]+) control_cycles=([0-9]+) target_cycles=([0-9]+) "
        r"delta_cycles=(-?[0-9]+)$"
    )
    samples = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        match = pattern.match(raw.strip())
        if not match:
            continue
        if match.group(1) != form or match.group(2) != style or int(match.group(3)) != passes:
            raise CampaignError("probe output identifies the wrong entry: %s" % raw)
        control = int(match.group(5))
        target = int(match.group(6))
        delta = int(match.group(7))
        if target - control != delta:
            raise CampaignError("probe output carries an inconsistent delta: %s" % raw)
        samples.append({
            "repetition": int(match.group(4)),
            "control_cycles": control,
            "target_cycles": target,
            "delta_cycles": delta,
        })
    if [sample["repetition"] for sample in samples] != list(range(repetitions)):
        raise CampaignError("%s/%s/%d did not emit repetitions 0..%d" %
                            (form, style, passes, repetitions - 1))
    return samples


def profiler_fatal_reason(paths):
    lock_failure = re.compile(
        r"Failed to (?:open/create|open|create) lock directory", re.IGNORECASE
    )
    for path in paths:
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if "==ERROR==" in line or lock_failure.search(line):
                return "%s: %s" % (path.name, line.strip())
    return None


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
        if stripped.startswith("Function :"):
            symbol = stripped.split(":", 1)[1].strip()
            current = symbol if architecture == "sm_89" else None
            if current is not None:
                functions[current] = []
            continue
        if current is not None:
            functions[current].append(raw)
    return {symbol: "\n".join(lines) for symbol, lines in functions.items()}


def instruction_text(line):
    stripped = line.strip()
    if not stripped.startswith("/*"):
        return None
    close = stripped.find("*/")
    if close < 0:
        return None
    text = stripped[close + 2:].strip()
    encoding = text.rfind("/*")
    if encoding >= 0:
        text = text[:encoding].strip()
    if not text:
        return None
    return text[:-1].strip() if text.endswith(";") else text


def opcode_token(instruction):
    parts = instruction.split()
    if not parts:
        return ""
    return parts[1] if parts[0].startswith("@") and len(parts) > 1 else parts[0]


def opcode_base(instruction):
    return opcode_token(instruction).split(".", 1)[0]


def inspect_entry(body, target_base, expected_sites):
    instructions = [instruction_text(line) for line in body.splitlines()]
    instructions = [instruction for instruction in instructions if instruction]
    clocks = [index for index, instruction in enumerate(instructions)
              if opcode_base(instruction) == "CS2R" and
              ("SR_CLOCKLO" in instruction or "SR_GLOBALTIMERLO" in instruction)]
    blockers = []
    if len(clocks) != 4:
        blockers.append("has %d clock reads, expected four" % len(clocks))
        return {"eligible": False, "blockers": blockers, "extra_spellings": []}
    control = instructions[clocks[0] + 1:clocks[1]]
    target = instructions[clocks[2] + 1:clocks[3]]
    if clocks[1] >= clocks[2]:
        blockers.append("control and target clock pairs overlap")
    control_opcodes = Counter(opcode_token(instruction) for instruction in control)
    target_opcodes = Counter(opcode_token(instruction) for instruction in target)
    control_target = Counter(token for token, count in control_opcodes.items()
                             for _ in range(count) if token.split(".", 1)[0] == target_base)
    measured_target = Counter(token for token, count in target_opcodes.items()
                              for _ in range(count) if token.split(".", 1)[0] == target_base)
    extra = measured_target - control_target
    missing = control_target - measured_target
    if sum(extra.values()) != expected_sites or missing:
        blockers.append("target region does not add exactly %d %s sites" %
                        (expected_sites, target_base))
    normalized_target = target_opcodes - extra
    if normalized_target != control_opcodes:
        added = normalized_target - control_opcodes
        removed = control_opcodes - normalized_target
        detail = []
        if added:
            detail.append("extra %s" % dict(added))
        if removed:
            detail.append("missing %s" % dict(removed))
        blockers.append("non-target opcode spellings differ: %s" % "; ".join(detail))
    for label, region in (("control", control), ("target", target)):
        memory = [opcode_token(instruction) for instruction in region
                  if opcode_base(instruction) in MEMORY_BASES]
        if memory:
            blockers.append("%s region contains memory opcode(s): %s" %
                            (label, ", ".join(memory)))
    return {
        "eligible": not blockers,
        "blockers": blockers,
        "extra_spellings": sorted(extra.elements()),
        "control_instruction_count": len(control),
        "target_instruction_count": len(target),
    }


def inspect_sass(path, scope):
    functions = sass_functions(path.read_text(encoding="utf-8"))
    entries = {}
    expected_sites = scope["target_sites_per_pass"]
    pass_points = scope["fit_passes"] + [scope["heldout_passes"]]
    for form in scope["forms"]:
        for style in STYLES:
            key = "%s/%s" % (form["name"], style)
            by_passes = {}
            blockers = []
            spellings = []
            complete = True
            for passes in pass_points:
                symbol = "uniform_%s_%s_%d" % (form["name"], style, passes)
                body = functions.get(symbol)
                if body is None:
                    complete = False
                    result = {
                        "eligible": False,
                        "blockers": ["sm_89 SASS has no %s function" % symbol],
                        "extra_spellings": [],
                    }
                else:
                    result = inspect_entry(body, form["sass_base"], expected_sites)
                result["symbol"] = symbol
                by_passes[str(passes)] = result
                blockers.extend("pass %d: %s" % (passes, blocker)
                                for blocker in result["blockers"])
                spellings.append(result["extra_spellings"])
            if complete and any(spelling != spellings[0] for spelling in spellings[1:]):
                blockers.append("pass points retain different target opcode spellings")
            entries[key] = {
                "eligible": not blockers,
                "blockers": blockers,
                "extra_spellings": spellings[0] if spellings and
                all(spelling == spellings[0] for spelling in spellings) else [],
                "passes": by_passes,
            }
    return {"entries": entries}


def dimensions(text):
    values = [int(value.replace(",", ""))
              for value in re.findall(r"[0-9]+(?:,[0-9]{3})*", text)]
    return values if values else [0]


def metric(profile, name):
    return profile.get("metrics", {}).get(name)


def add_blocker(blockers, text):
    if text not in blockers:
        blockers.append(text)


def evaluate_style(form, style, runs, sass_entry, scope):
    blockers = list(sass_entry.get("blockers", []))
    by_passes = {run["passes"]: run for run in runs
                 if run["form"] == form["name"] and run["style"] == style}
    points = scope["fit_passes"] + [scope["heldout_passes"]]
    repetitions = scope["repetitions"]
    sites = scope["target_sites_per_pass"]
    deltas = {}
    inst_medians = []
    for passes in points:
        run = by_passes.get(passes)
        if run is None:
            add_blocker(blockers, "missing pass point %d" % passes)
            continue
        samples = run.get("samples", [])
        profiles = run.get("profiles", [])
        if len(samples) != repetitions:
            add_blocker(blockers, "point %d has %d direct samples" % (passes, len(samples)))
        if len(profiles) != repetitions:
            add_blocker(blockers, "point %d has %d NCU launches" % (passes, len(profiles)))
        held_deltas = [sample["delta_cycles"] for sample in samples]
        if len(held_deltas) == repetitions and any(value <= 0 for value in held_deltas):
            add_blocker(blockers, "point %d has a non-positive target-control delta" % passes)
        deltas[passes] = held_deltas
        executed = []
        expected_kernel = "uniform_%s_%s_%d" % (form["name"], style, passes)
        for profile in profiles:
            if expected_kernel not in profile.get("kernel", ""):
                add_blocker(blockers, "point %d profiles the wrong kernel" % passes)
            if dimensions(profile.get("grid", ""))[:3] != [1, 1, 1]:
                add_blocker(blockers, "point %d is not a one-CTA grid" % passes)
            block = dimensions(profile.get("block", ""))
            product = 1
            for value in block[:3]:
                product *= value
            if product != 1:
                add_blocker(blockers, "point %d is not a one-thread block" % passes)
            inst = metric(profile, NCU_METRICS[0])
            cycles = metric(profile, NCU_METRICS[1])
            if not isinstance(inst, (int, float)) or not isinstance(cycles, (int, float)):
                add_blocker(blockers, "point %d lacks numeric NCU counters" % passes)
            else:
                executed.append(inst)
        inst_medians.append(statistics.median(executed) if executed else None)
    numeric_inst = [value for value in inst_medians if value is not None]
    if len(numeric_inst) == 3 and not (numeric_inst[0] < numeric_inst[1] < numeric_inst[2]):
        add_blocker(blockers, "NCU instruction counts do not increase across pass points")

    slopes = []
    residuals = []
    short, long = scope["fit_passes"]
    heldout = scope["heldout_passes"]
    if all(len(deltas.get(point, [])) == repetitions for point in points):
        denominator = sites * (long - short)
        for repetition in range(repetitions):
            slope = (deltas[long][repetition] - deltas[short][repetition]) / denominator
            predicted = deltas[long][repetition] + slope * sites * (heldout - long)
            slopes.append(slope)
            residuals.append(deltas[heldout][repetition] - predicted)
        if max(slopes) - min(slopes) > scope["slope_spread_limit_cycles_per_op"]:
            add_blocker(blockers, "per-operation slope exceeds the predeclared spread limit")
        if max(abs(value) for value in residuals) > scope["heldout_tolerance_cycles"]:
            add_blocker(blockers, "64/128 fit does not predict the held-out 192-pass point")
    measured = statistics.median(slopes) if slopes else None
    if style == "dependency" and measured is not None and abs(measured - round(measured)) > \
            scope["latency_integer_tolerance_cycles_per_op"]:
        add_blocker(blockers, "dependency slope is not an integer simulator latency")
    predicted = (form["predicted_latency_cycles"] if style == "dependency"
                 else form["predicted_interval_cycles"])
    return {
        "eligible": not blockers,
        "blockers": blockers,
        "measured_cycles_per_op": measured,
        "predicted_cycles_per_op": predicted,
        "slope_spread": max(slopes) - min(slopes) if slopes else None,
        "heldout_max_abs_residual_cycles": max(abs(value) for value in residuals)
        if residuals else None,
        "extra_spellings": sass_entry.get("extra_spellings", []),
    }


def evaluate_campaign(campaign, scope):
    runs = campaign.get("runs", [])
    sass_entries = campaign.get("sass", {}).get("entries", {})
    fatal = campaign.get("fatal_profiler_output")
    forms = []
    for form in scope["forms"]:
        styles = {}
        for style in STYLES:
            key = "%s/%s" % (form["name"], style)
            styles[style] = evaluate_style(
                form, style, runs, sass_entries.get(key, {"blockers": ["missing SASS result"]}),
                scope
            )
        same_spelling = styles["dependency"]["extra_spellings"] == \
            styles["throughput"]["extra_spellings"]
        blockers = []
        if fatal:
            blockers.append("fatal profiler output invalidates the complete campaign")
        if not same_spelling:
            blockers.append("dependency and throughput entries measure different SASS spellings")
        for style in STYLES:
            blockers.extend("%s: %s" % (style, blocker)
                            for blocker in styles[style]["blockers"])
        forms.append({
            "name": form["name"],
            "base_opcode": form["base_opcode"],
            "scope": form["scope"],
            "styles": styles,
            "override_eligible": not blockers,
            "blockers": blockers,
        })
    return {
        "fatal_profiler_output": fatal,
        "forms": forms,
        "eligible_base_opcodes": [form["base_opcode"] for form in forms
                                  if form["override_eligible"]],
        "pipe_wide_override_eligible": False,
    }


def write_report(path, scope, verdict):
    lines = [
        "# RTX 4090 uniform fallback exact-base campaign",
        "",
        "Predictions were fixed before hardware collection from the current assumed generic "
        "uniform fallback. Passes 64 and 128 fit each slope; pass 192 is held out.",
        "",
        "| Form | Base | Dependency prediction | Dependency measured | Throughput prediction | Throughput measured | Exact-base override eligible |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for form in verdict["forms"]:
        dependency = form["styles"]["dependency"]
        throughput = form["styles"]["throughput"]
        lines.append("| %s | %d | %s | %s | %s | %s | %s |" % (
            form["name"], form["base_opcode"],
            dependency["predicted_cycles_per_op"], dependency["measured_cycles_per_op"],
            throughput["predicted_cycles_per_op"], throughput["measured_cycles_per_op"],
            "yes" if form["override_eligible"] else "no"))
    if verdict.get("fatal_profiler_output"):
        lines.extend(["", "Profiler capture is invalid: `%s`." %
                      verdict["fatal_profiler_output"]])
    blocked = [form for form in verdict["forms"] if form["blockers"]]
    if blocked:
        lines.extend(["", "## Blockers", ""])
        for form in blocked:
            for blocker in form["blockers"]:
                lines.append("- `%s` %s" % (form["name"], blocker))
    lines.extend([
        "",
        "Eligibility is scoped to the listed base opcode and the identical retained SASS "
        "spellings in its two entries. No result is promoted to another opcode or to the "
        "generic uniform pipe. This campaign does not edit simulator timing.",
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


def persist_campaign(output, campaign, scope):
    verdict = evaluate_campaign(campaign, scope)
    campaign["verdict"] = verdict
    write_json(output / "campaign.json", campaign)
    write_report(output / "report.md", scope, verdict)
    return verdict


def run_campaign(arguments):
    arguments.probe = arguments.probe.resolve()
    arguments.sass = arguments.sass.resolve()
    arguments.source = arguments.source.resolve()
    arguments.scope = arguments.scope.resolve()
    arguments.ncu = arguments.ncu.resolve()
    arguments.output = arguments.output.resolve()
    scope = load_scope(arguments.scope)
    for path, label in ((arguments.probe, "probe"), (arguments.sass, "SASS"),
                        (arguments.source, "source"), (arguments.ncu, "ncu")):
        if not path.is_file():
            raise CampaignError("%s is not a readable file: %s" % (label, path))
    arguments.output.mkdir(parents=True, exist_ok=True)
    if (arguments.output / "campaign.json").exists():
        raise CampaignError("output already contains campaign.json: %s" % arguments.output)

    binary = arguments.output / "uniform-fallback-probe"
    sass = arguments.output / "uniform-fallback-probe.sass"
    source = arguments.output / "uniform_fallback_probe.cu"
    scope_copy = arguments.output / "uniform_fallback_scope.json"
    shutil.copy2(arguments.probe, binary)
    shutil.copy2(arguments.sass, sass)
    shutil.copy2(arguments.source, source)
    shutil.copy2(arguments.scope, scope_copy)
    sass_result = inspect_sass(sass, scope)
    campaign = {
        "schema_version": SCHEMA_VERSION,
        "prediction_scope": scope,
        "sass": sass_result,
        "runs": [],
    }

    version_stdout = arguments.output / "ncu-version.stdout"
    version_stderr = arguments.output / "ncu-version.stderr"
    version_status = run_logged(
        [str(arguments.ncu), "--version"], arguments.output, version_stdout, version_stderr
    )
    fatal = profiler_fatal_reason((version_stdout, version_stderr))
    if fatal or version_status != 0:
        campaign["fatal_profiler_output"] = fatal or "ncu --version exited %d" % version_status
        persist_campaign(arguments.output, campaign, scope)
        return 4

    points = scope["fit_passes"] + [scope["heldout_passes"]]
    for form in scope["forms"]:
        for style in STYLES:
            key = "%s/%s" % (form["name"], style)
            if not sass_result["entries"][key]["eligible"]:
                continue
            for passes in points:
                stem = "%s-%s-%03d" % (form["name"], style, passes)
                direct_stdout = arguments.output / (stem + ".timing.stdout")
                direct_stderr = arguments.output / (stem + ".timing.stderr")
                direct_command = [str(binary), form["name"], style, str(passes)]
                direct_status = run_logged(
                    direct_command, arguments.output, direct_stdout, direct_stderr
                )
                if direct_status != 0:
                    campaign["fatal_profiler_output"] = "%s direct run exited %d" % (
                        stem, direct_status)
                    persist_campaign(arguments.output, campaign, scope)
                    return 4

                ncu_csv = arguments.output / (stem + ".ncu.csv")
                ncu_stdout = arguments.output / (stem + ".ncu.stdout")
                ncu_stderr = arguments.output / (stem + ".ncu.stderr")
                ncu_command = [
                    str(arguments.ncu),
                    "--target-processes", "all",
                    "--replay-mode", "application",
                    "--cache-control", "none",
                    "--clock-control", "none",
                    "--launch-skip", "3",
                    "--launch-count", str(scope["repetitions"]),
                    "--metrics", ",".join(NCU_METRICS),
                    "--csv",
                    "--log-file", str(ncu_csv),
                    str(binary), form["name"], style, str(passes),
                ]
                ncu_status = run_logged(ncu_command, arguments.output, ncu_stdout, ncu_stderr)
                fatal = profiler_fatal_reason((ncu_stdout, ncu_stderr, ncu_csv))
                if fatal or ncu_status != 0:
                    campaign["fatal_profiler_output"] = fatal or "%s NCU exited %d" % (
                        stem, ncu_status)
                    persist_campaign(arguments.output, campaign, scope)
                    return 4
                campaign["runs"].append({
                    "form": form["name"],
                    "style": style,
                    "passes": passes,
                    "direct_command": direct_command,
                    "ncu_command": ncu_command,
                    "samples": parse_probe_output(
                        direct_stdout, form["name"], style, passes, scope["repetitions"]
                    ),
                    "profiles": parse_ncu_csv(ncu_csv),
                })
    persist_campaign(arguments.output, campaign, scope)
    return 0


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--sass", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--scope", type=Path, required=True)
    parser.add_argument("--ncu", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args(argv[1:])
    try:
        return run_campaign(arguments)
    except (CampaignError, OSError, ValueError) as problem:
        print("error: %s" % problem, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
