#!/usr/bin/env python3
"""Plan, run, and report a target-specific data-L1 prime/probe experiment."""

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


PLAN_FIELDS = [
    "case_id", "role", "layout", "base_line", "stride_lines", "candidates",
    "order", "refresh_after", "repetitions", "mod4_lru_prediction",
]
DIRECT_FIELDS = [
    "case_id", "role", "layout", "base_line", "stride_lines", "candidates",
    "order", "refresh_after", "repetition", "target_address", "cycles",
]
NCU_METRICS = [
    "l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_hit.sum",
    "l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_miss.sum",
    "lts__t_sectors_op_read.sum",
    "dram__bytes_read.sum",
]
FATAL_NCU_RE = re.compile(
    r"==ERROR==|Failed to open/create lock directory", re.IGNORECASE)
BASES = [(0, "training"), (37, "training"),
         (509, "heldout"), (997, "heldout")]
STRIDES = [1, 2, 4, 8, 16, 32, 64]


class ExperimentError(RuntimeError):
    pass


def metadata_is_direct_only(metadata):
    """Interpret the counter mode while preserving pre-extension metadata."""
    return "counter_status" in metadata and metadata["counter_status"] != "measured"


def mod4_lru_prediction(layout, base_line, stride_lines, candidates,
                        order="forward", refresh_after="none", sets=4,
                        ways_count=256):
    """Return the explicitly selected set/way LRU hypothesis outcome."""
    if sets <= 0 or ways_count <= 0:
        raise ExperimentError("model set and way counts must be positive")
    ways = [[] for _ in range(sets)]

    def touch(key, set_index):
        entries = ways[set_index]
        if key in entries:
            entries.remove(key)
        entries.append(key)
        if len(entries) > ways_count:
            entries.pop(0)

    target_set = base_line % sets
    touch("target", target_set)
    sequence = list(range(candidates))
    if order == "reverse":
        sequence.reverse()
    refresh = None if refresh_after == "none" else int(refresh_after)
    for position, candidate in enumerate(sequence, 1):
        if layout == "alias":
            candidate_set = target_set
        elif layout == "dense":
            candidate_line = base_line + (candidate + 1) * stride_lines
            candidate_set = candidate_line % sets
        elif layout == "hot":
            raise ExperimentError("a hot case cannot carry candidates")
        else:
            raise ExperimentError("unknown layout: %s" % layout)
        touch("candidate-%d" % candidate, candidate_set)
        if refresh == position:
            touch("target", target_set)
    return "hit" if "target" in ways[target_set] else "evicted"


def make_case(case_id, role, layout, base_line, stride_lines, candidates,
              order="forward", refresh_after="none", repetitions=64,
              model_sets=4, model_ways=256):
    prediction = mod4_lru_prediction(layout, base_line, stride_lines, candidates,
                                     order, refresh_after, model_sets,
                                     model_ways) if candidates else "hit"
    return {
        "case_id": case_id,
        "role": role,
        "layout": layout,
        "base_line": base_line,
        "stride_lines": stride_lines,
        "candidates": candidates,
        "order": order,
        "refresh_after": refresh_after,
        "repetitions": repetitions,
        "mod4_lru_prediction": prediction,
    }


def default_plan(model_sets=4, model_ways=256):
    cases = []
    for base_line, role in BASES:
        prefix = ("train" if role == "training" else "heldout") + "_b%04d" % base_line
        cases.append(make_case(prefix + "_hot", role + "-control", "hot",
                               base_line, 0, 0, model_sets=model_sets,
                               model_ways=model_ways))
        for stride in STRIDES:
            cases.append(make_case(prefix + "_dense_s%02d_n256" % stride, role,
                                   "dense", base_line, stride, 256,
                                   model_sets=model_sets, model_ways=model_ways))
        cases.append(make_case(prefix + "_alias_n256", role, "alias", base_line, 0, 256,
                               model_sets=model_sets, model_ways=model_ways))
        cases.append(make_case(prefix + "_alias_n1024", role + "-evict-reference",
                               "alias", base_line, 0, 1024,
                               model_sets=model_sets, model_ways=model_ways))

    for base_line, role in ((0, "training"), (509, "heldout")):
        prefix = ("train" if role == "training" else "heldout") + "_b%04d" % base_line
        cases.append(make_case(prefix + "_alias_n1024_reverse", role + "-replacement",
                               "alias", base_line, 0, 1024, order="reverse",
                               model_sets=model_sets, model_ways=model_ways))
        for refresh in (768, 769):
            cases.append(make_case(prefix + "_alias_n1024_refresh_%d" % refresh,
                                   role + "-replacement", "alias", base_line, 0, 1024,
                                   refresh_after=str(refresh), model_sets=model_sets,
                                   model_ways=model_ways))
    return cases


def plan_for_base_lines(base_lines, model_sets=4, model_ways=256):
    """Restrict the fixed matrix to explicitly named bases for a target lane."""
    selected = set(int(value) for value in base_lines)
    if not selected:
        raise ExperimentError("at least one base line is required")
    cases = [case for case in default_plan(model_sets, model_ways)
             if int(case["base_line"]) in selected]
    if not cases:
        raise ExperimentError("base-line selection produced no cases")
    return cases


def write_plan(path, cases):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=PLAN_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(cases)


def read_plan(path):
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != PLAN_FIELDS:
            raise ExperimentError("%s has an unexpected plan header" % path)
        cases = list(reader)
    if not cases:
        raise ExperimentError("%s contains no cases" % path)
    identifiers = [case["case_id"] for case in cases]
    if len(set(identifiers)) != len(identifiers):
        raise ExperimentError("%s repeats a case_id" % path)
    return cases


def sass_function(listing, architecture, symbol):
    architecture_pattern = re.compile(r"(?m)^\s*arch\s*=\s*(\S+)\s*$")
    architecture_matches = list(architecture_pattern.finditer(listing))
    matching_images = 0
    for index, architecture_match in enumerate(architecture_matches):
        if architecture_match.group(1) != architecture:
            continue
        matching_images += 1
        end = (architecture_matches[index + 1].start()
               if index + 1 < len(architecture_matches) else len(listing))
        image = listing[architecture_match.end():end]
        function_match = re.search(
            r"(?m)^\s*Function\s*:\s*%s\s*$" % re.escape(symbol), image)
        if function_match is None:
            continue
        next_function = re.search(r"(?m)^\s*Function\s*:", image[function_match.end():])
        function_end = (function_match.end() + next_function.start()
                        if next_function is not None else len(image))
        return image[function_match.start():function_end]

    if matching_images == 0:
        raise ExperimentError("SASS listing has no %s image" % architecture)
    raise ExperimentError("%s images have no Function : %s" % (architecture, symbol))


def sass_instruction_address(line):
    match = re.search(r"/\*([0-9a-fA-F]+)\*/", line)
    return int(match.group(1), 16) if match is not None else None


def sass_load_destination(line, scope):
    match = re.search(
        r"\bLDG(?:\.[A-Z0-9]+)*\.%s\s+(R[0-9]+)\s*," % re.escape(scope), line)
    return match.group(1) if match is not None else None


def sass_isetp_zero_outcome(line, source_registers):
    match = re.search(
        r"\bISETP\.(EQ|NE)(?:\.[A-Z0-9]+)*\s+(P[0-9]+)\s*,", line)
    if match is None:
        return None
    if not any(re.search(r"\b%s\b" % re.escape(register), line)
               for register in source_registers):
        return None
    if re.search(r"\bRZ\b", line) is None:
        return None
    return match.group(2), match.group(1) == "EQ"


def sass_gate_to_clock(instructions, predicate, predicate_on_zero,
                       first, clock_position):
    clock_address = sass_instruction_address(instructions[clock_position])
    for position in range(first, clock_position):
        line = instructions[position]
        sleep = re.search(
            r"@(!?)%s\b\s+NANOSLEEP\b" % re.escape(predicate), line)
        if sleep is not None:
            executes_on_zero = predicate_on_zero != bool(sleep.group(1))
            if not executes_on_zero:
                return "zero-skips-predicated-nanosleep"
        branch = re.search(
            r"@(!?)%s\b\s+BRA(?:\.[A-Z0-9]+)*\s+0x([0-9a-fA-F]+)\s*;" %
            re.escape(predicate), line)
        if branch is not None:
            executes_on_zero = predicate_on_zero != bool(branch.group(1))
            if (executes_on_zero and clock_address is not None and
                    int(branch.group(2), 16) == clock_address):
                return "zero-branch-to-clock"
    return None


def check_sass_text(listing, architecture="sm_89"):
    failures = []
    try:
        function = sass_function(listing, architecture, "l1_mapping_prime_probe")
    except ExperimentError as problem:
        return {"eligible": False, "failures": [str(problem)], "facts": {}}

    instructions = [line.strip() for line in function.splitlines()
                    if sass_instruction_address(line) is not None]
    clock_positions = [index for index, line in enumerate(instructions)
                       if "CS2R" in line and "SR_CLOCK" in line]
    sm_positions = [index for index, line in enumerate(instructions)
                    if "LDG" in line and re.search(r"\.SM(?:\s|;)", line)]
    gpu_positions = [index for index, line in enumerate(instructions)
                     if "LDG" in line and re.search(r"\.GPU(?:\s|;)", line)]
    local_memory = [line for line in instructions
                    if re.search(r"\b(?:LDL|STL)(?:\.|\s)", line)]

    if len(clock_positions) != 2:
        failures.append("expected exactly two retained CS2R timestamps, found %d" %
                        len(clock_positions))
    timed_sm_loads = []
    preclock_gate = None
    completion_gate = None
    if len(clock_positions) == 2:
        for position in range(clock_positions[0]):
            prior_loads = {
                sass_load_destination(instructions[prior], "SM")
                for prior in range(position)
            }
            prior_loads.discard(None)
            zero_outcome = sass_isetp_zero_outcome(
                instructions[position], prior_loads)
            if zero_outcome is None:
                continue
            preclock_gate = sass_gate_to_clock(
                instructions, zero_outcome[0], zero_outcome[1],
                position + 1, clock_positions[0])
            if preclock_gate is not None:
                break
        if not preclock_gate:
            failures.append("the zero-valued dependent walk does not take a low-overhead "
                            "gate to the opening clock")
        timed_sm_loads = [position for position in sm_positions
                          if clock_positions[0] < position < clock_positions[1]]
        if len(timed_sm_loads) != 1:
            failures.append("the two CS2R timestamps bracket %d .SM loads, expected one" %
                            len(timed_sm_loads))
        else:
            load_position = timed_sm_loads[0]
            destination = sass_load_destination(instructions[load_position], "SM")
            if destination is not None:
                for position in range(load_position + 1, clock_positions[1]):
                    zero_outcome = sass_isetp_zero_outcome(
                        instructions[position], {destination})
                    if zero_outcome is None:
                        continue
                    completion_gate = sass_gate_to_clock(
                        instructions, zero_outcome[0], zero_outcome[1],
                        position + 1, clock_positions[1])
                    if completion_gate is not None:
                        break
            if not completion_gate:
                failures.append("the zero-valued timed .SM result does not take a "
                                "low-overhead gate to the closing clock")
    if len(sm_positions) < 4:
        failures.append("prime/refresh/probe shape retained only %d .SM loads" %
                        len(sm_positions))
    if not gpu_positions:
        failures.append("candidate-address table has no retained .GPU load")
    if local_memory:
        failures.append("kernel spills through local memory: %s" % local_memory[0])

    return {
        "eligible": not failures,
        "failures": failures,
        "facts": {
            "instructions": len(instructions),
            "clock_instructions": len(clock_positions),
            "sm_load_sites": len(sm_positions),
            "gpu_load_sites": len(gpu_positions),
            "timed_sm_load_sites": len(timed_sm_loads),
            "preclock_gate": preclock_gate,
            "completion_gate": completion_gate,
            "local_memory_sites": len(local_memory),
        },
    }


def check_sass_file(path, architecture="sm_89"):
    try:
        listing = path.read_text(encoding="utf-8")
    except OSError as problem:
        raise ExperimentError("cannot read %s: %s" % (path, problem))
    return check_sass_text(listing, architecture)


def command_output(command, cwd=None, environment=None):
    completed = subprocess.run(command, cwd=str(cwd) if cwd else None, env=environment,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               text=True, check=False)
    if completed.returncode != 0:
        raise ExperimentError("command failed (%d): %s\n%s" %
                              (completed.returncode, " ".join(command),
                               completed.stderr.strip()))
    return completed.stdout.strip()


def run_logged(command, stdout_path, stderr_path, environment):
    with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
        completed = subprocess.run(command, env=environment, stdout=stdout, stderr=stderr,
                                   check=False)
    if completed.returncode != 0:
        raise ExperimentError("command failed (%d): %s; see %s" %
                              (completed.returncode, " ".join(command), stderr_path))


def run_direct_cases(binary, cases, output, environment):
    """Run each direct case in a fresh process so cache state cannot leak."""
    plans = output / "case-plans"
    plans.mkdir()
    comments = []
    data = []
    errors = []
    for case in cases:
        case_plan = plans / (case["case_id"] + ".csv")
        write_plan(case_plan, [case])
        completed = subprocess.run([str(binary), str(case_plan)], env=environment,
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   text=True, check=False)
        if completed.returncode != 0:
            raise ExperimentError("direct case %s failed (%d); see direct.stderr" %
                                  (case["case_id"], completed.returncode))
        for line in completed.stdout.splitlines():
            if line.startswith("#"):
                if not comments:
                    comments.append(line)
            elif line.startswith("case_id,"):
                continue
            elif line.strip():
                data.append(line)
        if completed.stderr:
            errors.extend(completed.stderr.splitlines())
    if not data:
        raise ExperimentError("direct cases produced no data rows")
    (output / "direct.stdout").write_text(
        "\n".join(comments + [",".join(DIRECT_FIELDS)] + data) + "\n",
        encoding="utf-8")
    (output / "direct.stderr").write_text(
        "\n".join(errors) + ("\n" if errors else ""), encoding="utf-8")


def numeric(text):
    cleaned = str(text).replace(",", "").strip()
    try:
        value = float(cleaned)
    except ValueError:
        return cleaned
    return int(value) if value.is_integer() else value


def find_fatal_ncu_output(paths):
    for path in paths:
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if FATAL_NCU_RE.search(line):
                return path, line.strip()
    return None


def parse_direct(path, cases):
    lines = path.read_text(encoding="utf-8").splitlines()
    first = next((index for index, line in enumerate(lines)
                  if line.split(",") == DIRECT_FIELDS), None)
    if first is None:
        raise ExperimentError("%s has no direct-result CSV header" % path)
    rows = list(csv.DictReader(lines[first:]))
    expected = {case["case_id"]: int(case["repetitions"]) for case in cases}
    samples = {identifier: [] for identifier in expected}
    for row in rows:
        identifier = row.get("case_id", "")
        if identifier not in samples:
            raise ExperimentError("direct output contains unknown case %s" % identifier)
        samples[identifier].append(int(row["cycles"]))
    for identifier, count in expected.items():
        if len(samples[identifier]) != count:
            raise ExperimentError("direct output has %d/%d samples for %s" %
                                  (len(samples[identifier]), count, identifier))
    return samples


def parse_ncu(path, cases):
    lines = path.read_text(encoding="utf-8").splitlines()
    first = next((index for index, line in enumerate(lines)
                  if line.startswith('"ID"') or line.startswith("ID,")), None)
    if first is None:
        raise ExperimentError("%s has no NCU CSV header" % path)
    reader = csv.DictReader(lines[first:])
    fields = set(reader.fieldnames or [])
    wide = all(metric in fields for metric in NCU_METRICS)
    long = {"Metric Name", "Metric Value"}.issubset(fields)
    if not wide and not long:
        raise ExperimentError("%s has neither wide nor long NCU metric columns" % path)
    by_id = {}
    for row in reader:
        identifier = row.get("ID", "")
        if not identifier:
            continue
        kernel_name = row.get("Kernel Name", "")
        if "l1_mapping_prime_probe" not in kernel_name:
            continue
        if wide:
            if identifier in by_id:
                raise ExperimentError("NCU repeats wide launch ID %s" % identifier)
            metrics = {}
            for metric in NCU_METRICS:
                value = row.get(metric)
                if value not in (None, ""):
                    metrics[metric] = numeric(value)
            by_id[identifier] = {"metrics": metrics}
            continue
        if identifier not in by_id:
            by_id[identifier] = {"metrics": {}}
        value = row["Metric Value"]
        if value not in (None, ""):
            by_id[identifier]["metrics"][row["Metric Name"]] = numeric(value)
    expected_ids = [str(index) for index in range(len(cases))]
    if len(by_id) != len(cases):
        raise ExperimentError("NCU captured %d/%d prime/probe launches" %
                              (len(by_id), len(cases)))
    if set(by_id) != set(expected_ids):
        raise ExperimentError("NCU launch IDs do not match the plan order")
    launches = [by_id[identifier] for identifier in expected_ids]
    for index, launch in enumerate(launches):
        missing = [metric for metric in NCU_METRICS if metric not in launch["metrics"]]
        if missing:
            raise ExperimentError("NCU launch %d lacks metrics: %s" %
                                  (index, ", ".join(missing)))
    return launches


def summarize(cases, samples, launches=None):
    medians = {identifier: statistics.median(values)
               for identifier, values in samples.items()}
    references = {}
    reference_quality = {}
    for case in cases:
        base = int(case["base_line"])
        if case["role"].endswith("-control"):
            references.setdefault(base, {})["hot"] = medians[case["case_id"]]
            reference_quality.setdefault(base, {})["hot_samples"] = samples[case["case_id"]]
        if case["role"].endswith("-evict-reference"):
            references.setdefault(base, {})["evicted"] = medians[case["case_id"]]
            reference_quality.setdefault(base, {})["evicted_samples"] = samples[case["case_id"]]
    for base, pair in references.items():
        if set(pair) != {"hot", "evicted"}:
            raise ExperimentError("base %d lacks hot or evicting reference" % base)
        if pair["evicted"] <= pair["hot"] and launches is not None:
            raise ExperimentError("base %d evicting reference is not slower than hot" % base)
        quality = reference_quality[base]
        quality["clean"] = (max(quality["hot_samples"]) <
                             min(quality["evicted_samples"]))

    rows = []
    for index, case in enumerate(cases):
        identifier = case["case_id"]
        base = int(case["base_line"])
        threshold = (references[base]["hot"] + references[base]["evicted"]) / 2.0
        if launches is None and not reference_quality[base]["clean"]:
            observed = "unverified"
        else:
            observed = "hit-like" if medians[identifier] < threshold else "evicted-like"
        predicted_observed = case["mod4_lru_prediction"] + "-like"
        launch = launches[index] if launches is not None else None
        metrics = launch["metrics"] if launches is not None else {}
        rows.append({
            "case_id": identifier,
            "role": case["role"],
            "layout": case["layout"],
            "base_line": base,
            "stride_lines": int(case["stride_lines"]),
            "candidates": int(case["candidates"]),
            "order": case["order"],
            "refresh_after": case["refresh_after"],
            "median_cycles": medians[identifier],
            "min_cycles": min(samples[identifier]),
            "max_cycles": max(samples[identifier]),
            "hot_reference_cycles": references[base]["hot"],
            "evict_reference_cycles": references[base]["evicted"],
            "observed": observed,
            "mod4_lru_prediction": case["mod4_lru_prediction"],
            "prediction_matches": ("not-verified" if observed == "unverified" else
                                    ("yes" if observed == predicted_observed else "no")),
            "l1_hits": metrics.get(NCU_METRICS[0], "not-measured"),
            "l1_misses": metrics.get(NCU_METRICS[1], "not-measured"),
            "lts_reads": metrics.get(NCU_METRICS[2], "not-measured"),
            "dram_read_bytes": metrics.get(NCU_METRICS[3], "not-measured"),
        })
    return rows


def write_report(directory, rows, architecture):
    csv_path = directory / "summary.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    metadata_path = directory / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) \
        if metadata_path.is_file() else {}
    counter_status = metadata.get("counter_status", "measured")
    counter_reason = metadata.get("counter_reason", "none")
    model_sets = metadata.get("model_sets", "4")
    model_ways = metadata.get("model_ways", "256")
    lines = [
        "# %s data-L1 mapping prime/probe" % architecture,
        "",
        "counter_status: %s; counter_reason: %s; hypothesis_geometry: %s sets x %s ways"
        % (counter_status, counter_reason, model_sets, model_ways),
        "",
        "The classification is nearest-side of the per-base hot and 1,024-alias "
        "evicting references. Counter columns are reported only when an NCU run "
        "completed; direct-only runs retain the explicit not-measured value and "
        "do not turn the 1,024-entry pool into an associativity claim.",
        "",
        "| Case | Role | Layout | Base line | Stride | Candidates | Order | Refresh | "
        "Median cycles | Observed | Hypothesis LRU | Match | L1 hit/miss | LTS reads | DRAM B |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {case_id} | {role} | {layout} | {base_line} | {stride_lines} | "
            "{candidates} | {order} | {refresh_after} | {median_cycles} | {observed} | "
            "{mod4_lru_prediction} | {prediction_matches} | {l1_hits}/{l1_misses} | "
            "{lts_reads} | {dram_read_bytes} |".format(**row))
    (directory / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def report_campaign(directory, architecture=None, direct_only=None):
    fatal = find_fatal_ncu_output([
        directory / "ncu.csv",
        directory / "ncu-program.stdout",
        directory / "ncu-program.stderr",
    ])
    if fatal is not None:
        raise ExperimentError("fatal NCU output in %s: %s" %
                              (fatal[0].name, fatal[1]))
    if architecture is None:
        metadata_path = directory / "metadata.json"
        if metadata_path.is_file():
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            architecture = metadata.get("architecture", "sm_89")
        else:
            architecture = "sm_89"
    sass_result = check_sass_file(directory / "l1-mapping-probe.sass", architecture)
    if not sass_result["eligible"]:
        raise ExperimentError("retained SASS is ineligible: %s" %
                              "; ".join(sass_result["failures"]))
    cases = read_plan(directory / "plan.csv")
    samples = parse_direct(directory / "direct.stdout", cases)
    if direct_only is None:
        metadata_path = directory / "metadata.json"
        direct_only = False
        if metadata_path.is_file():
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            # Metadata written before the direct-only extension has no
            # counter_status field. Such a campaign has an NCU CSV and must
            # continue through the normal parser rather than lose its counts.
            direct_only = metadata_is_direct_only(metadata)
    launches = None if direct_only else parse_ncu(directory / "ncu.csv", cases)
    rows = summarize(cases, samples, launches)
    write_report(directory, rows, architecture)
    return rows


def run_campaign(arguments):
    if arguments.output.exists():
        raise ExperimentError("output already exists: %s" % arguments.output)
    binary = arguments.binary.resolve()
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise ExperimentError("binary is not executable: %s" % binary)
    sass = arguments.sass.resolve()
    sass_result = check_sass_file(sass, arguments.architecture)
    if not sass_result["eligible"]:
        raise ExperimentError("retained SASS is ineligible: %s" %
                              "; ".join(sass_result["failures"]))
    direct_only = bool(getattr(arguments, "direct_only", False))
    if direct_only and not getattr(arguments, "direct_only_reason", ""):
        raise ExperimentError("--direct-only requires --direct-only-reason")
    ncu = None if direct_only else shutil.which(str(arguments.ncu))
    if ncu is None and not direct_only:
        raise ExperimentError("ncu is not executable: %s" % arguments.ncu)
    model_sets = getattr(arguments, "model_sets", 4)
    model_ways = getattr(arguments, "model_ways", 256)
    if model_sets <= 0 or model_ways <= 0:
        raise ExperimentError("--model-sets and --model-ways must be positive")
    if arguments.plan is None:
        cases = default_plan(model_sets, model_ways)
    else:
        cases = read_plan(arguments.plan)
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = str(arguments.device)
    ncu_version = "not-run" if direct_only else command_output(
        [ncu, "--version"], environment=environment)

    repository = Path(__file__).resolve().parents[1]
    git_revision = command_output(["git", "-C", str(repository), "rev-parse", "HEAD"])
    git_status = command_output(["git", "-C", str(repository), "status", "--short"])
    metadata = {
        "schema_version": 1,
        "git_revision": git_revision,
        "git_status": git_status,
        "binary": str(binary),
        "binary_bytes": binary.stat().st_size,
        "sass": str(sass),
        "device": arguments.device,
        "architecture": arguments.architecture,
        "counter_status": "not-measured" if direct_only else "measured",
        "ncu": ncu if ncu is not None else "not-run",
        "ncu_version": ncu_version,
        "model_sets": model_sets,
        "model_ways": model_ways,
        "direct_processes": len(cases) if direct_only else 1,
    }
    if direct_only:
        reason = getattr(arguments, "direct_only_reason", "")
        metadata["counter_reason"] = reason.replace("\n", " ").replace("#", " ")

    arguments.output.mkdir(parents=True)
    plan_path = arguments.output / "plan.csv"
    write_plan(plan_path, cases)
    (arguments.output / "sass-check.json").write_text(
        json.dumps(sass_result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    shutil.copy2(sass, arguments.output / "l1-mapping-probe.sass")
    (arguments.output / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    if direct_only:
        run_direct_cases(binary, cases, arguments.output, environment)
    else:
        run_logged([str(binary), str(plan_path)],
                   arguments.output / "direct.stdout", arguments.output / "direct.stderr",
                   environment)
    if direct_only:
        (arguments.output / "ncu-status.txt").write_text(
            "counter_status = not-measured\nreason = %s\n" %
            metadata["counter_reason"], encoding="utf-8")
    else:
        ncu_command = [
            ncu, "--csv", "--page", "raw", "--cache-control", "none",
            "--clock-control", "none", "--kernel-name-base", "function", "--kernel-name",
            "regex:l1_mapping_prime_probe", "--metrics", ",".join(NCU_METRICS),
            "--log-file", str(arguments.output / "ncu.csv"),
            str(binary), str(plan_path),
        ]
        (arguments.output / "ncu-command.json").write_text(
            json.dumps(ncu_command, indent=2) + "\n", encoding="utf-8")
        run_logged(ncu_command, arguments.output / "ncu-program.stdout",
                   arguments.output / "ncu-program.stderr", environment)
    report_campaign(arguments.output, arguments.architecture, direct_only)


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="action", required=True)

    plan_parser = subparsers.add_parser("plan", help="write the fixed training/held-out matrix")
    plan_parser.add_argument("--output", type=Path, required=True)
    plan_parser.add_argument("--base-lines",
                             help="comma-separated subset of the fixed base lines")

    sass_parser = subparsers.add_parser("check-sass", help="check retained target eligibility")
    sass_parser.add_argument("--sass", type=Path, required=True)
    sass_parser.add_argument("--architecture", default="sm_89", choices=("sm_80", "sm_89"))

    report_parser = subparsers.add_parser("report", help="rebuild CSV/Markdown from raw records")
    report_parser.add_argument("--campaign", type=Path, required=True)
    report_parser.add_argument("--architecture", choices=("sm_80", "sm_89"))

    run_parser = subparsers.add_parser("run", help="run direct timing and one serialized NCU pass")
    run_parser.add_argument("--binary", type=Path, required=True)
    run_parser.add_argument("--sass", type=Path, required=True)
    run_parser.add_argument("--output", type=Path, required=True)
    run_parser.add_argument("--ncu", type=Path, default=Path("ncu"))
    run_parser.add_argument("--device", type=int, default=0)
    run_parser.add_argument("--plan", type=Path)
    run_parser.add_argument("--architecture", default="sm_89", choices=("sm_80", "sm_89"))
    run_parser.add_argument("--direct-only", action="store_true",
                            help="skip unavailable NCU counters and report timing only")
    run_parser.add_argument("--direct-only-reason", default="",
                            help="record why NCU counters were not collected")
    run_parser.add_argument("--model-sets", type=int, default=4)
    run_parser.add_argument("--model-ways", type=int, default=256)
    plan_parser.add_argument("--model-sets", type=int, default=4)
    plan_parser.add_argument("--model-ways", type=int, default=256)

    arguments = parser.parse_args(argv[1:])
    try:
        if arguments.action == "plan":
            cases = (plan_for_base_lines(arguments.base_lines.split(","),
                                         arguments.model_sets, arguments.model_ways)
                     if arguments.base_lines else
                     default_plan(arguments.model_sets, arguments.model_ways))
            write_plan(arguments.output, cases)
        elif arguments.action == "check-sass":
            result = check_sass_file(arguments.sass, arguments.architecture)
            print(json.dumps(result, indent=2, sort_keys=True))
            return 0 if result["eligible"] else 1
        elif arguments.action == "report":
            report_campaign(arguments.campaign, arguments.architecture)
        elif arguments.action == "run":
            run_campaign(arguments)
    except (ExperimentError, OSError, ValueError) as problem:
        sys.stderr.write("l1-mapping-experiment: %s\n" % problem)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
