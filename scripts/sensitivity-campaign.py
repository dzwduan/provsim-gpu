#!/usr/bin/env python3
"""Replay a fixed hardware campaign under assumed-parameter perturbations.

The baseline campaign (see scripts/workload-replay.py) replays a fixed set of
hardware traces with one simulator build and one configuration set. This tool
answers a different question: how much of the predicted cycle count moves when
one of the assumed microarchitectural parameters changes. It materializes an
experiment-local copy of the baseline configuration set per variant, edits the
exact keys in place (the loader rejects duplicate keys, so nothing is ever
appended), replays every workload with the recorded baseline command line, and
writes one results directory per variant plus a manifest describing the sweep.

The perturbations are measurements of sensitivity only; they never feed back
into the baseline configuration.
"""

import argparse
import difflib
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


class CampaignError(RuntimeError):
    pass


# Each variant: group, overrides (exact config key -> new value), and the
# baseline variant it aliases instead of running. The base variant keeps the
# baseline configuration unchanged, so base vs base-repeat measures run-to-run
# determinism of the same binary on the same inputs.
PRT_VALUES = (32, 64, 128)
VARIANTS = [
    ("base", "base", {}),
    ("base-repeat", "repeat", {}),
]
for prt in PRT_VALUES:
    for mshr in PRT_VALUES:
        identifier = "prt%d-mshr%d" % (prt, mshr)
        if prt == 64 and mshr == 64:
            VARIANTS.append((identifier, "prt_mshr", {
                "alias_of": "base",
                "memory.prt.entries": prt,
                "memory.l1.mshr_entries": mshr,
            }))
        else:
            VARIANTS.append((identifier, "prt_mshr", {
                "memory.prt.entries": prt,
                "memory.l1.mshr_entries": mshr,
            }))
VARIANTS += [
    ("addr5", "addr", {"sm.memory_queue.address_calculation_latency": 5}),
    ("addr18", "addr", {"sm.memory_queue.address_calculation_latency": 18}),
    # The uniform and uniform_move intervals are measured; only their
    # latencies are assumed.
    ("uni-lat2", "uniform", {"sm.pipe.uniform.latency": 2}),
    ("uni-lat8", "uniform", {"sm.pipe.uniform.latency": 8}),
    ("umov-lat2", "uniform", {"sm.pipe.uniform_move.latency": 2}),
    ("umov-lat8", "uniform", {"sm.pipe.uniform_move.latency": 8}),
    # Constant capacity: base is 32 sets x 16 ways x 128 B = 64 KiB per
    # sub-core; both variants keep the product at 512 lines.
    ("l0w4", "l0", {"sm.icache.l0.ways": 4, "sm.icache.l0.sets": 128}),
    ("l0w8", "l0", {"sm.icache.l0.ways": 8, "sm.icache.l0.sets": 64}),
]


def load_json(path):
    with path.open("r", encoding="utf-8") as source:
        return json.load(source)


def write_json(path, value):
    with path.open("w", encoding="utf-8") as destination:
        json.dump(value, destination, indent=2, sort_keys=True)
        destination.write("\n")


def variant_table():
    table = {}
    for identifier, group, spec in VARIANTS:
        spec = dict(spec)
        alias_of = spec.pop("alias_of", None)
        table[identifier] = {
            "id": identifier,
            "group": group,
            "overrides": spec,
            "alias_of": alias_of,
        }
    return table


def campaign_configs(campaign, config_root):
    """Resolve the campaign's recorded config set against the config root.

    The campaign records paths relative to its own repository root (for example
    `config/memory_structure.txt`); the config root is that `config`
    directory itself, so a leading `config` component (or any absolute
    prefix) is dropped.
    """
    recorded = campaign.get("nvarchsim", {}).get("configs", [])
    if not recorded:
        raise CampaignError("campaign records no simulator config set")
    root = config_root.resolve()
    paths = []
    for entry in recorded:
        path = Path(entry)
        if path.is_absolute() or path.parts and path.parts[0] == "config":
            path = Path(path.name)
        resolved = root / path
        if not resolved.is_file():
            raise CampaignError("config file is absent: %s" % resolved)
        paths.append(resolved)
    return paths


def apply_override(text, key, value):
    """Replace one exact `key = value` line, never appending a duplicate.

    A key is edited only in the config file that declares it, so this returns
    whether the key was present at all.
    """
    lines = text.splitlines(True)
    # A provenance line (`key.provenance = ...`) must not match, so the text
    # between the key and '=' has to be whitespace only.
    hits = [i for i, line in enumerate(lines)
            if line.strip().startswith(key + " ") and
            line.strip()[len(key):].lstrip().startswith("=")]
    if len(hits) > 1:
        raise CampaignError(
            "override key %s matches %d lines, expected at most 1" % (key, len(hits))
        )
    if not hits:
        return text, False
    lines[hits[0]] = "%s = %s\n" % (key, value)
    return "".join(lines), True


def materialize_variant(configs, base_dir, variant_dir, overrides):
    """Copy the baseline config set and edit the override keys in place."""
    if variant_dir.exists():
        shutil.rmtree(variant_dir)
    variant_dir.mkdir(parents=True)
    applied = set()
    for source in configs:
        text = source.read_text(encoding="utf-8")
        for key, value in overrides.items():
            text, hit = apply_override(text, key, value)
            if hit:
                applied.add(key)
        (variant_dir / source.name).write_text(text, encoding="utf-8")
    missing = set(overrides) - applied
    if missing:
        raise CampaignError(
            "override keys absent from the config set: %s" % sorted(missing))


def diff_variant(base_dir, variant_dir, overrides, report_path):
    """Record how the variant config differs from base and verify it is exact.

    The simulation report does not echo configuration values, so this diff is
    the evidence that an override took effect. Every changed line must be one
    of the requested override keys.
    """
    sections = []
    changed_keys = set()
    for base_file in sorted(p.name for p in base_dir.iterdir()):
        before = (base_dir / base_file).read_text(encoding="utf-8").splitlines(True)
        after = (variant_dir / base_file).read_text(encoding="utf-8").splitlines(True)
        diff = list(difflib.unified_diff(
            before, after, fromfile="base/" + base_file,
            tofile=variant_dir.name + "/" + base_file, n=0))
        if not diff:
            continue
        for line in diff:
            if line.startswith("-") and not line.startswith("---"):
                changed_keys.add(line.split("=")[0].strip().lstrip("-"))
            elif line.startswith("+") and not line.startswith("+++"):
                changed_keys.add(line.split("=")[0].strip().lstrip("+"))
        sections.append("".join(diff))
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("".join(sections), encoding="utf-8")
    unexpected = changed_keys - set(overrides)
    # An override asking for the baseline value produces no diff line, so the
    # check is that the variant files literally contain `key = value`.
    missing = set()
    for key, value in overrides.items():
        wanted = "%s = %s\n" % (key, value)
        present = any(
            wanted in path.read_text(encoding="utf-8").splitlines(True)
            for path in sorted(variant_dir.iterdir()) if path.is_file())
        if not present:
            missing.add(key)
    if unexpected or missing:
        raise CampaignError(
            "config diff for %s does not match its overrides "
            "(unexpected: %s, missing: %s)" % (
                variant_dir.name,
                sorted(unexpected), sorted(missing)))


def simulator_command(binary, configs, reader, full_gpu, report, trace):
    command = [str(binary)]
    for config in configs:
        command.extend(["--config", str(config)])
    command.extend(["--reader", reader])
    if full_gpu:
        command.append("--full-gpu")
    command.extend(["--report", str(report), str(trace)])
    return command


def run_one(arguments):
    variant, workload, binary, configs, reader, full_gpu, trace, outdir = arguments
    trace_dir = outdir / variant["id"] / workload / "trace"
    report = trace_dir / "simulation.txt"
    timing = trace_dir / "simulation.time"
    if report.is_file() and report.stat().st_size > 0 and timing.is_file():
        return (variant["id"], workload, "skipped", 0, None)
    if trace_dir.parent.exists():
        shutil.rmtree(trace_dir.parent)
    trace_dir.mkdir(parents=True)
    inner = simulator_command(
        binary, configs, reader, full_gpu, report, trace)
    command = [
        "/usr/bin/time", "-f",
        "elapsed_seconds=%e\nmax_rss_kib=%M", "-o", str(timing),
    ] + inner
    (trace_dir / "command.txt").write_text(
        shlex.join(command) + "\n", encoding="utf-8")
    completed = subprocess.run(
        command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if completed.returncode != 0 or not report.is_file() or \
            report.stat().st_size == 0:
        detail = completed.stderr.strip().splitlines()
        return (variant["id"], workload, "failed", completed.returncode,
                detail[-1] if detail else "no stderr")
    return (variant["id"], workload, "ok", completed.returncode, None)


def main(argv):
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--campaign", type=Path, required=True,
        help="baseline campaign.json with the recorded config set and traces")
    parser.add_argument(
        "--binary", type=Path, required=True,
        help="nvas-sim binary the baseline campaign used")
    parser.add_argument(
        "--config-root", type=Path, required=True,
        help="directory holding the baseline config files (read-only)")
    parser.add_argument(
        "--output", type=Path, required=True,
        help="results root; one subdirectory per variant is written here")
    parser.add_argument(
        "--configs-dir", type=Path,
        help="where experiment-local config copies live "
             "(default: <output>/../configs)")
    parser.add_argument(
        "--commit", default=None,
        help="commit to record in the manifest (default: campaign's commit)")
    parser.add_argument(
        "--jobs", type=int, default=min(16, os.cpu_count() or 1),
        help="concurrent simulator processes (default: %(default)s)")
    parser.add_argument(
        "--variant", action="append", default=[],
        help="restrict to one variant id (repeatable; default: all)")
    parser.add_argument(
        "--workload", action="append", default=[],
        help="restrict to one workload id (repeatable; default: all)")
    arguments = parser.parse_args(argv[1:])

    campaign_path = arguments.campaign.resolve()
    binary = arguments.binary.resolve()
    output = arguments.output.resolve()
    config_root = arguments.config_root.resolve()
    if not binary.is_file():
        raise CampaignError("simulator binary is absent: %s" % binary)
    campaign = load_json(campaign_path)
    nvarchsim = campaign.get("nvarchsim", {})
    commit = arguments.commit or campaign.get("commit") or \
        nvarchsim.get("commit") or "unknown"
    reader = nvarchsim.get("reader", "v2")
    full_gpu = nvarchsim.get("full_gpu", True)
    configs = campaign_configs(campaign, config_root)
    workloads = campaign.get("workloads", [])
    traces = {w["id"]: Path(w["artifacts"]["trace"]) for w in workloads}
    if arguments.workload:
        unknown = [w for w in arguments.workload if w not in traces]
        if unknown:
            raise CampaignError("unknown workload(s): %s" % ", ".join(unknown))
        keep = set(arguments.workload)
        traces = {k: v for k, v in traces.items() if k in keep}

    table = variant_table()
    if arguments.variant:
        unknown = [v for v in arguments.variant if v not in table]
        if unknown:
            raise CampaignError("unknown variant(s): %s" % ", ".join(unknown))
        selected = [table[v] for v in arguments.variant]
    else:
        selected = list(table.values())

    configs_dir = (arguments.configs_dir or output.parent / "configs").resolve()
    base_dir = configs_dir / "base"
    # A marker left by an earlier run would falsely announce a finished sweep.
    output.mkdir(parents=True, exist_ok=True)
    (output / "DONE").unlink(missing_ok=True)
    materialize_variant(configs, base_dir, base_dir, {})
    jobs = []
    failures = []
    for variant in selected:
        overrides = variant["overrides"]
        if variant["alias_of"]:
            continue
        variant_dir = configs_dir / variant["id"]
        materialize_variant(configs, variant_dir, variant_dir, overrides)
        diff_variant(base_dir, variant_dir, overrides,
                     output / variant["id"] / "config-diff.txt")
        for workload, trace in traces.items():
            if not trace.is_file():
                raise CampaignError("%s trace is absent: %s" % (workload, trace))
            jobs.append((variant, workload, binary,
                         [variant_dir / c.name for c in configs],
                         reader, full_gpu, trace, output))

    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=arguments.jobs) as pool:
        for variant_id, workload, status, code, detail in pool.map(run_one, jobs):
            print("%-14s %-20s %-8s exit=%d" % (variant_id, workload, status, code),
                  flush=True)
            if status == "failed":
                failures.append("%s/%s (exit %d): %s" % (
                    variant_id, workload, code, detail))

    # An alias is recorded in the manifest and its results mirror the aliased
    # variant exactly, so downstream consumers find the expected layout.
    for variant in selected:
        alias = variant["alias_of"]
        if not alias:
            continue
        source = output / alias
        target = output / variant["id"]
        if source.is_dir():
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(source, target)

    manifest = {
        "commit": commit[:7] if len(commit) > 7 else commit,
        "binary": str(binary),
        "baseline_campaign": str(campaign_path),
        "variants": [table[v["id"]] for v in selected],
        "failures": failures,
        "jobs": arguments.jobs,
        "elapsed_seconds": round(time.monotonic() - started, 1),
    }
    write_json(output / "manifest.json", manifest)
    print("manifest: %s" % (output / "manifest.json"), flush=True)
    # Written last: the marker's presence means the whole sweep, manifest
    # included, finished. One line per failed run, so a consumer can see the
    # damage without parsing the manifest.
    (output / "DONE").write_text(
        "".join("%s\n" % failure for failure in failures), encoding="utf-8")
    if failures:
        print("%d run(s) failed; see manifest failures list", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv))
    except CampaignError as error:
        print("sensitivity-campaign: %s" % error, file=sys.stderr)
        sys.exit(1)
