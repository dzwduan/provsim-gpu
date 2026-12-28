#!/usr/bin/env python3
"""Run and qualify the stall-patched RTX 4090 LSU front-end probe."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys


FIRST_LOADS = 0
LAST_LOADS = 32
SAMPLES = 5
FUNCTION_PREFIX = "burst_ldg"
FATAL_RE = re.compile(r"==ERROR==|cuda error|invalid", re.IGNORECASE)


class CampaignError(RuntimeError):
    """The build artifact or run did not satisfy the experiment contract."""


def run_logged(command: list[str], cwd: Path, stdout_path: Path, stderr_path: Path) -> int:
    with stdout_path.open("w", encoding="utf-8") as stdout:
        with stderr_path.open("w", encoding="utf-8") as stderr:
            return subprocess.run(
                command, cwd=str(cwd), stdout=stdout, stderr=stderr, check=False
            ).returncode


def reject_fatal_output(paths: list[Path]) -> None:
    for path in paths:
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if FATAL_RE.search(line):
                raise CampaignError("fatal output in %s: %s" % (path.name, line.strip()))


def function_regions(text: str) -> dict[str, str]:
    regions: dict[str, str] = {}
    matches = list(re.finditer(r"(?m)^\s*Function\s*:\s*(\S+)\s*$", text))
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        regions[match.group(1)] = text[match.end() : end]
    return regions


def inspect_sass(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    if not (
        re.search(r"(?m)^\s*arch\s*=\s*sm_89\s*$", text)
        or re.search(r"(?m)^\s*code\s+for\s+sm_89\s*$", text)
    ):
        raise CampaignError("SASS listing has no sm_89 image")
    regions = function_regions(text)
    facts = {}
    total_loads = 0
    for loads in range(FIRST_LOADS, LAST_LOADS + 1):
        symbol = "_Z9burst_ldgILi%dEEvPxPKf" % loads
        region = regions.get(symbol)
        if region is None:
            raise CampaignError("SASS has no %s" % symbol)
        instructions = [
            line.strip()
            for line in region.splitlines()
            if re.search(r"/\*[0-9a-fA-F]+\*/\s+", line)
        ]
        memory_spills = [
            line for line in instructions if re.search(r"\b(?:LDL|STL)(?:\.|\s)", line)
        ]
        if memory_spills:
            raise CampaignError("%s contains local-memory traffic" % symbol)
        ldg = [
            line
            for line in instructions
            if re.search(r"\bLDG(?:\.[A-Z0-9_]+)*\b", line)
        ]
        if len(ldg) != loads * 9:
            raise CampaignError(
                "%s retains %d LDG instructions, expected %d (warm plus eight timed "
                "repetitions)" % (symbol, len(ldg), loads * 9)
            )
        total_loads += len(ldg)
        facts[str(loads)] = {"symbol": symbol, "ldg_instructions": len(ldg)}
    return {"functions": facts, "total_ldg_instructions": total_loads}


def parse_launcher(path: Path) -> list[dict]:
    pattern = re.compile(
        r"^label=(\S+) loads=([0-9]+) sample=([0-9]+) cycles=([0-9]+)$"
    )
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        match = pattern.match(line.strip())
        if match is None:
            continue
        rows.append(
            {
                "label": match.group(1),
                "loads": int(match.group(2)),
                "sample": int(match.group(3)),
                "cycles": int(match.group(4)),
            }
        )
    expected = [
        (loads, sample)
        for loads in range(FIRST_LOADS, LAST_LOADS + 1)
        for sample in range(SAMPLES)
    ]
    actual = [(row["loads"], row["sample"]) for row in rows]
    if actual != expected:
        raise CampaignError(
            "launcher emitted %d rows, expected ordered loads/samples %d"
            % (len(rows), len(expected))
        )
    if any(row["cycles"] <= 0 for row in rows):
        raise CampaignError("launcher emitted a non-positive cycle count")
    return rows


def median_rows(rows: list[dict]) -> list[dict]:
    result = []
    for loads in range(FIRST_LOADS, LAST_LOADS + 1):
        values = [row["cycles"] for row in rows if row["loads"] == loads]
        values.sort()
        result.append(
            {
                "loads": loads,
                "min_cycles": values[0],
                "median_cycles": values[len(values) // 2],
                "max_cycles": values[-1],
            }
        )
    return result


def write_report(path: Path, campaign: dict) -> None:
    lines = [
        "# RTX 4090 LSU front-end campaign",
        "",
        "This campaign compares the compiler-scheduled cubin with a cubin whose "
        "selected memory-instruction stall fields were patched after encoding "
        "verification. It is a hardware observation and does not edit simulator "
        "configuration.",
        "",
        "## Structural gate",
        "",
        "The source image retained one sm_89 entry for every load count 0..32, "
        "nine unrolled copies per requested load (one warm pass and eight timed "
        "passes), and no local-memory instructions.",
        "",
        "| Variant | Loads | Minimum cycles | Median cycles | Maximum cycles |",
        "|---|---:|---:|---:|---:|",
    ]
    for variant in ("unpatched", "patched"):
        for row in campaign["summary"][variant]:
            lines.append(
                "| %s | %d | %d | %d | %d |"
                % (
                    variant,
                    row["loads"],
                    row["min_cycles"],
                    row["median_cycles"],
                    row["max_cycles"],
                )
            )
    lines.extend(
        [
            "",
            "The patched curve is eligible for architectural interpretation only "
            "after the stored SASS diff confirms that the patch changed the "
            "intended control fields and no other bytes. A curve shape alone does "
            "not select an address period, queue depth, or cache parameter.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def run_campaign(arguments: argparse.Namespace) -> int:
    cubin = arguments.cubin.resolve()
    sass = arguments.sass.resolve()
    launcher = arguments.launcher.resolve()
    patcher = arguments.patcher.resolve()
    for path, label in (
        (cubin, "cubin"),
        (sass, "SASS"),
        (launcher, "launcher"),
        (patcher, "patcher"),
    ):
        if not path.is_file():
            raise CampaignError("%s is absent: %s" % (label, path))
    if not launcher.stat().st_mode & 0o111:
        raise CampaignError("launcher is not executable: %s" % launcher)
    if arguments.output.exists():
        raise CampaignError("output already exists: %s" % arguments.output)
    arguments.output.mkdir(parents=True)

    source = Path(__file__).resolve().parent.parent / "microbench" / "lsu_frontend_probe.cu"
    if not source.is_file():
        raise CampaignError("probe source is absent: %s" % source)
    copied = {
        "cubin": arguments.output / "lsu-frontend-probe.cubin",
        "sass": arguments.output / "lsu-frontend-probe.sass",
        "launcher": arguments.output / "lsu-frontend-launcher",
        "source": arguments.output / "lsu_frontend_probe.cu",
        "patcher": arguments.output / "patch-sass-stall.py",
    }
    for key, path in copied.items():
        shutil.copy2({"cubin": cubin, "sass": sass, "launcher": launcher,
                      "source": source, "patcher": patcher}[key], path)

    sass_facts = inspect_sass(copied["sass"])
    patch_command = [
        sys.executable,
        str(copied["patcher"]),
        "--cubin",
        str(copied["cubin"]),
        "--sass",
        str(copied["sass"]),
        "--output",
        str(arguments.output / "lsu-frontend-probe-s1y0.cubin"),
        "--stall",
        "1",
        "--zero-yield",
    ]
    patch_stdout = arguments.output / "patch.stdout"
    patch_stderr = arguments.output / "patch.stderr"
    patch_status = run_logged(patch_command, arguments.output, patch_stdout, patch_stderr)
    reject_fatal_output([patch_stdout, patch_stderr])
    if patch_status != 0:
        raise CampaignError("stall patch failed with %d" % patch_status)
    patched = arguments.output / "lsu-frontend-probe-s1y0.cubin"

    campaign = {
        "schema_version": 1,
        "source": str(source),
        "sass": sass_facts,
        "patch_command": patch_command,
        "launcher_command": {},
        "summary": {},
        "raw": {},
        "model_change_eligible": False,
        "model_change_reason": "hardware result requires independent review; no automatic parameter update",
    }
    for variant, image in (("unpatched", copied["cubin"]), ("patched", patched)):
        command = [str(copied["launcher"]), str(image), variant]
        stdout = arguments.output / (variant + ".stdout")
        stderr = arguments.output / (variant + ".stderr")
        status = run_logged(command, arguments.output, stdout, stderr)
        reject_fatal_output([stdout, stderr])
        if status != 0:
            raise CampaignError("%s launcher failed with %d" % (variant, status))
        rows = parse_launcher(stdout)
        campaign["launcher_command"][variant] = command
        campaign["raw"][variant] = rows
        campaign["summary"][variant] = median_rows(rows)

    with (arguments.output / "campaign.json").open("w", encoding="utf-8") as handle:
        json.dump(campaign, handle, indent=2, sort_keys=True)
        handle.write("\n")
    write_report(arguments.output / "report.md", campaign)
    return 0


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cubin", type=Path, required=True)
    parser.add_argument("--sass", type=Path, required=True)
    parser.add_argument("--launcher", type=Path, required=True)
    parser.add_argument(
        "--patcher",
        type=Path,
        default=Path(__file__).resolve().parent / "patch-sass-stall.py",
    )
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args(argv[1:])
    try:
        return run_campaign(arguments)
    except (CampaignError, OSError, ValueError) as problem:
        print("lsu-frontend-campaign: %s" % problem, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
