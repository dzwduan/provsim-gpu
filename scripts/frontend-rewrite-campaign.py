#!/usr/bin/env python3
"""Rewrite, verify and run the uniform-seat and L0 instruction-cache probes.

Both experiments start from a template cubin whose timed region is a POPC chain
that ptxas emits one instruction per source statement. The chain is a
placeholder: this script writes the 128-bit encodings the experiment needs over
it, keeps every instruction outside the region exactly as ptxas emitted it, and
accepts a rewritten cubin only after cuobjdump prints the intended instruction
at every rewritten address. It then runs the cubin through
microbench/region_cubin_launcher.cu and records the raw cycle counts.

    seat      microbench/uniform_seat_probe.cu: independent UIADD3, ULDC, UMOV
              and NOP streams, alone and interleaved in pairs.
    geometry  microbench/icache_geometry_probe.cu: k one-line blocks S bytes
              apart, executed once per pass in a non-sequential order.

docs/validation/uniform-pipe-l0-geometry-rtx4090-20261019.md states the
interpretation rule of each experiment; this script only measures.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import re
import statistics
import struct
import subprocess
import sys


SCRIPT_DIR = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("patch_sass_stall", SCRIPT_DIR / "patch-sass-stall.py")
patch_sass_stall = importlib.util.module_from_spec(_spec)
# dataclasses resolves the module's string annotations through sys.modules.
sys.modules[_spec.name] = patch_sass_stall
_spec.loader.exec_module(patch_sass_stall)

FATAL_RE = re.compile(r"error|invalid", re.IGNORECASE)
SAMPLE_RE = re.compile(
    r"^label=(\S+) kernel=(\S+) passes=(\d+) repetition=(\d+) warp=(\d+) cycles=(\d+)$")

# Control field of the high word, bits 41..63: stall [0:3], yield [4], write
# barrier [5:7] (7 = none), read barrier [8:10] (7 = none), wait mask [11:16].
# This is the value ptxas writes on back-to-back fixed-latency instructions
# with a one-cycle stall, for example its own "ULDC UR4, c[0x0][0x160]".
CONTROL_STALL1 = 0x7F1 << 41


class CampaignError(RuntimeError):
    """A template, rewrite or run did not satisfy the experiment contract."""


# ---------------------------------------------------------------- encodings


def enc_uiadd3(rd: int, imm: int) -> tuple[int, int]:
    """UIADD3 URd, URZ, imm, URZ."""
    return (imm << 32) | (0x3F << 24) | (rd << 16) | 0x7890, 0x0FFFE03F | CONTROL_STALL1


def enc_uldc(rd: int, offset: int) -> tuple[int, int]:
    """ULDC URd, c[0x0][offset]."""
    return ((offset // 4) << 40) | (rd << 16) | 0x7AB9, 0x00000800 | CONTROL_STALL1


def enc_umov(rd: int, imm: int) -> tuple[int, int]:
    """UMOV URd, imm."""
    return (imm << 32) | (rd << 16) | 0x7882, CONTROL_STALL1


def enc_nop(stall: int = 1) -> tuple[int, int]:
    return 0x7918, (CONTROL_STALL1 & ~(0xF << 41)) | (stall << 41)


def enc_bra(pc: int, target: int, control_high: int) -> tuple[int, int]:
    """Unconditional BRA with ptxas's own control bits for a BRA."""
    offset = target - (pc + 16)
    field = offset & ((1 << 50) - 1)
    low = ((field & 0xFFFFFFFF) << 32) | 0x7947
    high = (control_high & ~0x3FFFF) | (field >> 32)
    return low, high


# ---------------------------------------------------------------- utilities


def run(command: list[str], **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run(command, check=False, text=True, capture_output=True, **kwargs)


def dump_sass(cuobjdump: str, cubin: Path, listing: Path) -> None:
    result = run([cuobjdump, "-sass", str(cubin)])
    if result.returncode != 0:
        raise CampaignError("cuobjdump %s failed: %s" % (cubin, result.stderr.strip()))
    listing.write_text(result.stdout, encoding="utf-8")


def function_code(listing: Path, function: str) -> dict[int, tuple[str, int, int]]:
    code = {}
    for item in patch_sass_stall.parse_sass(listing, r"."):
        if item.section == ".text." + function:
            code[item.address] = (item.text, item.low, item.high)
    if not code:
        raise CampaignError("%s has no sm_89 code for %s" % (listing, function))
    return code


def write_rewrite(template: Path, function: str, code: dict, replacements: dict[int, tuple[int, int]],
                  output: Path) -> None:
    data = bytearray(template.read_bytes())
    sections = patch_sass_stall._section_table(data)
    section = ".text." + function
    if section not in sections:
        raise CampaignError("%s is absent from %s" % (section, template))
    base, size = sections[section]
    for address, (low, high) in replacements.items():
        if address % 16 or address + 16 > size:
            raise CampaignError("%s+0x%x is not an instruction slot" % (section, address))
        old_low, old_high = struct.unpack_from("<QQ", data, base + address)
        if (old_low, old_high) != code[address][1:]:
            raise CampaignError("template encoding at %s+0x%x does not match its listing"
                                % (section, address))
        struct.pack_into("<QQ", data, base + address, low, high)
    output.write_bytes(data)


def verify(cuobjdump: str, cubin: Path, function: str, expected: dict[int, str]) -> None:
    listing = cubin.with_suffix(".sass")
    dump_sass(cuobjdump, cubin, listing)
    code = function_code(listing, function)
    for address, pattern in sorted(expected.items()):
        text = code.get(address, ("<missing>", 0, 0))[0]
        if not re.fullmatch(pattern, text):
            raise CampaignError("%s 0x%x reads %r, expected %r" % (cubin.name, address, text, pattern))


def launch(launcher: Path, cubin: Path, kernel: str, threads: int, passes: int, repetitions: int,
           label: str) -> tuple[str, list[dict]]:
    result = run([str(launcher), str(cubin), kernel, str(threads), str(passes), str(repetitions), label])
    if result.returncode != 0 or FATAL_RE.search(result.stderr):
        raise CampaignError("launcher failed on %s: %s" % (label, result.stderr.strip()))
    clock = ""
    samples = []
    for line in result.stdout.splitlines():
        if line.startswith("clock="):
            clock = line[len("clock="):]
            continue
        match = SAMPLE_RE.match(line)
        if not match:
            raise CampaignError("unparsed launcher line: %r" % line)
        samples.append({"label": match.group(1), "kernel": match.group(2),
                        "passes": int(match.group(3)), "repetition": int(match.group(4)),
                        "warp": int(match.group(5)), "cycles": int(match.group(6))})
    if len(samples) != repetitions * threads // 32 or any(s["cycles"] <= 0 for s in samples):
        raise CampaignError("launcher returned incomplete or non-positive cycles for %s" % label)
    return clock, samples


def describe(values: list[float]) -> dict:
    return {"median": statistics.median(values), "min": min(values), "max": max(values),
            "count": len(values)}


# ---------------------------------------------------------------- seat


SEAT_SINGLE = ("uiadd3", "uldc", "umov", "nop")
SEAT_PAIRS = (("uiadd3", "uldc"), ("uiadd3", "umov"), ("uldc", "umov"))
SEAT_SINGLE_N = (256, 512, 1024)
SEAT_PAIR_N = (256, 512)
ULDC_OFFSETS = (0x160, 0x164, 0x168, 0x16C)


def seat_instruction(kind: str, index: int, register_base: int) -> tuple[tuple[int, int], str]:
    rd = register_base + index % 8
    if kind == "uiadd3":
        imm = index % 255 + 1
        return enc_uiadd3(rd, imm), r"UIADD3 UR%d, URZ, 0x%x, URZ" % (rd, imm)
    if kind == "uldc":
        offset = ULDC_OFFSETS[index % len(ULDC_OFFSETS)]
        return enc_uldc(rd, offset), r"ULDC UR%d, c\[0x0\]\[0x%x\]" % (rd, offset)
    if kind == "umov":
        imm = index % 255 + 1
        return enc_umov(rd, imm), r"UMOV UR%d, 0x%x" % (rd, imm)
    if kind == "nop":
        return enc_nop(), r"NOP"
    raise CampaignError("unknown seat instruction %s" % kind)


def seat_region(code: dict, slots: int) -> list[int]:
    clocks = [a for a, (text, _, _) in sorted(code.items()) if re.fullmatch(r"CS2R R\d+, SR_CLOCKLO", text)]
    if len(clocks) != 2:
        raise CampaignError("expected two clock reads, found %d" % len(clocks))
    region = [a for a in sorted(code) if clocks[0] < a < clocks[1]]
    if len(region) != slots or any(not code[a][0].startswith("POPC ") for a in region):
        raise CampaignError("template region is not %d POPC placeholders" % slots)
    return region


def run_seat(arguments: argparse.Namespace) -> int:
    out = arguments.output
    out.mkdir(parents=True, exist_ok=True)
    listing = out / "uniform-seat-template.sass"
    dump_sass(arguments.cuobjdump, arguments.cubin, listing)
    variants = [(kind, (kind,), n) for kind in SEAT_SINGLE for n in SEAT_SINGLE_N]
    variants += [("+".join(pair), pair, n) for pair in SEAT_PAIRS for n in SEAT_PAIR_N]
    samples = []
    clock = ""
    for name, kinds, n in variants:
        slots = n * len(kinds)
        function = "uniform_seat_%d" % slots
        code = function_code(listing, function)
        region = seat_region(code, slots)
        replacements, expected = {}, {}
        for slot, address in enumerate(region):
            kind_index = slot % len(kinds)
            encoding, pattern = seat_instruction(kinds[kind_index], slot // len(kinds),
                                                 16 + 8 * kind_index)
            replacements[address] = encoding
            expected[address] = pattern
        label = "%s_n%d" % (name, n)
        cubin = out / ("seat-%s.cubin" % label)
        write_rewrite(arguments.cubin, function, code, replacements, cubin)
        verify(arguments.cuobjdump, cubin, function, expected)
        clock, rows = launch(arguments.launcher, cubin, function, 128, arguments.passes,
                             arguments.repetitions, label)
        for row in rows:
            row.update({"variant": name, "n": n, "slots": slots})
        samples += rows
        print("seat %s: median %s cycles" % (label, statistics.median(r["cycles"] for r in rows)),
              flush=True)
    summary = {"clock": clock, "passes": arguments.passes, "repetitions": arguments.repetitions,
               "threads": 128, "variants": {}}
    for name, _, n in variants:
        values = [r["cycles"] for r in samples if r["variant"] == name and r["n"] == n]
        summary["variants"]["%s_n%d" % (name, n)] = describe(values)
    (out / "seat-samples.json").write_text(json.dumps(samples, indent=1), encoding="utf-8")
    (out / "seat-summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 0


# ---------------------------------------------------------------- geometry


GEOMETRY_FUNCTION = "icache_geometry"
GEOMETRY_STRIDES = tuple(2048 << i for i in range(6))  # 2 KiB .. 64 KiB
GEOMETRY_BLOCKS = tuple(range(1, 17))
LINE = 128
BLOCK_BASE_OFFSET = 0x1400  # 5 KiB above the loop head line


def visit_order(k: int) -> list[int]:
    """Even block indices ascending, then odd ones descending, so that for k > 2
    no two blocks visited in a row are adjacent in address order except at the
    turn."""
    return list(range(0, k, 2)) + list(range(1, k, 2))[::-1]


def geometry_layout(code: dict) -> dict:
    addresses = sorted(code)
    backward = [a for a in addresses
                if re.fullmatch(r"BRA 0x[0-9a-f]+", code[a][0]) and int(code[a][0][4:], 16) < a]
    if not backward:
        raise CampaignError("no loop-back BRA in %s" % GEOMETRY_FUNCTION)
    loop_back = backward[0]
    head = int(code[loop_back][0][4:], 16)
    exits = [a for a in addresses if head < a < loop_back and "CALL.REL.NOINC" in code[a][0]]
    if len(exits) != 1:
        raise CampaignError("expected one loop exit, found %d" % len(exits))
    tail = exits[0]
    body = [a for a in addresses if head <= a < tail]
    control = [a for a in body if not code[a][0].startswith("POPC ")]
    texts = [code[a][0] for a in control]
    if len(texts) != 2 or not texts[0].startswith("IADD3 ") or not texts[1].startswith("ISETP.GE.AND P0"):
        raise CampaignError("loop body control is not one IADD3 and one ISETP: %r" % texts)
    if head % LINE:
        raise CampaignError("loop head 0x%x is not line aligned" % head)
    return {"head": head, "tail": tail, "loop_back": loop_back, "control": control}


def check_set_separation(layout: dict, stride: int, k: int) -> None:
    base = layout["head"] + BLOCK_BASE_OFFSET
    blocks = [base + j * stride for j in range(k)]
    auxiliary = [layout["head"], layout["tail"] - layout["tail"] % LINE,
                 layout["loop_back"] - layout["loop_back"] % LINE]
    if blocks[-1] + LINE > auxiliary[1]:
        raise CampaignError("blocks overrun the loop tail at S=%d k=%d" % (stride, k))
    for modulus in GEOMETRY_STRIDES:
        block_sets = {(b - base) % modulus // LINE for b in blocks}
        aux_sets = {(a - base) % modulus // LINE for a in auxiliary}
        if block_sets & aux_sets:
            raise CampaignError("loop control line shares a set with a block at S=%d k=%d "
                                "modulus=%d" % (stride, k, modulus))


def run_geometry(arguments: argparse.Namespace) -> int:
    out = arguments.output
    out.mkdir(parents=True, exist_ok=True)
    listing = out / "icache-geometry-template.sass"
    dump_sass(arguments.cuobjdump, arguments.cubin, listing)
    code = function_code(listing, GEOMETRY_FUNCTION)
    layout = geometry_layout(code)
    bra_control = code[layout["loop_back"]][2]
    head, tail = layout["head"], layout["tail"]
    increment, compare = layout["control"]
    samples = []
    clock = ""
    for stride in arguments.strides:
        for k in arguments.blocks:
            check_set_separation(layout, stride, k)
            base = head + BLOCK_BASE_OFFSET
            order = visit_order(k)
            if sorted(order) != list(range(k)):
                raise CampaignError("visit order for k=%d is not a permutation" % k)
            targets = [base + j * stride for j in order] + [tail]
            # ptxas gave the counter reset just before the head a short stall,
            # because its consumer was 1 MiB away. A copied IADD3 at the head
            # would read the stale counter on loop entry and leave after one
            # pass, so an 11-cycle NOP (the longest stall SM89 accepts on a NOP
            # with this yield bit) covers the reset's latency. It is the
            # same in every pass and cancels in the k differences.
            replacements = {head: enc_nop(11), head + 16: code[increment][1:],
                            head + 32: code[compare][1:],
                            head + 48: enc_bra(head + 48, targets[0], bra_control)}
            expected = {head: "NOP", head + 16: re.escape(code[increment][0]),
                        head + 32: re.escape(code[compare][0]),
                        head + 48: "BRA 0x%x" % targets[0], tail: re.escape(code[tail][0]),
                        layout["loop_back"]: "BRA 0x%x" % head}
            for position in range(k):
                block = targets[position]
                replacements[block] = enc_bra(block, targets[position + 1], bra_control)
                expected[block] = "BRA 0x%x" % targets[position + 1]
            label = "s%d_k%d" % (stride, k)
            cubin = out / ("geometry-%s.cubin" % label)
            write_rewrite(arguments.cubin, GEOMETRY_FUNCTION, code, replacements, cubin)
            verify(arguments.cuobjdump, cubin, GEOMETRY_FUNCTION, expected)
            for passes in (arguments.passes_low, arguments.passes_high):
                clock, rows = launch(arguments.launcher, cubin, GEOMETRY_FUNCTION, 32, passes,
                                     arguments.repetitions, label)
                for row in rows:
                    row.update({"stride": stride, "k": k})
                samples += rows
            cubin.unlink()
            cubin.with_suffix(".sass").unlink()
            print("geometry %s done" % label, flush=True)
    summary = {"clock": clock, "passes": [arguments.passes_low, arguments.passes_high],
               "repetitions": arguments.repetitions, "threads": 32, "layout": layout,
               "block_base_offset": BLOCK_BASE_OFFSET, "points": {}}
    span = arguments.passes_high - arguments.passes_low
    for stride in arguments.strides:
        for k in arguments.blocks:
            per_pass = []
            for repetition in range(arguments.repetitions):
                low = [r["cycles"] for r in samples if r["stride"] == stride and r["k"] == k
                       and r["passes"] == arguments.passes_low and r["repetition"] == repetition]
                high = [r["cycles"] for r in samples if r["stride"] == stride and r["k"] == k
                        and r["passes"] == arguments.passes_high and r["repetition"] == repetition]
                per_pass.append((high[0] - low[0]) / span)
            summary["points"]["s%d_k%d" % (stride, k)] = describe(per_pass) | {"samples": per_pass}
    (out / "geometry-samples.json").write_text(json.dumps(samples, indent=1), encoding="utf-8")
    (out / "geometry-summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps({key: round(value["median"], 2) for key, value in summary["points"].items()}))
    return 0


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment", choices=("seat", "geometry"))
    parser.add_argument("--cubin", type=Path, required=True, help="template cubin")
    parser.add_argument("--launcher", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cuobjdump", default="cuobjdump")
    parser.add_argument("--repetitions", type=int, default=7)
    parser.add_argument("--passes", type=int, default=4, help="seat: passes per launch")
    parser.add_argument("--passes-low", type=int, default=64)
    parser.add_argument("--passes-high", type=int, default=320)
    parser.add_argument("--strides", type=int, nargs="+", default=list(GEOMETRY_STRIDES))
    parser.add_argument("--blocks", type=int, nargs="+", default=list(GEOMETRY_BLOCKS))
    arguments = parser.parse_args(argv[1:])
    try:
        if arguments.experiment == "seat":
            return run_seat(arguments)
        return run_geometry(arguments)
    except (CampaignError, patch_sass_stall.PatchError) as problem:
        print("frontend-rewrite-campaign: %s" % problem, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
