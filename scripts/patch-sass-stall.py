#!/usr/bin/env python3
"""Patch an explicitly selected SASS memory instruction's stall field.

The CUDA compiler places a static schedule in each SASS control word.  For a
microbenchmark that is intended to expose hardware admission, that schedule
can hide the hardware's back-pressure.  This tool changes only the stall
nibble (and, optionally, the yield bit) after checking every original 128-bit
instruction encoding against the cuobjdump listing.

It is deliberately a cubin tool, not an executable/fatbin rewriter.  A caller
must compile the device source with ``nvcc -cubin`` and launch the resulting
cubin through the CUDA Driver API.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import re
import struct
from pathlib import Path


STALL_SHIFT = 41
STALL_MASK = 0xF << STALL_SHIFT
YIELD_BIT = 1 << 45
DEFAULT_OPCODE_RE = r"^(?:@[!A-Za-z0-9_]+\s+)?(?:LDG|LDS|STG|STS)\b"


class PatchError(RuntimeError):
    """A listing or cubin did not satisfy the patch contract."""


@dataclass(frozen=True)
class Instruction:
    section: str
    address: int
    text: str
    low: int
    high: int


def _bounded_slice(data: bytearray, offset: int, size: int, label: str) -> memoryview:
    if offset < 0 or size < 0 or offset > len(data) or size > len(data) - offset:
        raise PatchError("%s lies outside the cubin" % label)
    return memoryview(data)[offset : offset + size]


def _section_table(data: bytearray) -> dict[str, tuple[int, int]]:
    if len(data) < 0x40 or data[:4] != b"\x7fELF":
        raise PatchError("input is not an ELF cubin")
    if data[4] != 2 or data[5] != 1:
        raise PatchError("cubin must be a little-endian ELF64 file")
    e_shoff = struct.unpack_from("<Q", data, 0x28)[0]
    e_shentsize = struct.unpack_from("<H", data, 0x3A)[0]
    e_shnum = struct.unpack_from("<H", data, 0x3C)[0]
    e_shstrndx = struct.unpack_from("<H", data, 0x3E)[0]
    if e_shentsize < 0x40 or e_shnum == 0 or e_shstrndx >= e_shnum:
        raise PatchError("cubin has an invalid ELF section table")
    table_size = e_shentsize * e_shnum
    _bounded_slice(data, e_shoff, table_size, "section table")

    raw_sections: list[tuple[int, int, int]] = []
    for index in range(e_shnum):
        offset = e_shoff + index * e_shentsize
        name = struct.unpack_from("<I", data, offset)[0]
        section_offset = struct.unpack_from("<Q", data, offset + 0x18)[0]
        section_size = struct.unpack_from("<Q", data, offset + 0x20)[0]
        _bounded_slice(data, section_offset, section_size, "section %d" % index)
        raw_sections.append((name, section_offset, section_size))

    _, names_offset, names_size = raw_sections[e_shstrndx]
    names = bytes(_bounded_slice(data, names_offset, names_size, "section names"))

    def name_at(offset: int) -> str:
        if offset >= len(names):
            raise PatchError("section name offset is outside .shstrtab")
        end = names.find(b"\0", offset)
        if end < 0:
            raise PatchError("section name is not NUL terminated")
        try:
            return names[offset:end].decode("ascii")
        except UnicodeDecodeError as problem:
            raise PatchError("section name is not ASCII") from problem

    sections: dict[str, tuple[int, int]] = {}
    for name_offset, section_offset, section_size in raw_sections:
        name = name_at(name_offset)
        if name in sections:
            raise PatchError("cubin repeats section name %s" % name)
        sections[name] = (section_offset, section_size)
    return sections


def parse_sass(path: Path, instruction_pattern: str = DEFAULT_OPCODE_RE) -> list[Instruction]:
    """Parse instruction encodings from a cuobjdump SASS listing."""
    try:
        target = re.compile(instruction_pattern)
    except re.error as problem:
        raise PatchError("invalid instruction regex: %s" % problem) from problem

    architecture = ""
    section = None
    instructions: list[Instruction] = []
    lines = path.read_text(encoding="utf-8").splitlines()
    index = 0
    while index < len(lines):
        line = lines[index]
        arch = re.match(r"\s*arch\s*=\s*(\S+)\s*$", line)
        if arch is None:
            arch = re.match(r"\s*code\s+for\s+(\S+)\s*$", line)
        if arch:
            architecture = arch.group(1)
            section = None
            index += 1
            continue
        function = re.search(r"Function\s*:\s*(\S+)", line)
        if function:
            section = ".text." + function.group(1) if architecture == "sm_89" else None
            index += 1
            continue
        if section is None:
            index += 1
            continue
        match = re.match(
            r"\s*/\*([0-9a-fA-F]+)\*/\s+(.*?)\s*;\s*/\*\s*(0x[0-9a-fA-F]+)\s*\*/\s*$",
            line,
        )
        if match and index + 1 < len(lines):
            next_match = re.search(r"/\*\s*(0x[0-9a-fA-F]+)\s*\*/", lines[index + 1])
            if next_match:
                instructions.append(
                    Instruction(
                        section=section,
                        address=int(match.group(1), 16),
                        text=match.group(2).strip(),
                        low=int(match.group(3), 16),
                        high=int(next_match.group(1), 16),
                    )
                )
                index += 2
                continue
        index += 1
    if not instructions:
        raise PatchError("SASS listing has no sm_89 instruction encodings")
    return instructions


def patch_cubin(
    cubin: Path,
    listing: Path,
    output: Path,
    stall: int,
    zero_yield: bool,
    instruction_pattern: str = DEFAULT_OPCODE_RE,
    function_pattern: str | None = None,
    address_filters: dict[str, set[int]] | None = None,
) -> int:
    if stall < 0 or stall > 15:
        raise PatchError("stall must be in 0..15")
    try:
        opcode = re.compile(instruction_pattern)
        function = re.compile(function_pattern) if function_pattern else None
    except re.error as problem:
        raise PatchError("invalid selection regex: %s" % problem) from problem

    original = bytearray(cubin.read_bytes())
    sections = _section_table(original)
    instructions = parse_sass(listing, instruction_pattern)
    selected = []
    for item in instructions:
        function_name = item.section.removeprefix(".text.")
        if not opcode.search(item.text):
            continue
        if function is not None and not function.search(function_name):
            continue
        if address_filters is not None:
            if function_name not in address_filters or item.address not in address_filters[function_name]:
                continue
        selected.append(item)
    if not selected:
        raise PatchError("selection matched no SASS instructions")
    if address_filters is not None:
        found: dict[str, set[int]] = {}
        for item in selected:
            found.setdefault(item.section.removeprefix(".text."), set()).add(item.address)
        missing = [
            "%s:0x%x" % (name, address)
            for name, addresses in address_filters.items()
            for address in sorted(addresses)
            if address not in found.get(name, set())
        ]
        if missing:
            raise PatchError("address selection did not match SASS instructions: %s" %
                             ", ".join(missing))

    patched = bytearray(original)
    count = 0
    for item in selected:
        if item.section not in sections:
            raise PatchError("SASS section %s is absent from the cubin" % item.section)
        section_offset, section_size = sections[item.section]
        if item.address % 16 != 0 or item.address + 16 > section_size:
            raise PatchError(
                "%s+0x%x is not a complete 16-byte instruction" % (item.section, item.address)
            )
        file_offset = section_offset + item.address
        _bounded_slice(patched, file_offset, 16, "instruction %s+0x%x" % (item.section, item.address))
        low, high = struct.unpack_from("<QQ", patched, file_offset)
        if low != item.low or high != item.high:
            raise PatchError(
                "encoding mismatch at %s+0x%x: listing %016x %016x, cubin %016x %016x"
                % (item.section, item.address, item.low, item.high, low, high)
            )
        new_high = (high & ~STALL_MASK) | (stall << STALL_SHIFT)
        if zero_yield:
            new_high &= ~YIELD_BIT
        struct.pack_into("<QQ", patched, file_offset, low, new_high)
        count += 1

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(patched)
    return count


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cubin", type=Path, required=True)
    parser.add_argument("--sass", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stall", type=int, default=1)
    parser.add_argument("--zero-yield", action="store_true")
    parser.add_argument("--instruction-regex", default=DEFAULT_OPCODE_RE)
    parser.add_argument("--function-regex")
    parser.add_argument(
        "--address",
        action="append",
        default=[],
        metavar="FUNCTION:ADDRESS",
        help="patch only this function PC; may be repeated (ADDRESS accepts 0x prefix)",
    )
    arguments = parser.parse_args(argv[1:])
    address_filters: dict[str, set[int]] | None = None
    if arguments.address:
        address_filters = {}
        for value in arguments.address:
            if ":" not in value:
                parser.error("--address must be FUNCTION:ADDRESS")
            function_name, address_text = value.rsplit(":", 1)
            if not function_name:
                parser.error("--address has an empty function name")
            try:
                address = int(address_text, 0)
            except ValueError:
                parser.error("--address has a non-numeric PC: %s" % address_text)
            address_filters.setdefault(function_name, set()).add(address)
    try:
        count = patch_cubin(
            arguments.cubin,
            arguments.sass,
            arguments.output,
            arguments.stall,
            arguments.zero_yield,
            arguments.instruction_regex,
            arguments.function_regex,
            address_filters,
        )
    except (OSError, PatchError) as problem:
        parser.error(str(problem))
    print("patched_instructions=%d output=%s stall=%d zero_yield=%s" %
          (count, arguments.output, arguments.stall, arguments.zero_yield))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(__import__("sys").argv))
