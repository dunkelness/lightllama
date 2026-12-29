#!/usr/bin/env python3
"""Regenerate/check the generated Metal IQ codebook words from Go."""
import argparse
import re
from pathlib import Path

root = Path(__file__).resolve().parents[1]
go = (root / "internal/iqgrid/grids.go").read_text()
metal = root / "internal/gpu/shaders/metal/kernels.metal"

def grid(name, count):
    body = re.search(r"var " + name + r" = \[\d+\]uint\d+\{(.*?)\n\}", go, re.S)
    values = [int(x, 0) for x in re.findall(r"0x[0-9a-f]+|\d+", body.group(1))]
    if len(values) != count:
        raise ValueError(f"{name}: {len(values)} entries, expected {count}")
    return values

def table(name, values):
    return (
        f"constant uint {name}[{len(values)}] = {{\n"
        + "".join(
            "    " + ", ".join(f"0x{v:08x}u" for v in values[i:i+8]) + ",\n"
            for i in range(0, len(values), 8)
        )
        + "};\n"
    )

iq1 = [part for v in grid("IQ1S", 2048) for part in (v & 0xFFFFFFFF, v >> 32)]
iq3 = grid("IQ3S", 512)
begin = "// BEGIN GENERATED IQ GRID TABLES (internal/iqgrid/grids.go, GGML MIT)\n"
end = "// END GENERATED IQ GRID TABLES"
src = metal.read_text()
a = src.index(begin) + len(begin)
b = src.index(end, a)
expected = src[:a] + table("ll_iq1s_grid", iq1) + table("ll_iq3s_grid", iq3) + table("ll_iq2_signs", grid("SignsIQ2XS", 128)) + table("ll_iq2xxs_grid", [part for v in grid("IQ2XXS", 256) for part in (v & 0xFFFFFFFF, v >> 32)]) + table("ll_iq2xs_grid", [part for v in grid("IQ2XS", 512) for part in (v & 0xFFFFFFFF, v >> 32)]) + table("ll_iq2s_grid", [part for v in grid("IQ2S", 1024) for part in (v & 0xFFFFFFFF, v >> 32)]) + table("ll_iq3xxs_grid", grid("IQ3XXS", 256)) + src[b:]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--check", action="store_true")
args = parser.parse_args()
if args.check:
    if src != expected:
        raise SystemExit("Metal IQ tables differ; regenerate without --check")
    print("Metal IQ tables match canonical Go grids.")
else:
    metal.write_text(expected)
