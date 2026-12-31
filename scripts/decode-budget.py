#!/usr/bin/env python3
"""Sensitivity analysis from measured aggregate counters, not a Metal simulator.

Use the supplied example values or pass a perf log copied from the terminal.
The grouping bound ignores layer boundaries and cold readiness; hypothetical
savings explicitly depend on an assumed *non-overlapping* host cost.
"""
import argparse
import json
import math
import re
from pathlib import Path


def analyze(tokens, rate, commands, groups, jobs, device, widths):
    if min(tokens, rate, commands, groups, jobs) <= 0 or device < 0:
        raise ValueError("positive counters and nonnegative device time required")
    elapsed = tokens / rate
    scenarios = []
    for width in widths:
        optimistic_groups = math.ceil(jobs / width)
        removed = max(0, groups - optimistic_groups)
        scenarios.append({
            "group_width": width,
            "optimistic_minimum_groups": optimistic_groups,
            "optimistic_max_groups_removed": removed,
            "total_command_fraction_removed": removed / commands,
            "hypothetical_rates": {
                str(ms): tokens / (elapsed - removed * ms / 1000)
                for ms in (0.25, 0.5, 1, 2)
                if elapsed > removed * ms / 1000
            },
        })
    return {
        "decode_seconds_from_reported_rate": elapsed,
        "current_ms_per_token": 1000 / rate,
        "gpu_device_seconds_whole_request": device,
        "group_jobs_mean": jobs / groups,
        "targets": [
            {"tok_s": t, "decode_seconds": tokens / t,
             "seconds_to_remove": max(0, elapsed - tokens / t)}
            for t in (2, 3, 5)
        ],
        "scenarios": scenarios,
        "warning": "Aggregate packing bound, not a speed prediction; device time includes prefill. Parallel sums cannot be added.",
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--log", type=Path, help="one perf report or a series; uses last complete report")
    p.add_argument("--tokens", type=int, default=130)
    p.add_argument("--rate", type=float, default=1.47)
    p.add_argument("--commands", type=int, default=28229)
    p.add_argument("--groups", type=int, default=2905)
    p.add_argument("--jobs", type=int, default=25594)
    p.add_argument("--device", type=float, default=30.956)
    a = p.parse_args()
    if a.log:
        blocks = a.log.read_text().split("[perf] tokens=")
        for block in reversed(blocks[1:]):
            vals = dict(re.findall(r"\b(\w+)=([\d.]+)", "tokens=" + block))
            fields = ("tokens", "decode_tok_s", "commands", "spec_moe_groups", "spec_moe_jobs", "gpu_device_s")
            if all(f in vals for f in fields):
                a.tokens, a.rate, a.commands, a.groups, a.jobs, a.device = (
                    int(vals[fields[0]]), float(vals[fields[1]]), int(vals[fields[2]]),
                    int(vals[fields[3]]), int(vals[fields[4]]), float(vals[fields[5]]))
                break
        else:
            p.error("no complete speculative performance report found")
    print(json.dumps(analyze(a.tokens, a.rate, a.commands, a.groups, a.jobs, a.device, (9, 12, 16)), indent=2))


if __name__ == "__main__":
    main()
