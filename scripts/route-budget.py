#!/usr/bin/env python3
"""Audit indexed MoE weights and replay observed expert requests at RAM budgets.

No GGUF downloads, token IDs, or prompt text. JSONL trace is produced by
LIGHTLLAMA_EXPERT_TRACE; batched prefill traces are sampled by the engine,
so this is a trace-driven cache estimate, not the actual runtime bandwidth.
"""
import argparse
import base64
import collections
import gzip
import json
from pathlib import Path

MIB = 1 << 20


def load_index(path):
    raw = Path(path).read_bytes()
    if str(path).endswith(".b64"):
        raw = base64.b64decode(raw)
    if raw.startswith(b"\x1f\x8b"):
        raw = gzip.decompress(raw)
    return json.loads(raw)


def audit(index, layers, top_k):
    expert = collections.defaultdict(int)
    fixed = collections.defaultdict(int)
    routed_names = {e["n"] for e in index["entries"] if e.get("e", -1) >= 0}
    globals_ = {}
    seen = set()
    for e in index["entries"]:
        layer, eid = e.get("ly", -1), e.get("e", -1)
        key = (e["n"], eid, e.get("sh", 0), e["s"], e["l"])
        if key in seen:
            continue
        seen.add(key)
        if eid >= 0:
            if 0 <= layer < layers:
                expert[layer, eid] += e["l"]
        elif e["n"] not in routed_names:
            if 0 <= layer < layers:
                fixed[layer] += e["l"]
            elif layer < 0:
                globals_[e["n"]] = globals_.get(e["n"], 0) + e["l"]
    lower = upper = 0
    per_layer = []
    grouped = collections.defaultdict(list)
    for (layer, _), size in expert.items():
        grouped[layer].append(size)
    for layer in range(layers):
        sizes = sorted(grouped[layer])
        if sizes and len(sizes) < top_k:
            raise ValueError(f"layer {layer}: only {len(sizes)} indexed experts")
        lo, hi = sum(sizes[:top_k]), sum(sizes[-top_k:])
        lower += lo
        upper += hi
        per_layer.append(dict(layer=layer, fixed_bytes=fixed[layer], experts=len(sizes),
                              active_expert_min_bytes=lo, active_expert_max_bytes=hi))
    return expert, dict(
        model=index.get("name"), file_bytes=sum(s.get("content_length", 0) for s in index.get("shards", [])),
        included_layers=layers, top_k=top_k, fixed_layer_bytes=sum(fixed.values()),
        routed_total_bytes=sum(expert.values()), active_expert_min_bytes=lower,
        active_expert_max_bytes=upper, global_tensors_bytes=globals_, layers=per_layer)


def replay(expert, path, budgets):
    states = [(cap, collections.OrderedDict(), dict(hits=0, misses=0, hit_bytes=0,
              miss_bytes=0, resident_bytes=0, evictions=0)) for cap in budgets]
    unknown = 0
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            for eid in dict.fromkeys(row["experts"]):
                key = (row["layer"], eid)
                size = expert.get(key)
                if size is None:
                    unknown += 1
                    continue
                for cap, cache, stats in states:
                    if key in cache:
                        cache.move_to_end(key)
                        stats["hits"] += 1
                        stats["hit_bytes"] += size
                        continue
                    stats["misses"] += 1
                    stats["miss_bytes"] += size
                    if size > cap:
                        continue
                    while stats["resident_bytes"] + size > cap:
                        _, old = cache.popitem(last=False)
                        stats["resident_bytes"] -= old
                        stats["evictions"] += 1
                    cache[key] = size
                    stats["resident_bytes"] += size
    report = []
    for cap, _, stats in states:
        total = stats["hit_bytes"] + stats["miss_bytes"]
        report.append(dict(budget_bytes=cap, byte_hit_rate=stats["hit_bytes"]/total if total else None, **stats))
    return dict(unknown_expert_requests=unknown, expert_only_lru=report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", help="model index .json, .json.gz or .json.gz.b64")
    parser.add_argument("--layers", type=int, required=True, help="executed trunk layers, excluding MTP")
    parser.add_argument("--top-k", type=int, required=True)
    parser.add_argument("--trace")
    parser.add_argument("--cache-mib", nargs="+", type=int, default=[256, 512, 1024, 2048, 4096])
    args = parser.parse_args()
    if args.layers <= 0 or args.top_k <= 0 or any(x < 0 for x in args.cache_mib):
        parser.error("layers and top-k must be positive; budgets nonnegative")
    weights, result = audit(load_index(args.index), args.layers, args.top_k)
    if args.trace:
        result["trace"] = replay(weights, args.trace, [x*MIB for x in args.cache_mib])
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
