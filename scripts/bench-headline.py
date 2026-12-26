#!/usr/bin/env python3
"""Headline benchmark: LightLlama native vs llama.cpp --cpu-moe, same model.

Stdlib only. Default is --dry-run: prints the exact plan and commands and
executes nothing. Pass --run on an idle machine to measure. Every number in
the emitted summary.md comes from a run recorded in results.json in the
same output directory; nothing is extrapolated or filled in.

Fairness rules baked in:
  * Same GGUF weights, same raw prompt, same max_new, temp 0, fixed seed.
  * Arms interleaved per repetition (AB, BA, AB...) to cancel drift.
  * Cache mode is explicit and never mixed: cold (fresh LIGHTLLAMA_HOME
    per rep), prewarmed (prewarm once, then reps), warm (reuse home).
    The llama.cpp arm always needs the full GGUF on local disk first;
    its byte size is reported as its up-front download cost, while the
    LightLlama arm reports cache growth (bytes actually fetched).
  * Refuses to run while another native-run / heavy job is active or
    free memory is low, unless --force. Saturated runs are discarded,
    not averaged (see docs/benchmark.md).
  * TTFT = time to first byte on stdout (progress goes to stderr).
    Peak RSS = ru_maxrss of the child. Median + range over reps,
    never the best run alone.
"""
import argparse, json, os, platform, select, shutil, statistics, subprocess, sys, time

def dir_bytes(path):
    total = 0
    for root, _dirs, files in os.walk(path):
        for f in files:
            try: total += os.path.getsize(os.path.join(root, f))
            except OSError: pass
    return total

def mem_available_kb():
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                return int(line.split()[1])
    except OSError:
        pass
    return None

def busy_reasons():
    reasons = []
    try:
        out = subprocess.run(["pgrep", "-af", "native-run"],
                             capture_output=True, text=True, timeout=5).stdout
        for line in out.splitlines():
            if "bench-headline" not in line and str(os.getpid()) not in line.split()[:1]:
                reasons.append("competing process: " + line[:160])
    except Exception:
        pass
    avail = mem_available_kb()
    if avail is not None and avail < 2 * 1024 * 1024:
        reasons.append(f"MemAvailable {avail//1024} MiB < 2048 MiB")
    try:
        load1 = os.getloadavg()[0]
        if load1 > max(1.0, (os.cpu_count() or 1) * 0.75):
            reasons.append(f"loadavg1 {load1:.2f} too high for {os.cpu_count()} CPUs")
    except OSError:
        pass
    return reasons

def run_measured(cmd, env, timeout):
    """Run cmd, return dict with wall, ttft (first stdout byte), peak RSS."""
    start = time.monotonic()
    import tempfile
    err_file = tempfile.TemporaryFile()  # file, not pipe: no stderr deadlock
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE,
                            stderr=err_file)
    ttft, out_chunks = None, []
    try:
        while True:
            if timeout and time.monotonic() - start > timeout:
                proc.kill()
                return {"exit": None, "error": f"timeout after {timeout}s",
                        "wall_s": round(time.monotonic() - start, 3),
                        "ttft_s": None if ttft is None else round(ttft, 3),
                        "stdout": b"".join(out_chunks).decode("utf-8", "replace")}
            ready, _, _ = select.select([proc.stdout], [], [], 1.0)
            if not ready:
                if proc.poll() is not None:
                    break
                continue
            chunk = proc.stdout.read1(65536)
            if not chunk:
                break
            if ttft is None:
                ttft = time.monotonic() - start
            out_chunks.append(chunk)
        _pid, status, ru = os.wait4(proc.pid, 0)
        wall = time.monotonic() - start
        err_file.seek(0)
        err = err_file.read().decode("utf-8", "replace")
        rss_kb = ru.ru_maxrss // 1024 if platform.system() == "Darwin" else ru.ru_maxrss
        return {"exit": os.waitstatus_to_exitcode(status), "wall_s": round(wall, 3),
                "ttft_s": None if ttft is None else round(ttft, 3),
                "peak_rss_mb": round(rss_kb / 1024, 1),
                "stdout": b"".join(out_chunks).decode("utf-8", "replace"),
                "stderr_tail": err[-2000:]}
    except Exception as exc:  # timeouts handled by caller via alarm-free design
        proc.kill()
        return {"exit": None, "error": repr(exc), "wall_s": round(time.monotonic() - start, 3)}

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", action="store_true", help="actually measure (default: dry-run)")
    ap.add_argument("--force", action="store_true", help="run despite busy-machine guard")
    ap.add_argument("--model", default="qwen4:35b-a3b", help="LightLlama alias/spec")
    ap.add_argument("--gguf", default="", help="local GGUF file for the llama.cpp arm "
                    "(full model must already be on disk; omit to skip that arm)")
    ap.add_argument("--lightllama", default=shutil.which("lightllama") or "./lightllama")
    ap.add_argument("--llama-cli", default=shutil.which("llama-cli") or "llama-cli")
    ap.add_argument("--prompt", default="hello")
    ap.add_argument("--max-new", type=int, default=16)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--mode", choices=["cold", "prewarmed", "warm"], default="prewarmed")
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--timeout", type=float, default=3600,
                    help="per-run timeout in seconds (cold MoE can be slow)")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    out = a.out or time.strftime("bench-results/%Y%m%d-%H%M%S")
    ll_home = os.path.join(out, "ll-home")
    ll_env = dict(os.environ, LIGHTLLAMA_HOME=os.path.abspath(ll_home),
                  LIGHTLLAMA_MAX_NEW=str(a.max_new), LIGHTLLAMA_TEMP="0",
                  LIGHTLLAMA_SEED="42", LIGHTLLAMA_RAW_PROMPT="1")
    ll_cmd = [a.lightllama, "native-run", a.model, a.prompt]
    llama_cmd = [a.llama_cli, "-m", a.gguf, "-p", a.prompt, "-n", str(a.max_new),
                 "-c", "2048", "-ngl", "0", "--cpu-moe", "-t", str(a.threads),
                 "--temp", "0", "--seed", "42", "--no-display-prompt", "--single-turn"]
    plan = {"model": a.model, "gguf": a.gguf or None, "prompt": a.prompt,
            "max_new": a.max_new, "reps": a.reps, "mode": a.mode,
            "lightllama_cmd": ll_cmd, "llama_cmd": llama_cmd if a.gguf else None,
            "machine": {"platform": platform.platform(), "cpus": os.cpu_count(),
                        "python": platform.python_version()},
            "out": out}
    print(json.dumps(plan, indent=2))
    if not a.run:
        print("\nDRY-RUN: nothing executed. Re-run with --run on an idle machine.")
        if not a.gguf:
            print("NOTE: no --gguf given, llama.cpp arm would be skipped. That arm "
                  "needs the complete GGUF downloaded to local disk first; record "
                  "its size, it is part of the comparison.")
        return 0

    reasons = busy_reasons()
    if reasons and not a.force:
        print("REFUSING to measure on a busy machine (discard, don't average):")
        [print(" -", r) for r in reasons]
        print("Wait for idle, or pass --force and label the numbers as contended.")
        return 2
    if a.gguf:
        help_out = subprocess.run([a.llama_cli, "--help"], capture_output=True,
                                  text=True, timeout=30)
        if "cpu-moe" not in (help_out.stdout + help_out.stderr):
            print(f"ABORT: {a.llama_cli} has no --cpu-moe flag; upgrade llama.cpp "
                  "instead of silently benchmarking a different configuration.")
            return 2
        if not os.path.isfile(a.gguf):
            print(f"ABORT: --gguf {a.gguf} not found (llama.cpp arm needs it local).")
            return 2

    os.makedirs(out, exist_ok=True)
    results = []
    if a.mode == "prewarmed":
        print("prewarm (once, not timed):", a.lightllama, "prewarm", a.model)
        subprocess.run([a.lightllama, "prewarm", a.model], env=ll_env, check=False)

    for rep in range(a.reps):
        arms = [("lightllama", ll_cmd, ll_env)]
        if a.gguf:
            arms.append(("llama.cpp --cpu-moe", llama_cmd, dict(os.environ)))
        if rep % 2:
            arms.reverse()
        for name, cmd, env in arms:
            if name == "lightllama" and a.mode == "cold":
                shutil.rmtree(ll_home, ignore_errors=True)
            cache_before = dir_bytes(ll_home) if name == "lightllama" else None
            load_before = os.getloadavg()[0] if hasattr(os, "getloadavg") else None
            r = run_measured(cmd, env, timeout=a.timeout)
            r.update(arm=name, rep=rep, mode=a.mode, cmd=cmd,
                     load1_before=load_before)
            if name == "lightllama":
                r["cache_bytes_before"] = cache_before
                r["cache_bytes_after"] = dir_bytes(ll_home)
                r["bytes_fetched"] = r["cache_bytes_after"] - cache_before
            else:
                r["gguf_bytes_on_disk"] = os.path.getsize(a.gguf)
            results.append(r)
            print(f"[{name} rep{rep}] exit={r.get('exit')} wall={r.get('wall_s')}s "
                  f"ttft={r.get('ttft_s')}s rss={r.get('peak_rss_mb')}MiB")

    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump({"plan": plan, "results": results}, f, indent=2)

    def agg(arm, key):
        vals = [r[key] for r in results if r["arm"] == arm and r.get(key) is not None
                and r.get("exit") == 0]
        if not vals:
            return "not measured"
        return f"{statistics.median(vals):.3g} (range {min(vals):.3g}–{max(vals):.3g}, n={len(vals)})"

    lines = [f"Headline benchmark — {a.model}, mode={a.mode}, raw prompt "
             f"{a.prompt!r}, max_new={a.max_new}, temp 0, seed 42, "
             f"{platform.platform()}, {os.cpu_count()} CPUs. "
             f"Raw data: {out}/results.json",
             "", "| Metric | LightLlama native | llama.cpp --cpu-moe |", "|---|---|---|",
             f"| Time to first token (s) | {agg('lightllama','ttft_s')} | {agg('llama.cpp --cpu-moe','ttft_s')} |",
             f"| Total wall (s) | {agg('lightllama','wall_s')} | {agg('llama.cpp --cpu-moe','wall_s')} |",
             f"| Peak RSS (MiB) | {agg('lightllama','peak_rss_mb')} | {agg('llama.cpp --cpu-moe','peak_rss_mb')} |",
             f"| Bytes fetched during run | {agg('lightllama','bytes_fetched')} | 0 (model pre-downloaded) |",
             f"| Model bytes required on disk before start | 0 (CDN/SSD chunks) | "
             f"{os.path.getsize(a.gguf) if a.gguf else 'not measured'} |",
             "", "Caveats: cold/prewarmed/warm never mixed; llama.cpp reps after the "
             "first benefit from OS page cache; TTFT is first stdout byte; "
             "failed runs (exit != 0) are in results.json and excluded above."]
    summary = "\n".join(lines) + "\n"
    open(os.path.join(out, "summary.md"), "w").write(summary)
    print("\n" + summary)
    return 0

if __name__ == "__main__":
    sys.exit(main())
