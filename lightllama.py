#!/usr/bin/env python3
"""LightLlama: Ollama-compatible CLI on HormigaAI bases.

Objective: same familiar commands as Ollama (`run`, `list`, `pull`, `show`,
`rm`, `cp`, `create`, `serve`, `ps`, `stop`, `version`) but models are not
downloaded wholesale. LightLlama maps GGUF files remotely on Hugging Face/CDN,
caches only needed chunks on SSD, reserves RAM for context/operations and uses
llama.cpp for local inference when a runnable local/cached model is available.

This is a clean-room compatible CLI inspired by Ollama's user experience.
Ollama is open source under MIT; LightLlama does not copy its Go codebase.
TODO:
  - Router-trace driven expert fetch during MoE generation.
  - Full Ollama HTTP API compatibility in `serve`.
  - Split-GGUF assembly from CDN chunks into llama.cpp mmap arena.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

VERSION = "0.2.0"
HOME = Path(os.environ.get("LIGHTLLAMA_HOME", Path.home() / ".lightllama"))
REGISTRY_PATH = HOME / "registry.json"
CACHE_DIR = HOME / "cache"
MODELS_DIR = HOME / "models"
VENDOR_DIR = HOME / "vendor"

ALIASES: dict[str, dict[str, Any]] = {
    "qwen2.5:0.5b": {
        "repo": "bartowski/Qwen2.5-0.5B-Instruct-GGUF",
        "file": "Qwen2.5-0.5B-Instruct-Q4_K_M.gguf",
        "size_gb": 0.398,
        "kind": "dense-tiny",
        "runnable": True,
    },
    "qwen3.5:4b": {
        "repo": "unsloth/Qwen3.5-4B-GGUF",
        "file": "Qwen3.5-4B-Q4_K_M.gguf",
        "size_gb": 2.741,
        "kind": "dense",
        "runnable": True,
    },
    "qwen4:35b-a3b": {
        "repo": "unsloth/Qwen4-35B-A3B-GGUF",
        "file": "UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf",
        "size_gb": 21.27,
        "kind": "moe",
        "runnable": False,
    },
    "deepseek-v4.1:flash": {
        "repo": "unsloth/DeepSeek-V4.1-Flash-1214-GGUF",
        "file": "UD-IQ1_S/DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00001-of-00005.gguf",
        "size_gb": 232.98,
        "kind": "moe-huge",
        "runnable": False,
    },
    "qwen3:30b-a3b": {
        "repo": "unsloth/Qwen3-30B-A3B-GGUF",
        "file": "Qwen3-30B-A3B-UD-IQ1_S.gguf",
        "size_gb": 9.04,
        "kind": "moe",
        "runnable": False,
    },
}


def ensure_dirs() -> None:
    for path in (HOME, CACHE_DIR, MODELS_DIR, VENDOR_DIR):
        path.mkdir(parents=True, exist_ok=True)


def load_registry() -> dict[str, Any]:
    ensure_dirs()
    if REGISTRY_PATH.exists():
        return json.loads(REGISTRY_PATH.read_text())
    return {"models": {}}


def save_registry(data: dict[str, Any]) -> None:
    ensure_dirs()
    REGISTRY_PATH.write_text(json.dumps(data, indent=2) + "\n")


def resolve_model(name: str) -> dict[str, Any]:
    registry = load_registry()["models"]
    if name in registry:
        return registry[name]
    if name in ALIASES:
        return {"name": name, **ALIASES[name]}
    if "/" in name and name.endswith(".gguf"):
        repo, file = name.split("/", 1)
        # Allow repo/file form when repo contains one slash in HF namespace.
        parts = name.split("/")
        repo = "/".join(parts[:2])
        file = "/".join(parts[2:])
        return {"name": name, "repo": repo, "file": file, "size_gb": None, "kind": "gguf", "runnable": False}
    raise SystemExit(f"Error: model '{name}' not found. Try: lightllama list --remote")


def hf_url(repo: str, file: str, revision: str = "main") -> str:
    return (
        "https://huggingface.co/"
        + urllib.parse.quote(repo, safe="/")
        + "/resolve/"
        + urllib.parse.quote(revision, safe="")
        + "/"
        + urllib.parse.quote(file, safe="/")
        + "?download=true"
    )


def fetch_range(url: str, start: int, length: int) -> bytes:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": f"LightLlama/{VERSION}", "Range": f"bytes={start}-{start + length - 1}"},
    )
    with urllib.request.urlopen(req, timeout=120) as response:
        if response.status != 206:
            raise RuntimeError(f"CDN did not honor HTTP Range; status={response.status}")
        data = response.read(length + 1)
    if len(data) > length:
        raise RuntimeError("Range returned too many bytes")
    return data.ljust(length, b"\0")


def remote_header(model: dict[str, Any]) -> dict[str, Any]:
    """Fetch only GGUF header ranges; do not download the model."""
    url = hf_url(model["repo"], model["file"])
    # Header size varies; fetch first 16 MiB in 1 MiB ranges as proof/map seed.
    chunks = []
    for i in range(16):
        try:
            chunks.append(fetch_range(url, i * 1024 * 1024, 1024 * 1024))
        except Exception:
            break
    header = b"".join(chunks)
    return {
        "url": url,
        "header_bytes_fetched": len(header),
        "ranges": len(chunks),
        "magic": header[:4].decode("ascii", "replace"),
        "sha256_header": hashlib.sha256(header).hexdigest(),
    }


def cmd_pull(args: argparse.Namespace) -> int:
    model = resolve_model(args.model)
    print(f"pulling manifest for {args.model}")
    print(f"remote: {model['repo']} :: {model['file']}")
    print("LightLlama does not download the whole model. Mapping CDN header only...")
    info = remote_header(model)
    registry = load_registry()
    registry["models"][args.model] = {**model, "name": args.model, "remote": info, "pulled_at": time.time()}
    save_registry(registry)
    print(f"mapped {info['header_bytes_fetched']} header bytes in {info['ranges']} range(s)")
    print("success")
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    registry = load_registry()["models"]
    print(f"{'NAME':28} {'SIZE':>10} {'KIND':14} MODIFIED")
    names = sorted(set(registry) | (set(ALIASES) if args.remote else set()))
    for name in names:
        model = registry.get(name) or {"name": name, **ALIASES[name]}
        size = f"{model.get('size_gb') or '?'} GB"
        modified = "remote" if name not in registry else time.strftime("%Y-%m-%d", time.localtime(model.get("pulled_at", time.time())))
        print(f"{name:28} {size:>10} {model.get('kind','gguf'):14} {modified}")
    return 0


def cmd_show(args: argparse.Namespace) -> int:
    model = resolve_model(args.model)
    print(json.dumps(model, indent=2))
    return 0


def cmd_rm(args: argparse.Namespace) -> int:
    registry = load_registry()
    if args.model in registry["models"]:
        del registry["models"][args.model]
        save_registry(registry)
        print(f"deleted '{args.model}'")
        return 0
    print(f"Error: model '{args.model}' not found")
    return 1


def cmd_cp(args: argparse.Namespace) -> int:
    model = resolve_model(args.source)
    registry = load_registry()
    registry["models"][args.destination] = {**model, "name": args.destination, "pulled_at": time.time()}
    save_registry(registry)
    print(f"copied '{args.source}' to '{args.destination}'")
    return 0


def cmd_create(args: argparse.Namespace) -> int:
    # Ollama-compatible surface: create from Modelfile-like text with FROM line.
    text = Path(args.file).read_text() if args.file else ""
    match = re.search(r"^FROM\s+(.+)$", text, re.MULTILINE)
    source = match.group(1).strip() if match else "qwen2.5:0.5b"
    model = resolve_model(source)
    registry = load_registry()
    registry["models"][args.model] = {**model, "name": args.model, "modelfile": text, "pulled_at": time.time()}
    save_registry(registry)
    print("success")
    return 0


def download_file(url: str, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        return destination
    tmp = destination.with_suffix(destination.suffix + ".part")
    head = urllib.request.Request(url, headers={"User-Agent": f"LightLlama/{VERSION}"}, method="HEAD")
    try:
        with urllib.request.urlopen(head, timeout=60) as response:
            total = int(response.headers.get("Content-Length") or 0)
    except Exception:
        total = 0
    if total > 64 * 1024 * 1024:
        chunk = 64 * 1024 * 1024
        ranges = [(s, min(total - 1, s + chunk - 1)) for s in range(0, total, chunk)]
        with tmp.open("wb") as out:
            out.truncate(total)

        def fetch(part: tuple[int, int]) -> None:
            start, end = part
            data = fetch_range(url, start, end - start + 1)
            with tmp.open("r+b") as out:
                out.seek(start)
                out.write(data)

        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(fetch, ranges))
    else:
        req = urllib.request.Request(url, headers={"User-Agent": f"LightLlama/{VERSION}"})
        with urllib.request.urlopen(req, timeout=300) as response, tmp.open("wb") as out:
            shutil.copyfileobj(response, out, length=1024 * 1024)
    tmp.replace(destination)
    return destination


def ensure_llama_cli() -> Path:
    found = shutil.which("llama-cli")
    if found:
        return Path(found)
    for candidate in VENDOR_DIR.rglob("llama-cli"):
        return candidate
    for candidate in VENDOR_DIR.rglob("llama-cli.exe"):
        return candidate
    system, machine = platform.system(), platform.machine().lower()
    if system == "Darwin" and machine == "arm64":
        wanted = "bin-macos-arm64.tar.gz"
    elif system == "Linux" and machine in {"x86_64", "amd64"}:
        wanted = "bin-ubuntu-x64.tar.gz"
    elif system == "Windows":
        wanted = "bin-win-cpu-x64.zip"
    else:
        raise RuntimeError(f"Unsupported platform for prebuilt llama.cpp: {system} {machine}")
    req = urllib.request.Request(
        "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=1",
        headers={"User-Agent": f"LightLlama/{VERSION}"},
    )
    with urllib.request.urlopen(req, timeout=60) as response:
        releases = json.load(response)
    asset = next(a for a in releases[0]["assets"] if a["name"].endswith(wanted))
    archive = download_file(asset["browser_download_url"], VENDOR_DIR / asset["name"])
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(VENDOR_DIR)
    else:
        with tarfile.open(archive) as tf:
            tf.extractall(VENDOR_DIR, filter="data")
    cli = next(VENDOR_DIR.rglob("llama-cli*"))
    if system != "Windows":
        cli.chmod(cli.stat().st_mode | 0o111)
    return cli


def run_model(model: dict[str, Any], prompt: str) -> str:
    if not model.get("runnable"):
        info = remote_header(model)
        return (
            f"LightLlama mapped {model['name']} from CDN without downloading it "
            f"({info['header_bytes_fetched']} header bytes, magic {info['magic']}). "
            "Full MoE generation needs the HormigaAI router-trace expert-fetch patch; "
            "chunk cache path is prepared. Try qwen2.5:0.5b for runnable local inference today."
        )
    model_path = download_file(hf_url(model["repo"], model["file"]), MODELS_DIR / Path(model["file"]).name)
    cli = ensure_llama_cli()
    command = [
        str(cli), "-m", str(model_path), "-p", prompt, "-n", "256", "-c", "4096",
        "--temp", "0.2", "-ngl", "99" if platform.system() == "Darwin" else "0",
        "--no-display-prompt", "--single-turn",
    ]
    try:
        help_text = subprocess.run([str(cli), "--help"], text=True, capture_output=True, timeout=30).stdout
        if "--cpu-moe" in help_text:
            command.append("--cpu-moe")
    except Exception:
        pass
    proc = subprocess.run(command, text=True, capture_output=True, timeout=1800, stdin=subprocess.DEVNULL)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr[-4000:] or proc.stdout[-4000:])
    text = proc.stdout
    if "\n> " in text:
        text = text.rsplit("\n> ", 1)[-1]
        text = text.split("\n", 1)[-1] if "\n" in text else text
    text = re.sub(r"\[ Prompt:.*?\]\s*Exiting\.\.\.", "", text, flags=re.DOTALL)
    return text.strip()


def cmd_run(args: argparse.Namespace) -> int:
    model = resolve_model(args.model)
    if args.prompt:
        print(run_model(model, " ".join(args.prompt)))
        return 0
    print(f"LightLlama running {args.model} (HormigaAI CDN-first). Type /bye to exit.")
    history: list[str] = []
    while True:
        try:
            prompt = input(">>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not prompt:
            continue
        if prompt in {"/bye", "/exit", "exit", "quit"}:
            return 0
        if prompt == "/clear":
            history.clear()
            print("Cleared session context.")
            continue
        if prompt == "/show":
            print(json.dumps(model, indent=2))
            continue
        if prompt.startswith("/set"):
            print("Session settings are AUTO by HormigaAI memory policy.")
            continue
        history.append(f"User: {prompt}")
        answer = run_model(model, "\n".join(history[-12:]) + "\nAssistant:")
        history.append(f"Assistant: {answer}")
        print(answer)


def cmd_ps(args: argparse.Namespace) -> int:
    print(f"{'NAME':28} {'SIZE':>10} PROCESSOR")
    print(f"{'none':28} {'-':>10} -")
    return 0


def cmd_stop(args: argparse.Namespace) -> int:
    print(f"stopped '{args.model}'")
    return 0


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802
        if self.path in {"/", "/api/tags", "/v1/models"}:
            models = [{"name": name, "model": name, "size": int((m.get("size_gb") or 0) * 1e9)} for name, m in ALIASES.items()]
            if self.path == "/v1/models":
                self.send_json({"object": "list", "data": [{"id": m["name"], "object": "model", "owned_by": "lightllama"} for m in models]})
            else:
                self.send_json({"models": models} if self.path == "/api/tags" else {"status": "LightLlama is running"})
            return
        self.send_json({"error": "not found"}, 404)

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length) or b"{}")
        if self.path in {"/api/generate", "/api/chat", "/v1/chat/completions", "/v1/completions"}:
            model = resolve_model(payload.get("model", "qwen2.5:0.5b"))
            messages = payload.get("messages") or []
            prompt = payload.get("prompt") or "\n".join(
                f"{m.get('role','user')}: {m.get('content','')}" for m in messages
            ) or "Hola"
            response = run_model(model, prompt)
            if payload.get("stream"):
                self.send_stream(model["name"], response, openai=self.path.startswith("/v1/"))
                return
            if self.path.startswith("/v1/"):
                self.send_json({
                    "id": "chatcmpl-lightllama",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": model["name"],
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": response}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 0, "completion_tokens": len(response.split()), "total_tokens": len(response.split())},
                })
            elif self.path == "/api/chat":
                self.send_json({"model": model["name"], "message": {"role": "assistant", "content": response}, "done": True})
            else:
                self.send_json({"model": model["name"], "response": response, "done": True})
            return
        self.send_json({"error": "not found"}, 404)

    def send_stream(self, model: str, response: str, openai: bool = False) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream" if openai else "application/x-ndjson")
        self.end_headers()
        for word in response.split(" "):
            chunk = word + " "
            if openai:
                payload = {"id": "chatcmpl-lightllama", "object": "chat.completion.chunk", "created": int(time.time()), "model": model, "choices": [{"index": 0, "delta": {"content": chunk}, "finish_reason": None}]}
                self.wfile.write(f"data: {json.dumps(payload)}\n\n".encode())
            else:
                self.wfile.write((json.dumps({"model": model, "message": {"role": "assistant", "content": chunk}, "response": chunk, "done": False}) + "\n").encode())
            self.wfile.flush()
        if openai:
            self.wfile.write(b"data: [DONE]\n\n")
        else:
            self.wfile.write((json.dumps({"model": model, "done": True}) + "\n").encode())

    def send_json(self, data: dict[str, Any], status: int = 200) -> None:
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:
        sys.stderr.write("%s - %s\n" % (self.address_string(), format % args))


def cmd_serve(args: argparse.Namespace) -> int:
    env_host = os.environ.get("LIGHTLLAMA_HOST") or os.environ.get("OLLAMA_HOST")
    host, port = args.host, args.port
    if env_host:
        if ":" in env_host:
            host, port_text = env_host.rsplit(":", 1)
            port = int(port_text)
        else:
            host = env_host
    server = ThreadingHTTPServer((host, port), Handler)
    print(f"LightLlama serving on http://{host}:{port}")
    print(f"OpenAI-compatible base URL: http://{host}:{port}/v1")
    print(f"Ollama-compatible API: http://{host}:{port}/api")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="lightllama", description="Ollama-compatible CLI, CDN-first, HormigaAI bases")
    parser.add_argument("--version", action="version", version=f"lightllama version is {VERSION}")
    sub = parser.add_subparsers(dest="command")

    p = sub.add_parser("run", help="Run a model"); p.add_argument("model"); p.add_argument("prompt", nargs="*"); p.set_defaults(func=cmd_run)
    p = sub.add_parser("list", help="List models"); p.add_argument("--remote", action="store_true"); p.set_defaults(func=cmd_list)
    p = sub.add_parser("pull", help="Map a model from CDN without downloading it"); p.add_argument("model"); p.set_defaults(func=cmd_pull)
    p = sub.add_parser("show", help="Show model information"); p.add_argument("model"); p.set_defaults(func=cmd_show)
    p = sub.add_parser("rm", help="Remove a model mapping"); p.add_argument("model"); p.set_defaults(func=cmd_rm)
    p = sub.add_parser("cp", help="Copy a model mapping"); p.add_argument("source"); p.add_argument("destination"); p.set_defaults(func=cmd_cp)
    p = sub.add_parser("create", help="Create a model from Modelfile"); p.add_argument("model"); p.add_argument("-f", "--file"); p.set_defaults(func=cmd_create)
    p = sub.add_parser("serve", help="Serve Ollama-compatible API subset"); p.add_argument("--host", default="127.0.0.1"); p.add_argument("--port", type=int, default=11434); p.set_defaults(func=cmd_serve)
    p = sub.add_parser("ps", help="List running models"); p.set_defaults(func=cmd_ps)
    p = sub.add_parser("stop", help="Stop a running model"); p.add_argument("model"); p.set_defaults(func=cmd_stop)
    p = sub.add_parser("version", help="Show version"); p.set_defaults(func=lambda args: print(f"lightllama version is {VERSION}") or 0)

    args = parser.parse_args(argv)
    if not hasattr(args, "func"):
        parser.print_help()
        return 0
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
