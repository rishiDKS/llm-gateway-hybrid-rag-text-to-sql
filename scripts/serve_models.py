"""Start/stop the local llama.cpp OpenAI-compatible model servers.

Usage:
  python scripts/serve_models.py --only strong cheap
  python scripts/serve_models.py --only coder
  python scripts/serve_models.py --stop
  python scripts/serve_models.py --status

Models are expected under vendor/models (downloaded by scripts/bootstrap.py).
Servers are detached background processes; logs go to vendor/llama/server-<name>.log
and PIDs to artifacts/pids/<name>.pid.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
LLAMA_DIR = ROOT / "vendor" / "llama"
LLAMA_EXE = LLAMA_DIR / "llama-server.exe"
MODELS_DIR = ROOT / "vendor" / "models"
PID_DIR = ROOT / "artifacts" / "pids"

MODELS = {
    "strong": {
        "file": "qwen2.5-3b-instruct-q4_k_m.gguf",
        "port": 11435,
        "threads": 8,
        "ctx": 8192,
    },
    "cheap": {
        "file": "qwen2.5-1.5b-instruct-q4_k_m.gguf",
        "port": 11436,
        "threads": 8,
        "ctx": 4096,
    },
    "coder": {
        "file": "qwen2.5-coder-3b-instruct-q4_k_m.gguf",
        "port": 11438,
        "threads": 8,
        "ctx": 8192,
    },
}


def health(port: int, timeout: float = 2.0) -> bool:
    try:
        r = httpx.get(f"http://127.0.0.1:{port}/health", timeout=timeout)
        return r.status_code == 200
    except Exception:
        return False


def pid_path(name: str) -> Path:
    return PID_DIR / f"llama-{name}.pid"


def stop_all() -> None:
    if not PID_DIR.exists():
        return
    for p in PID_DIR.glob("llama-*.pid"):
        try:
            pid = int(p.read_text().strip())
            subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)
            print(f"stopped {p.stem} (pid {pid})")
        except Exception as exc:  # noqa: BLE001
            print(f"could not stop {p.stem}: {exc}")
        p.unlink(missing_ok=True)


def start(names: list[str], *, timeout_s: float = 120.0, extra_args: list[str] | None = None) -> None:
    if not LLAMA_EXE.exists():
        sys.exit(f"llama-server.exe not found at {LLAMA_EXE}; run scripts/bootstrap.py")
    PID_DIR.mkdir(parents=True, exist_ok=True)
    for name in names:
        spec = MODELS[name]
        model_path = MODELS_DIR / spec["file"]
        if not model_path.exists():
            sys.exit(f"model file missing for {name}: {model_path}")
        if health(spec["port"]):
            print(f"{name}: already healthy on port {spec['port']}")
            continue
        log_path = LLAMA_DIR / f"server-{name}.log"
        log = log_path.open("ab")
        cmd = [
            str(LLAMA_EXE),
            "--model",
            str(model_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(spec["port"]),
            "--ctx-size",
            str(spec["ctx"]),
            "--threads",
            str(spec["threads"]),
            "--parallel",
            "1",
            "--no-webui",
            *(extra_args or []),
        ]
        creationflags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        proc = subprocess.Popen(cmd, cwd=str(LLAMA_DIR), stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, creationflags=creationflags)
        pid_path(name).write_text(str(proc.pid))
        print(f"{name}: starting pid {proc.pid} on port {spec['port']} ({spec['file']}) ...", flush=True)
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            if health(spec["port"]):
                # Warm up the model so the first evaluated request is not penalized.
                try:
                    httpx.post(
                        f"http://127.0.0.1:{spec['port']}/v1/chat/completions",
                        json={"model": "warmup", "messages": [{"role": "user", "content": "Say ok."}], "max_tokens": 4, "temperature": 0},
                        timeout=120,
                    )
                except Exception:
                    pass
                print(f"{name}: healthy on port {spec['port']}")
                break
            if proc.poll() is not None:
                sys.exit(f"{name}: llama-server exited early (code {proc.returncode}); see {log_path}")
            time.sleep(1.0)
        else:
            sys.exit(f"{name}: timed out waiting for health on port {spec['port']}; see {log_path}")


def status() -> None:
    out = {}
    for name, spec in MODELS.items():
        ok = health(spec["port"])
        pid = None
        if pid_path(name).exists():
            try:
                pid = int(pid_path(name).read_text().strip())
            except ValueError:
                pid = None
        out[name] = {"port": spec["port"], "healthy": ok, "pid": pid, "model": spec["file"]}
    print(json.dumps(out, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*", choices=list(MODELS), default=list(MODELS))
    parser.add_argument("--stop", action="store_true")
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    if args.stop:
        stop_all()
        return
    if args.status:
        status()
        return
    start(args.only)


if __name__ == "__main__":
    main()
