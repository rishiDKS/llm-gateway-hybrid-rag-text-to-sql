"""Start the four gateway instances used by the routing evaluation.

Ports and settings:
  8011 always_strong  cache off   sqlite artifacts/gateway/evals/always_strong.db
  8012 always_cheap   cache off   sqlite artifacts/gateway/evals/always_cheap.db
  8013 routed         cache off   sqlite artifacts/gateway/evals/routed.db
  8014 routed_cache   cache on    sqlite artifacts/gateway/evals/routed_cache.db

Usage:
  python llm-gateway/scripts/start_gateways.py          # start (detached) + wait for health
  python llm-gateway/scripts/start_gateways.py --stop   # stop
  python llm-gateway/scripts/start_gateways.py --status

Environment overrides from the shell (e.g. GATEWAY_CONFIG) are intentionally
cleared for these processes so the eval configuration is reproducible.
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

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts" / "gateway" / "evals"
PID_FILE = ART / "gateways.json"

INSTANCES = [
    {"name": "always_strong", "port": 8011, "policy": "always_strong", "cache": "false"},
    {"name": "always_cheap", "port": 8012, "policy": "always_cheap", "cache": "false"},
    {"name": "routed", "port": 8013, "policy": "routed", "cache": "false"},
    {"name": "routed_cache", "port": 8014, "policy": "routed", "cache": "true"},
]


def healthy(port: int) -> dict | None:
    try:
        r = httpx.get(f"http://127.0.0.1:{port}/health", timeout=2.0)
        if r.status_code == 200:
            return r.json()
    except Exception:
        pass
    return None


def stop() -> None:
    if not PID_FILE.exists():
        print("no gateway pid file")
        return
    for item in json.loads(PID_FILE.read_text()):
        subprocess.run(["taskkill", "/PID", str(item["pid"]), "/T", "/F"], capture_output=True)
        print(f"stopped {item['name']} (pid {item['pid']})")
    PID_FILE.unlink(missing_ok=True)


def start() -> None:
    ART.mkdir(parents=True, exist_ok=True)
    pids = []
    for inst in INSTANCES:
        if healthy(inst["port"]):
            print(f"{inst['name']}: already running on {inst['port']} (leaving as-is)")
            continue
        env = {k: v for k, v in os.environ.items() if not k.startswith("GATEWAY_")}
        env.update(
            {
                "GATEWAY_POLICY": inst["policy"],
                "GATEWAY_CACHE_ENABLED": inst["cache"],
                "GATEWAY_STORAGE_BACKEND": "sqlite",
                "GATEWAY_SQLITE_PATH": str(ART / f"{inst['name']}.db"),
                "PYTHONPATH": str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", ""),
            }
        )
        log = (ART / f"{inst['name']}.log").open("ab")
        cmd = [sys.executable, "-m", "gateway.cli", "serve", "--host", "127.0.0.1", "--port", str(inst["port"])]
        flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, creationflags=flags)
        pids.append({"name": inst["name"], "port": inst["port"], "pid": proc.pid})
        print(f"{inst['name']}: starting pid {proc.pid} on port {inst['port']}", flush=True)
    if pids:
        PID_FILE.write_text(json.dumps(pids, indent=2))
    for inst in INSTANCES:
        deadline = time.time() + 30
        while time.time() < deadline:
            h = healthy(inst["port"])
            if h:
                print(f"{inst['name']}: healthy policy={h['policy']} cache={h['cache']['enabled']}")
                break
            time.sleep(0.5)
        else:
            sys.exit(f"{inst['name']}: failed to become healthy; see {ART / (inst['name'] + '.log')}")


def status() -> None:
    for inst in INSTANCES:
        h = healthy(inst["port"])
        print(f"{inst['name']:14s} :{inst['port']} {'healthy ' + str(h.get('policy')) if h else 'DOWN'}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stop", action="store_true")
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    if args.stop:
        stop()
    elif args.status:
        status()
    else:
        start()


if __name__ == "__main__":
    main()
