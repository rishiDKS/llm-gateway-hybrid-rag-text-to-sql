"""Small operator CLI: serve, status, logs."""

from __future__ import annotations

import argparse
import json
import os
import sys

import httpx


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    if args.config:
        os.environ["GATEWAY_CONFIG"] = args.config
    from .app import create_app

    uvicorn.run(create_app(), host=args.host, port=args.port, log_level=args.log_level)
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    base = args.url.rstrip("/")
    with httpx.Client(timeout=10.0) as client:
        for path in ("/health", "/admin/circuits", "/admin/cache"):
            r = client.get(base + path)
            print(f"== {path} ({r.status_code}) ==")
            try:
                print(json.dumps(r.json(), indent=2))
            except Exception:
                print(r.text[:1000])
    return 0


def _cmd_logs(args: argparse.Namespace) -> int:
    base = args.url.rstrip("/")
    with httpx.Client(timeout=10.0) as client:
        r = client.get(base + "/admin/logs", params={"limit": args.limit})
        r.raise_for_status()
        data = r.json()
    print(json.dumps(data["summary"], indent=2))
    for row in data["logs"]:
        print(
            f"{row['created_at']} {row['requested_model']:>7s} -> {str(row['resolved_provider']):>10s} "
            f"{row['status']:>6s} {row['latency_ms']:8.1f}ms cost=${row['cost_usd']:.6f} "
            f"tokens={row['prompt_tokens']}/{row['completion_tokens']} cache={row['cache_hit']}"
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="gateway", description="LLM Gateway operator CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", help="Run the gateway API server")
    serve.add_argument("--host", default=os.environ.get("GATEWAY_HOST", "127.0.0.1"))
    serve.add_argument("--port", type=int, default=int(os.environ.get("GATEWAY_PORT", "8001")))
    serve.add_argument("--config", default=None)
    serve.add_argument("--log-level", default="info")
    serve.set_defaults(func=_cmd_serve)

    status = sub.add_parser("status", help="Print health, circuit breakers and cache stats")
    status.add_argument("--url", default=os.environ.get("GATEWAY_URL", "http://127.0.0.1:8001"))
    status.set_defaults(func=_cmd_status)

    logs = sub.add_parser("logs", help="Print recent request logs")
    logs.add_argument("--url", default=os.environ.get("GATEWAY_URL", "http://127.0.0.1:8001"))
    logs.add_argument("--limit", type=int, default=20)
    logs.set_defaults(func=_cmd_logs)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
