"""CLI for hybrid-rag: build indexes or serve the API."""

from __future__ import annotations

import argparse
import json
import sys

from .config import RagConfig


def cmd_build_index(args: argparse.Namespace) -> None:
    from .embedder import Embedder
    from .index import build_k8s_collection

    cfg = RagConfig.from_yaml(args.config)
    embedder = Embedder(cfg.embedding_model)
    strategies = args.strategies or ["structure", "fixed"]
    results = []
    for strategy in strategies:
        meta = build_k8s_collection(cfg, embedder, strategy=strategy)
        results.append(meta)
        print(json.dumps(meta, indent=2), flush=True)
    print(f"built {len(results)} collection(s) in {cfg.index_path}")


def cmd_serve(args: argparse.Namespace) -> None:
    import uvicorn

    from .app import create_app

    cfg = RagConfig.from_yaml(args.config)
    if args.host:
        cfg.host = args.host
    if args.port:
        cfg.port = args.port
    print(
        f"starting hybrid-rag on http://{cfg.host}:{cfg.port} "
        f"(index_dir={cfg.index_path}, default_collection={cfg.default_collection})",
        flush=True,
    )
    uvicorn.run(create_app(cfg), host=cfg.host, port=cfg.port, log_level=args.log_level)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="rag")
    parser.add_argument("--config", default=None)
    sub = parser.add_subparsers(dest="command", required=True)

    b = sub.add_parser("build-index", help="clean corpus, chunk and embed K8s docs")
    b.add_argument("--strategies", nargs="*", choices=["structure", "fixed"], default=None)
    b.set_defaults(func=cmd_build_index)

    s = sub.add_parser("serve", help="run the FastAPI service")
    s.add_argument("--host", default=None)
    s.add_argument("--port", type=int, default=None)
    s.add_argument("--log-level", default="info")
    s.set_defaults(func=cmd_serve)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
