"""Build the deterministic 150-question Spider validation subset.

Usage (from the workspace root):
    .\\.venv\\Scripts\\python.exe data-analyst\\scripts\\build_eval_subset.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from analyst.config import AnalystConfig  # noqa: E402
from analyst.spider import build_eval_subset  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--n", type=int, default=None, help="override data.sample_size")
    parser.add_argument("--seed", type=int, default=None, help="override data.sample_seed")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    cfg = AnalystConfig.from_yaml(args.config)
    n = args.n or cfg.data.sample_size
    seed = cfg.data.sample_seed if args.seed is None else args.seed
    out_path = Path(args.out) if args.out else cfg.eval_subset_path
    spider_dir = cfg.spider_path
    if not (spider_dir / "validation.parquet").exists():
        sys.exit(f"Spider data not found at {spider_dir}; set SPIDER_DIR or run scripts/bootstrap.py")
    items, stats = build_eval_subset(spider_dir, out_path, n=n, seed=seed)
    stats_path = out_path.with_name(out_path.stem + "_stats.json")
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {len(items)} questions to {out_path}")
    print(f"stats: {json.dumps(stats, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
