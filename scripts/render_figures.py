"""Re-render all figures deterministically from a published results.json.

Usage:
    uv run python scripts/render_figures.py [results_json] [--out DIR]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lpbench.report import write_figures


def main() -> int:
    ap = argparse.ArgumentParser(description="Render lpbench figures from results.json.")
    ap.add_argument(
        "results_json",
        nargs="?",
        default="docs/results/quick/results.json",
        help="Path to results.json (default: docs/results/quick/results.json)",
    )
    ap.add_argument(
        "--out",
        help="Output directory (default: same directory as results_json)",
    )
    args = ap.parse_args()
    src = Path(args.results_json)
    out = Path(args.out) if args.out else src.parent
    res = json.loads(src.read_text(encoding="utf-8"))
    files = write_figures(res, out)
    for name in files:
        print(out / name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
