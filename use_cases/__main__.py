"""CLI runner for ``python -m use_cases``."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from . import USE_CASE_REGISTRY, run_all_use_cases


def _parse_int_arg(raw: str) -> int:
    try:
        return int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected integer, got {raw!r}") from exc


def _print_human_summary(payload: dict[str, Any]) -> None:
    print("=== Practical Use Cases: lazy-cow-workspace ===")
    for idx, entry in enumerate(payload["use_cases"], start=1):
        print(f"\n[{idx}] {entry['title']} ({entry['slug']})")
        print(f"    {entry['summary']}")
        metrics = entry["metrics"]
        for key in sorted(metrics):
            print(f"    - {key}: {metrics[key]}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="use_cases",
        description="Execute practical offline use cases for lazy-cow-workspace.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output.",
    )
    parser.add_argument(
        "--seed",
        type=_parse_int_arg,
        default=42,
        help="Deterministic RNG seed (default: 42).",
    )
    parser.add_argument(
        "--only",
        choices=sorted(USE_CASE_REGISTRY),
        default=None,
        help="Optional single use-case slug to run.",
    )
    args = parser.parse_args(argv)
    payload = run_all_use_cases(seed=args.seed, only=args.only)

    if args.json:
        json.dump(payload, sys.stdout, indent=2, sort_keys=True)
        sys.stdout.write("\n")
    else:
        _print_human_summary(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
