"""Command line of the benchmark engine: ``python -m benchmarks.engine``.

    python -m benchmarks.engine plan DESIGN.toml
    python -m benchmarks.engine plan DESIGN.toml --n 1000 --set replications=5

``plan`` checks a design and lists its points and fits. It simulates and fits
nothing.
"""

from __future__ import annotations

import argparse
import sys
import tomllib

from .design import DesignError, format_plan, load_design


def _override(text: str) -> tuple[str, object]:
    name, equals, value = text.partition("=")
    if not equals:
        raise argparse.ArgumentTypeError(f"{text!r} is not NAME=VALUE")
    try:
        return name.strip(), tomllib.loads(f"v = {value}")["v"]
    except tomllib.TOMLDecodeError:
        return name.strip(), value.strip()  # a bare word


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m benchmarks.engine")
    commands = ap.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan", help="list a design's points; runs nothing")
    plan.add_argument("design", help="design file (TOML)")
    plan.add_argument("--n", type=int, nargs="+", help="keep only these sizes")
    plan.add_argument(
        "--set",
        type=_override,
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="override a setting, as in the file: replications=5, lu=1000000",
    )
    plan.add_argument("--points", action="store_true", help="also list every point")
    args = ap.parse_args(argv)
    overrides = dict(args.set)
    if args.n:
        overrides["n"] = args.n
    try:
        design = load_design(args.design, **overrides)
    except (DesignError, OSError) as e:
        sys.exit(f"error: {e}")
    print(format_plan(design, points=args.points))


if __name__ == "__main__":
    main()
