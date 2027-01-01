"""Command line of the benchmark engine: ``python -m benchmarks.engine``.

    python -m benchmarks.engine plan DESIGN.toml
    python -m benchmarks.engine plan DESIGN.toml --n 1000 --set replications=5
    python -m benchmarks.engine run DESIGN.toml
    python -m benchmarks.engine status DESIGN.toml
    python -m benchmarks.engine summary DIRECTORY [DIRECTORY ...]

``plan`` checks a design and lists its points and fits; it simulates and fits
nothing. ``run`` runs a design, or what is left of it. ``status`` counts what is
recorded of a design. ``summary`` prints the results in one or more directories.
"""

from __future__ import annotations

import argparse
import signal
import sys
import tomllib

from .design import DesignError, format_plan, load_design
from .report import status, summary
from .run import CheckFailed, run
from .store import StoreError
from .worker import StartError


def _override(text: str) -> tuple[str, object]:
    name, equals, value = text.partition("=")
    if not equals:
        raise argparse.ArgumentTypeError(f"{text!r} is not NAME=VALUE")
    try:
        return name.strip(), tomllib.loads(f"v = {value}")["v"]
    except tomllib.TOMLDecodeError:
        return name.strip(), value.strip()  # a bare word


def _stop_as_ctrl_c_does() -> None:
    """Let ``kill`` and a closed terminal end a run as Ctrl-C does.

    So the fit is stopped and its data are removed. A signal that is ignored
    stays ignored (``nohup``).
    """
    for name in ("SIGTERM", "SIGHUP"):
        number = getattr(signal, name, None)  # Windows has no SIGHUP
        if number is not None and signal.getsignal(number) == signal.SIG_DFL:
            signal.signal(number, signal.default_int_handler)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m benchmarks.engine")
    commands = ap.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan", help="list a design's points; runs nothing")
    plan.add_argument("--points", action="store_true", help="also list every point")
    go = commands.add_parser("run", help="run a design, or resume it")
    go.add_argument("--out", help="directory of the records")
    go.add_argument(
        "--retry-failed", action="store_true", help="repeat recorded failures"
    )
    go.add_argument(
        "--allow-mixed",
        action="store_true",
        help="add to records from another machine, code or package version",
    )
    go.add_argument(
        "--auto",
        action="store_true",
        help="measure memory at small n first; leave out what cannot fit here",
    )
    state = commands.add_parser("status", help="count what is recorded of a design")
    state.add_argument("--out", help="directory of the records")
    results = commands.add_parser("summary", help="print the recorded results")
    results.add_argument("records", nargs="+", help="directories written by run")
    for command in (plan, go, state):
        command.add_argument("design", help="design file (TOML)")
        command.add_argument("--n", type=int, nargs="+", help="keep only these sizes")
        command.add_argument(
            "--set",
            type=_override,
            action="append",
            default=[],
            metavar="NAME=VALUE",
            help="override a setting, for every n: replications=5, lu=1000000",
        )
    args = ap.parse_args(argv)
    if args.command == "summary":
        try:
            print(summary(*args.records))
        except (OSError, StoreError) as e:
            sys.exit(f"error: {e}")
        return
    overrides = dict(args.set)
    if args.n:
        overrides["n"] = args.n
    try:
        # read once, as it can come from a pipe; and for run too, whose own
        # arguments must not pass for settings of the design
        design = load_design(args.design, **overrides)
        if args.command == "plan":
            print(format_plan(design, args.points))
            return
        if args.command == "status":
            print(status(design, args.out))
            return
        run(
            design,
            args.out,
            retry_failed=args.retry_failed,
            allow_mixed=args.allow_mixed,
            auto=args.auto,
        )
    except (CheckFailed, DesignError, StartError, StoreError) as e:
        sys.exit(f"error: {e}")
    except (OSError, ValueError) as e:
        sys.exit(f"error: {e}")
    except KeyboardInterrupt:
        sys.exit("interrupted; the same command resumes the run")


if __name__ == "__main__":
    _stop_as_ctrl_c_does()
    main()
