"""Spatial panel models on NCOVR county homicide, torchspreg vs spreg.

The data and specification are those of the panel tutorial
(docs/source/user-guide/tutorial-panels.md): the 3,085 counties of NAT.shp,
T = 4 decades (1960, 1970, 1980, 1990), HR ~ RD + PS + UE + DV + MA with
period effects (time_effects=True), row-standardized queen contiguity.

Every model is fitted by torchspreg (libpysal Graph) and by spreg (the
Graph's W with transform "r"), with each package's defaults. Each fit is
timed with ``time_fit``: one cold fit, no warm-up, ``--repeat`` timed fits;
BSK_tests (all five tests, refits included) starts from a fitted PooledOLS.
spreg's stdout (class names, spreg 1.9.2) is discarded.

The JSON records the times, spreg's estimates (betas, standard errors, log
likelihood), its BSK statistics and Hausman tests, and the largest relative
difference from torchspreg for each (ML_LagRE's standard errors: torchspreg
with spreg_compat=True, spreg PR 215). The tutorial reads spreg's values for
the fits it does not rerun. The script exits non-zero if a difference
exceeds its tolerance.

Usage
-----
python benchmarks/panel_ncovr.py --repeat 2
"""

from __future__ import annotations

import argparse
import contextlib
import io
import warnings

import numpy as np
from _common import (
    command_line,
    environment,
    machine_slug,
    time_fit,
    timing_record,
    write_json,
)

MODELS = (
    "PooledOLS",
    "ML_LagFE",
    "ML_ErrorFE",
    "ML_ErrorPooled",
    "ML_LagRE",
    "ML_ErrorRE",
    "GM_ErrorPooled",
    "GM_ErrorRE",
)
#: (rtol, atol) of the parity issues, as in the tutorial: #33 FE and pooled ML
#: (s.e. at vm's rtol), #41 RE ML, #42 GM (s.e. as test_panel_gm); PooledOLS
#: is closed form
_OLS = {"betas": (1e-8, 0), "std_err": (1e-8, 0), "logll": (1e-8, 0)}
_FE = {"betas": (1e-6, 0), "std_err": (2e-6, 0), "logll": (1e-9, 0)}
_RE = {"betas": (1e-6, 1e-8), "std_err": (1e-5, 1e-10), "logll": (1e-8, 0)}
_GM = {"betas": (1e-6, 0), "std_err": (1e-5, 1e-10)}
TOL = {
    "PooledOLS": _OLS,
    "ML_LagFE": _FE,
    "ML_ErrorFE": _FE,
    "ML_ErrorPooled": _FE,
    "ML_LagRE": _RE,
    "ML_ErrorRE": _RE,
    "GM_ErrorPooled": _GM,
    "GM_ErrorRE": _GM,
}
#: BSK (#34): closed-form statistics 1e-8, LMC_RE after two ML fits 1e-5
#: (test_bsk); panel_Hausman (#41) 1e-6
BSK_RTOL = np.array([1e-8, 1e-8, 1e-8, 1e-8, 1e-5])
HAUSMAN_RTOL = 1e-6
#: ML_LagRE: spreg's asymmetric phi information (spreg PR 215) moves the s.e.
#: of phi and rho; its standard errors are compared with spreg_compat=True
SE_COMPAT = {"ML_LagRE"}


def _data():
    import geopandas as gpd
    import libpysal
    from libpysal.graph import Graph

    nat = gpd.read_file(libpysal.examples.get_path("NAT.shp"))
    decades = ["60", "70", "80", "90"]
    y = nat[[f"HR{d}" for d in decades]]
    x = nat[[f"{v}{d}" for v in ("RD", "PS", "UE", "DV", "MA") for d in decades]]
    g = Graph.build_contiguity(nat, rook=False).transform("r")
    w = g.to_W()
    w.transform = "r"
    return y, x, g, w


def _rel(a, b) -> float:
    a = np.ravel(np.asarray(a, dtype=float))
    b = np.ravel(np.asarray(b, dtype=float))
    return float(np.max(np.abs(a - b) / np.abs(b)))


def _close(a, b, rtol, atol=0.0) -> bool:
    """``numpy.testing.assert_allclose``'s test, element by element."""
    a = np.ravel(np.asarray(a, dtype=float))
    b = np.ravel(np.asarray(b, dtype=float))
    return bool(np.all(np.abs(a - b) <= atol + rtol * np.abs(b)))


def _quiet(fn):
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn()


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        allow_abbrev=False,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--repeat", type=int, default=2, help="timed fits (default 2)")
    ap.add_argument("--output", default=None)
    args = ap.parse_args()

    import spreg
    from spreg.diagnostics_panel import BSK_tests as spreg_bsk

    import torchspreg

    y, x, g, w = _data()
    kw = {"time_effects": True}

    def timed(fn):
        return time_fit(
            None, lambda _: _quiet(fn), "cpu", warmup=0, repeats=args.repeat
        )

    results, fits, failures = [], {}, []
    for name in MODELS:
        ours = timed(lambda name=name: getattr(torchspreg, name)(y, x, g, **kw))
        ref = timed(lambda name=name: getattr(spreg, name)(y, x, w, **kw))
        a, b = ours["result"], ref["result"]
        fits[name] = (a, b)
        se = a.std_err
        if name in SE_COMPAT:
            cls = getattr(torchspreg, name)
            se = _quiet(lambda cls=cls: cls(y, x, g, spreg_compat=True, **kw)).std_err
        diff = {"betas": _rel(a.betas, b.betas), "std_err": _rel(se, b.std_err)}
        logll = float(np.ravel(b.logll)[0]) if hasattr(b, "logll") else None
        pairs = {"betas": (a.betas, b.betas), "std_err": (se, b.std_err)}
        if logll is not None:
            diff["logll"] = _rel(a.logll, logll)
            pairs["logll"] = (a.logll, logll)
        tol = TOL[name]
        if not all(_close(*pairs[k], *tol[k]) for k in pairs):
            failures.append(name)
        results.append(
            {
                "model": name,
                "torchspreg": timing_record(ours),
                "spreg": timing_record(ref),
                "spreg_estimates": {
                    "name_x": list(b.name_x),
                    "betas": np.ravel(b.betas),
                    "std_err": np.ravel(b.std_err),
                    "logll": logll,
                },
                "max_rel_diff": diff,
                "tol": tol,
            }
        )
        print(
            f"{name:15s} torchspreg {ours['stats']['median']:7.2f} s, "
            f"spreg {ref['stats']['median']:7.2f} s, "
            + ", ".join(f"{k} {v:.1e}" for k, v in diff.items())
        )

    # BSK_tests from the pooled OLS fit: spreg refits RE and the pooled SEM
    pooled, ref_pooled = fits["PooledOLS"]
    ours = timed(lambda: torchspreg.BSK_tests(pooled, g))
    ref = timed(lambda: spreg_bsk(ref_pooled, w))
    diff = _rel(ours["result"]["Statistic"], ref["result"]["Statistic"])
    if not _close(ours["result"]["Statistic"], ref["result"]["Statistic"], BSK_RTOL):
        failures.append("BSK_tests")
    results.append(
        {
            "model": "BSK_tests",
            "torchspreg": timing_record(ours),
            "spreg": timing_record(ref),
            "spreg_estimates": {
                "tests": list(ref["result"]["Test"]),
                "statistic": ref["result"]["Statistic"].to_numpy(),
            },
            "max_rel_diff": {"statistic": diff},
            "rtol": BSK_RTOL,
        }
    )
    print(
        f"{'BSK_tests':15s} torchspreg {ours['stats']['median']:7.2f} s, "
        f"spreg {ref['stats']['median']:7.2f} s, statistic {diff:.1e}"
    )

    hausman = {}
    for kind in ("Lag", "Error"):
        fe, re = fits[f"ML_{kind}FE"], fits[f"ML_{kind}RE"]
        a = torchspreg.panel_Hausman(fe[0], re[0])
        b = _quiet(lambda fe=fe, re=re: spreg.panel_Hausman(fe[1], re[1]))
        d = _rel(a[0], b[0])
        if not _close(a[0], b[0], HAUSMAN_RTOL):
            failures.append(f"panel_Hausman {kind}")
        hausman[kind.lower()] = {
            "spreg": [float(b[0]), float(b[1])],
            "max_rel_diff": d,
            "rtol": HAUSMAN_RTOL,
        }
        print(f"panel_Hausman {kind.lower():5s} statistic {d:.1e}")

    path = write_json(
        f"panel-ncovr-{machine_slug(['cpu'])}",
        {
            "benchmark": "panel_ncovr",
            "command": command_line(),
            "environment": environment(["cpu"]),
            "design": {
                "data": "NCOVR NAT.shp, 3,085 counties, T = 4 (1960-1990)",
                "model": "HR ~ RD + PS + UE + DV + MA, time_effects=True",
                "weights": "queen contiguity, row-standardized",
                "timing": f"cold fit + {args.repeat} timed fits, no warm-up",
            },
            "results": results,
            "hausman": hausman,
            "failures": failures,
        },
        args.output,
    )
    print(f"wrote {path}")
    if failures:
        raise SystemExit(f"parity failures: {failures}")


if __name__ == "__main__":
    main()
