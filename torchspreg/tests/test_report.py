"""torchspreg's own report and input helpers equal spreg's (#82).

The facades' summaries are compared with spreg's text in every test (the
``_spreg_exact_report`` fixture in ``conftest.py``); these tests cover the
branches the facades do not reach, on small synthetic inputs.
"""

import contextlib
import copy
import importlib
import io
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from torchspreg import _output as O  # noqa: N812
from torchspreg import _spreg_compat as C  # noqa: N812
from torchspreg import _user as U  # noqa: N812

S_OUT = importlib.import_module("spreg.output")
S_USER = importlib.import_module("spreg.user_output")
S_DIAG = importlib.import_module("spreg.diagnostics")
S_SPU = importlib.import_module("spreg.sputils")
S_UT = importlib.import_module("spreg.utils")


def _same(a, b):
    if isinstance(a, tuple | list):
        assert type(a) is type(b) and len(a) == len(b)
        for u, v in zip(a, b, strict=True):
            _same(u, v)
    elif isinstance(a, np.ndarray) or sp.issparse(a):
        a = a.toarray() if sp.issparse(a) else a
        b = b.toarray() if sp.issparse(b) else b
        np.testing.assert_array_equal(a, b)
    else:
        assert a == b


def _both(name, *args, module=S_USER):
    """Call ``name`` in spreg and torchspreg on copies; return both results."""
    with contextlib.redirect_stdout(io.StringIO()):
        ref = getattr(module, name)(*copy.deepcopy(args))
    return ref, getattr(U, name)(*copy.deepcopy(args))


RNG = np.random.default_rng(0)
X = RNG.normal(size=(20, 3))
X_CONST = np.column_stack([X, np.full(20, 2.0)])


@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("set_name_ds", (None,)),
        ("set_name_ds", ("data",)),
        ("set_name_y", ("",)),
        ("set_name_x", (None, X)),
        ("set_name_x", (None, X, True)),
        ("set_name_x", (["a", "b", "c"], X)),
        ("set_name_yend", (None, X)),
        ("set_name_yend", (None, None)),
        ("set_name_yend", (["e"], X[:, :1])),
        ("set_name_q", (None, X)),
        ("set_name_q", (None, None, 2)),
        ("set_name_q", (["q"], None, 1)),
        ("set_name_q", (None, None)),
        ("set_name_yend_sp", ("y",)),
        ("set_name_spatial_lags", (["a", "b"], 3)),
        ("set_name_spatial_lags", (["a", "b"], 2, [True, False])),
        ("set_name_spatial_lags", (["a", "b"], 2, "all", 2)),
        ("set_name_q_sp", (["CONSTANT", "a", "W_b", "b"], 2, ["q"], True)),
        ("set_name_q_sp", (["CONSTANT", "a"], 1, ["q"], False, True)),
        ("set_name_h", (["a"], ["q"])),
        ("set_robust", (None,)),
        ("set_robust", ("white",)),
        ("set_name_w", (None, None)),
        ("set_name_w", (None, 1)),
        ("set_name_w", ("w", 1)),
        ("check_arrays", (X, None, X[:, :1])),
        ("check_arrays", (pd.DataFrame(X), sp.csr_matrix(X))),
        ("check_y", (X[:, 0], 20)),
        ("check_y", (pd.Series(X[:, 0], name="yy"), 20)),
        ("check_y", (pd.DataFrame({"yy": X[:, 0]}), 20)),
        (
            "check_endog",
            ([X[:, 0], pd.DataFrame(X[:, :2], columns=["p", "q"])], [None, None]),
        ),
        ("check_endog", ([None, pd.Series(X[:, 0], name="s")], [None, None])),
        ("check_spat_diag", (True, None, "hac")),
        ("check_spat_diag", (True, None, None, 1)),
        ("check_constant", (X,)),
        ("check_constant", (X_CONST, ["a", "b", "c", "d"])),
        ("check_constant", (np.column_stack([X_CONST, np.ones(20)]),)),
        ("check_constant", (X_CONST[:, 2:],)),
        ("check_constant", (X_CONST, None, True)),
        ("check_constant", (pd.DataFrame(X_CONST, columns=list("abcd")),)),
        ("check_constant", (sp.csr_matrix(X_CONST),)),
        ("check_constant", (X[:, 0],)),
        ("check_numeric_bool", (X,)),
        ("check_numeric_bool", (None,)),
        ("check_numeric_bool", (sp.csr_matrix(X),)),
    ],
)
def test_user_helpers_match_spreg(name, args):
    ref, ours = _both(name, *args)
    _same(ours, ref)


@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("check_arrays", (X, X[:5])),
        ("check_arrays", (X.T,)),
        ("check_arrays", (X[None],)),
        ("check_arrays", ([1, 2],)),
        ("check_arrays", (np.full((3, 1), np.nan),)),
        ("check_y", (X, 20)),
        ("check_y", (X[:, 0], 19)),
        ("check_y", ([1.0], 1)),
        ("check_y", (X[None], 20)),
        ("check_numeric_bool", (np.ones(3, dtype=bool),)),
        ("check_numeric_bool", (np.array(["a"]),)),
        ("check_numeric_bool", (np.array([np.inf]),)),
    ],
)
def test_user_helpers_raise_as_spreg(name, args):
    with pytest.raises(Exception) as ref, contextlib.redirect_stdout(io.StringIO()):
        getattr(S_USER, name)(*args)
    with pytest.raises(type(ref.value), match=_escaped(ref.value)):
        getattr(U, name)(*args)


def _escaped(err) -> str:
    import re

    return re.escape(str(err))


def test_criteria_least_squares_match_spreg():
    reg = SimpleNamespace(n=30, k=4, utu=12.5)
    assert O.akaike(reg) == S_DIAG.akaike(reg)
    assert O.schwarz(reg) == S_DIAG.schwarz(reg)


def test_set_warn_and_iter_msg():
    a, b = SimpleNamespace(), SimpleNamespace()
    for reg, f in ((a, S_UT.set_warn), (b, C.set_warn)):
        f(reg, None)
        f(reg, "one")
        f(reg, "two")
    assert a.warning == b.warning
    for it in (3, 10):
        assert C.iter_msg(it, 10) == S_UT.iter_msg(it, 10)


def test_regression_props_match_spreg():
    attrs = dict(
        y=X[:, :1], u=X[:, 1:2], n=20, k=3, sig2=np.float64(2.0), xtxi=np.eye(3)
    )

    def make(base_y, base_vm):
        cls = type("R", (base_y, base_vm), {})
        r = cls()
        r.__dict__.update(attrs)
        return r

    ref, ours = (
        make(S_UT.RegressionPropsY, S_UT.RegressionPropsVM),
        make(C.RegressionPropsY, C.RegressionPropsVM),
    )
    for name in ("mean_y", "std_y", "utu", "sig2n", "sig2n_k", "vm"):
        np.testing.assert_array_equal(getattr(ours, name), getattr(ref, name))
        setattr(ref, name, 7.0)
        setattr(ours, name, 7.0)
        assert getattr(ours, name) == getattr(ref, name) == 7.0


def _probit(cls_name):
    reg = type(cls_name, (), {})()
    reg.__dict__.update(
        fit={"TPR": 80.0, "TNR": 70.0, "BA": 75.0, "PREDPC": 74.0},
        k=3,
        n=50,
        logl=-20.5,
        LR=(12.3, 0.002),
        mcfadrho=0.31,
        scalem="xmean",
        slopes=np.array([[0.1], [0.2]]),
        slopes_std_err=np.array([[0.01], [0.02]]),
        slopes_z_stat=np.array([[10.0, 0.0], [10.0, 0.0]]),
        name_x=["CONSTANT", "a", "b"],
        predtable={
            "actpos": 20,
            "predpos": 18,
            "truepos": 16,
            "falseneg": 4,
            "actneg": 30,
            "predneg": 32,
            "trueneg": 28,
            "falsepos": 2,
        },
        KP_error=(1.5, 0.2),
        Pinkse_error=(2.5, 0.1),
        PS_error=(3.5, 0.06),
    )
    return reg


@pytest.mark.parametrize("cls_name", ["Probit", "SpatialProbit"])
@pytest.mark.parametrize(
    "kw",
    [
        dict(predflag=True),
        dict(spat_diag=True, predflag=True),
        dict(sptests_only=True),
        dict(),
    ],
)
def test_probit_out_matches_spreg(cls_name, kw):
    reg = _probit(cls_name)
    if cls_name == "Probit":
        reg.scalem = "phimean" if kw.get("predflag") else "xmean"
    assert O.probit_out(reg, **kw) == S_OUT._probit_out(reg, **kw)


@pytest.mark.parametrize(
    "coords", [["x", "y"], ["longitude_name", "latitude_name"], "c"]
)
@pytest.mark.parametrize("transform", [["power"], ["power", "exponential"]])
def test_nslx_out_matches_spreg(coords, transform):
    reg = SimpleNamespace(
        sign=1.25,
        utu=40.0,
        sig2=np.array([[1.2]]),
        ll=np.array(-50.0),
        schwarz=np.array(110.0),
        aic=np.array(105.0),
        name_coords=coords,
        distance_metric="euclidean",
        transform=transform,
        knn=[5] * len(transform),
        d_upper_bound=[np.inf] * len(transform),
    )
    for section in ("top", "mid"):
        assert O.nslx_out(reg, section) == S_OUT._nslx_out(reg, section)


def test_summary_vm_without_name_z():
    reg = SimpleNamespace(name_x=["a", "b"], vm=np.array([[1.0, 0.1], [0.1, 2.0]]))
    assert O._summary_vm(reg) == S_OUT._summary_vm(reg)


def test_instruments_without_names():
    ref = _instruments_spreg([], ["W_y"])
    assert O._instruments([], ["W_y"]) == ref


def _instruments_spreg(name_q, name_yend):
    # the instrument lines of spreg's out_part_middle
    import textwrap

    insts = "Instruments: "
    for name in sorted(name_q):
        insts += name + ", "
    wrap = textwrap.TextWrapper(width=76, subsequent_indent="             ")
    insts = wrap.fill(insts[:-2]) + "\n"
    inst2 = "Instrumented: "
    for name in sorted(name_yend):
        inst2 += name + ", "
    return wrap.fill(inst2[:-2]) + "\n" + insts


def _effects_reg(regimes: bool, constant: bool):
    names, types, regs = [], [], []
    for r in ("r0", "r1") if regimes else ("r0",):
        if constant:
            names.append(f"{r}_CONSTANT")
            types.append("o")
            regs.append(r)
        for v in ("a", "b"):
            names.append(f"{r}_{v}")
            types.append("x")
            regs.append(r)
    for r in ("r0", "r1") if regimes else ("r0",):
        for v in ("a", "b"):
            names.append(f"{r}_W_{v}")
            types.append("wx")
            regs.append(r)
    names.append("W_y")
    types.append("rho")
    regs.append("_Global")
    if not regimes:
        regs = [0] * len(names)  # one regime label throughout, as spreg
    out = pd.DataFrame({"var_names": names, "var_type": types, "regime": regs})
    betas = np.arange(1.0, len(names) + 1).reshape(-1, 1)
    return SimpleNamespace(output=out, betas=betas)


@pytest.mark.parametrize("regimes", [False, True])
@pytest.mark.parametrize("constant", [False, True])
@pytest.mark.parametrize("slx_lags", [0, 1])
def test_sp_effects_matches_spreg(regimes, constant, slx_lags):
    reg = _effects_reg(regimes, constant)
    variables = reg.output.query("var_type == 'x'")
    spmult = {"ati": 2.0, "adi": 1.2, "aii": 0.8}
    ref = S_SPU._sp_effects(copy.deepcopy(reg), variables, spmult, slx_lags)
    ours = C._sp_effects(copy.deepcopy(reg), variables, spmult, slx_lags)
    for a, b in zip(ours, ref, strict=True):
        np.testing.assert_array_equal(a, b)
