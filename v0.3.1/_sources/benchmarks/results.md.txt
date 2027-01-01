---
jupytext:
  text_representation:
    format_name: myst
kernelspec:
  display_name: Python 3
  language: python
  name: python3
mystnb:
  render_markdown_format: myst
---

# Results

What the benchmarks found, on which machine, at which commit. Every table is
generated when the docs are built, from the JSON files in
[`benchmarks/results/`](https://github.com/jameshorine/torchspreg/tree/main/benchmarks/results).
Each section names its machine, date, commit and whether it meets
[#2](https://github.com/jameshorine/torchspreg/issues/2)'s protocol (1 cold
fit, 2 warm-up fits, 30 timed fits, k up to 128, n up to 10⁷, a 1-thread run,
dedicated hardware; {doc}`setup`). Below it, results are **preliminary**.

```{code-cell} ipython3
:tags: [remove-cell]

import json
from pathlib import Path

import numpy as np
from IPython.display import Markdown

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents]
            if (p / "benchmarks" / "results").is_dir())
REPO = "https://github.com/jameshorine/torchspreg"


def load(name):
    return json.loads((ROOT / "benchmarks" / "results" / name).read_text())


def recorded(names, why):
    """One line: machine, date, commit, files, protocol status."""
    recs = [load(n) for n in names]
    env = recs[0]["environment"]
    dates = sorted({r["created_utc"][:10] for r in recs})
    shas = sorted({r["environment"]["git_commit"] for r in recs})
    commits = ", ".join(f"[`{s[:7]}`]({REPO}/commit/{s})" for s in shas)
    if any(r["environment"].get("code_modified") for r in recs):
        commits += " with uncommitted changes"
    files = ", ".join(f"[`{n}`]({REPO}/blob/main/benchmarks/results/{n})" for n in names)
    return Markdown(
        f"**{env['cpu']}**, {env['memory_gib']:.0f} GiB · {', '.join(dates)} · "
        f"commit {commits} · {files}\n\n"
        f"**Preliminary:** {why}; below #2's protocol.")


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |",
             "|" + "|".join("---:" if i else "---" for i in range(len(header))) + "|"]
    lines += ["| " + " | ".join(map(str, r)) + " |" for r in rows]
    return "\n".join(lines)


def dec(values, base=2):
    """One column's decimal count: ``base``, widened so its smallest value keeps 2 digits."""
    nz = [abs(v) for v in values if v]
    return max(base, 1 - int(np.floor(np.log10(min(nz))))) if nz else base


def s(t, d=2):
    return f"{t:,.{d}f} s"


def gib(m):
    return f"{m:.2f} GiB"


def num(t, d=2):
    """A table value without its unit (the unit goes in the caption)."""
    return f"{t:,.{d}f}"
```

(results-scaling)=
## Scaling

```{code-cell} ipython3
:tags: [remove-input]

SC = "prelim/scaling-prelim-apple-m2.json"
sc = load(SC)
st = sc["settings"]
recorded([SC], f"{st['repeat']} timed fits after {st['warmup']} warm-up, "
         f"k ∈ {{{', '.join(map(str, sc['design']['k_sweep']['ks']))}}}, "
         f"n ≤ {max(p['n'] for p in sc['design']['points']):,}, "
         f"{st['threads']['threads']} threads, no 1-thread run, a laptop")
```

![Time against n, per combination, lag and error models](../../../benchmarks/results/prelim/figures/time-vs-n-apple-m2.png)

![Peak memory against n, per combination](../../../benchmarks/results/prelim/figures/memory-vs-n-apple-m2.png)

![Time against k at n ≈ 10⁵, per combination](../../../benchmarks/results/prelim/figures/time-vs-k-apple-m2.png)

```{code-cell} ipython3
:tags: [remove-input]

LABELS = ["spreg LU", "lu cpu", "cheb cpu", "cheb mps"]
res = {(r["model"], r["n"], r["k"], r["label"]): r for r in sc["results"]}
ns = sorted({r["n"] for r in sc["results"] if r["k"] == 2})


NAMES = ['spreg `"LU"`', '`"lu"`, CPU', '`"cheb"`, CPU', '`"cheb"`, MPS']


def value(r, key):
    if r is None or "skipped" in r:
        return None
    return r["stats"]["median"] if key == "time" else r["peak_memory_gib"]


def rows_for(key):
    grid = [[value(res.get(("lag", n, 2, lab)), key) for n in ns] for lab in LABELS]
    ds = [dec([v for v in col if v is not None]) for col in zip(*grid, strict=True)]
    return [[name, *("—" if v is None else num(v, d) for v, d in zip(vals, ds, strict=True))]
            for name, vals in zip(NAMES, grid, strict=True)]


head = ["method", *(f"n = {n:,}" for n in ns)]
sp_skip = min(r["n"] for r in sc["results"] if r["label"] == "spreg LU" and "skipped" in r)
timed = [r for r in sc["results"] if "skipped" not in r]
med = {(r["model"], r["n"], r["k"], r["label"]): r["stats"]["median"] for r in timed}
err_vs_lag = max(abs(med["error", n, k, lab] / t - 1)
                 for (m, n, k, lab), t in med.items() if m == "lag")
sp = sc["speedup"]
at_1e4 = [x["ratio"] for x in sp["ratios"] if x["n"] == 10_000]
k_side = sc["design"]["k_sweep"]["side"] ** 2
ks = sc["design"]["k_sweep"]["ks"]
k_up = {lab: max(med[m, k_side, k, lab] / med[m, k_side, ks[0], lab]
                 for m in ("lag", "error") for k in ks)
        for lab in ("lu cpu", "cheb cpu", "cheb mps")}
mps_small = min(med[m, ns[0], 2, "cheb mps"] for m in ("lag", "error"))
Markdown(
    "Lag model, k = 2, median time (s):\n\n" + table(head, rows_for("time"))
    + "\n\nPeak memory (GiB):\n\n" + table(head, rows_for("memory"))
    + f"\n\n—: not run. spreg's dense n × n inverse needs "
    f"{8 * sp_skip**2 / 2**30:,.0f} GiB at n = {sp_skip:,}; `\"lu\"` is not run "
    f"above n = {st['lu_max_n']:,}."
    + f"\n\n* Error-model times are within {err_vs_lag:.0%} of the lag model's."
    + f"\n* Speedup over spreg, geometric mean over n ≤ 10⁴: {sp['geometric_mean']:.0f}×; "
    f"at n = 10⁴, {min(at_1e4):.0f}–{max(at_1e4):.0f}×."
    + f"\n* k barely matters: up to k = {ks[-1]}, a fit takes at most "
    f"{k_up['lu cpu']:.1f}× its k = {ks[0]} time with `\"lu\"`, "
    f"{max(k_up['cheb cpu'], k_up['cheb mps']):.1f}× with `\"cheb\"`."
    + f"\n* MPS costs about {mps_small:.1f} s at n ≈ 10³ (there the standard errors "
    "are a dense solve on the CPU, on any device), so it leads only from n ≈ 10⁴."
    + "\n* Equivalence checks (spreg `\"LU\"` and `\"cheb\"` against `\"lu\"`): "
    + (f"all passed where `\"lu\"` runs (n ≤ {st['lu_max_n']:,}); larger fits have "
       "no reference." if sc["equivalence"]["passed"] else
       "**failed** for " + "; ".join(sc["equivalence"]["failed"])
       + f" (float32 error model, [#167]({REPO}/issues/167)).")
)
```

(results-california)=
## California housing

```{code-cell} ipython3
:tags: [remove-input]

CA = ["california-4nn-apple-m2.json", "california-4nn-sym-apple-m2.json"]
ca = [load(n) for n in CA]
recorded(CA, f"time of the first fit in a fresh process ({ca[0]['settings']['repeat']} "
         "fits per process; the fastest later fit shown as *warm* for MPS); spreg fits once; "
         f"{ca[0]['environment']['torch_threads']} threads; a laptop")
```

Time and peak memory of the error / lag fit, the largest difference from
`"lu"` over both models, in `"lu"`'s {term}`standard errors <standard error>` (SE), and the
log-likelihood difference from `"lu"`.

```{code-cell} ipython3
:tags: [remove-input]

ORDER = ["spreg LU", "lu cpu", "cheb cpu", "cheb mps", "mc cpu", "mc mps"]


def ca_table(rec):
    by = {(r["model"], r["label"]): r for r in rec["results"] if "skipped" not in r}
    times = [r[k] for r in by.values() for k in ("total_s", "warm_total_s") if r.get(k)]
    d = dec(times)  # one decimal count for every time in the column
    rows = []
    for lab in ORDER:
        if ("error", lab) not in by:
            continue
        e, g = by["error", lab], by["lag", lab]
        method, dev = ('spreg `"LU"`', "CPU") if lab == "spreg LU" else (
            f'`"{lab.split()[0]}"`', lab.split()[1].upper())

        def t(r):
            w = r.get("warm_total_s")
            return s(r["total_s"], d) + (f" ({w:.{d}f} warm)" if dev == "MPS" else "")

        if lab == "lu cpu":
            diff, ll = "reference", "reference"
        else:
            dmax = max(r[k] for r in (e, g) for k in ("d_spatial_in_se", "max_d_beta_in_se"))
            diff = f"{dmax:.1e} SE"
            dll = [r["logll"] - by[r["model"], "lu cpu"]["logll"] for r in (e, g)]
            ll = " / ".join(f"{x:+.1e}" for x in dll)
        rows.append([method, dev, f"{t(e)} / {t(g)}",
                     f"{e['peak_memory_gib']:.2f} / {g['peak_memory_gib']:.2f}", diff, ll])
    return table(["method", "device", "time, error / lag", "peak memory (GiB), error / lag",
                  "largest difference in estimates", "log-likelihood difference, error / lag"],
                 rows)


ratios = []
for rec in ca:
    by = {(r["model"], r["label"]): r for r in rec["results"] if "skipped" not in r}
    for m in ("error", "lag"):
        a, b = by[m, "lu cpu"], by[m, "spreg LU"]
        se = np.r_[a["std_err"], a["se_spatial"]] / np.r_[b["std_err"], b["se_spatial"]] - 1
        ratios.append((b["total_s"] / a["total_s"],
                       b["peak_memory_gib"] / a["peak_memory_gib"], np.abs(se).max()))
lu_err = next(r for r in ca[0]["results"] if r["label"] == "lu cpu" and r["model"] == "error")
t_ratio, m_ratio, se_diff = zip(*ratios, strict=True)
rep, ties = ca[0]["replication_table1_sar"], ca[0]["tie_sensitivity"]
Markdown(
    f"The paper's weights (`\"cheb\"` does not apply: the 4-nearest-neighbour "
    f"relation is not symmetric, so W is not similar to a symmetric matrix):\n\n{ca_table(ca[0])}"
    f"\n\nSymmetrized weights:\n\n{ca_table(ca[1])}"
    f"\n\n* `\"lu\"` and spreg: same estimates and log-likelihood (paper's weights: "
    f"λ̂ = {lu_err['spatial']:.5f}, log-likelihood {lu_err['logll']:.2f}); standard errors "
    f"within {max(se_diff):.1%}; {min(t_ratio):.0f} to {max(t_ratio):.0f} times faster and "
    f"{min(m_ratio):.0f} to {max(m_ratio):.0f} times less memory."
    f"\n* Paper's Table 1, OLS: all 9 coefficients and t statistics "
    + ("reproduced to the published 4 decimals." if ca[0]["ols_check"]["matches_paper"]
       else "**not reproduced**.")
    + f"\n* Paper's Table 1, spatial error: λ̂ = {rep['lambda']:.4f} (paper: "
    f"{rep['paper_alpha']}), coefficients within {rep['max_abs_d_beta']:.4f}."
    f"\n* Tie order alone moves λ̂ from {ties['min']:.4f} to {ties['max']:.4f} over "
    f"{len(ties['lambda'])} orders (row, reverse row, and random orders with and without "
    "keeping coincident block groups together), a range that contains the published value."
)
```

(results-raster)=
## Raster scale

```{code-cell} ipython3
:tags: [remove-input]

RS = ["raster-100x100-apple-m2.json", "raster-1000x1000-apple-m2.json"]
rs = [load(n) for n in RS]
recorded(RS, f"time of the first fit in a fresh process ({rs[0]['settings']['repeat']} "
         "fits per process; the fastest later fit shown as *warm* for MPS); spreg fits once; "
         f"{rs[0]['environment']['torch_threads']} threads; a laptop")
```

```{code-cell} ipython3
:tags: [remove-input]

spreg_d = []
cols = [(rec, m) for rec in rs for m in ("lag", "error")]
by_rec = [{(r["model"], r["label"]): r for r in rec["results"]} for rec in rs]
get = {(id(rec), m, lab): b.get((m, lab)) for rec, b in zip(rs, by_rec, strict=True)
       for m in ("lag", "error") for lab in ("cheb cpu", "cheb mps", "spreg LU")}


def val(rec, m, lab, field):
    r = get[id(rec), m, lab]
    return None if r is None else r[field]


def rows_of(spec):
    """Table rows from (name, label, field), one decimal count per column."""
    grid = [[val(rec, m, lab, field) for rec, m in cols] for _, lab, field in spec]
    ds = [dec([v for v in col if v is not None]) for col in zip(*grid, strict=True)]
    return [[name, *("—" if v is None else num(v, d) for v, d in zip(vals, ds, strict=True))]
            for (name, _, _), vals in zip(spec, grid, strict=True)]


head = ["method", *(f"n = {rec['design']['n']:,}, {m}" for rec, m in cols)]
time_rows = rows_of([('`"cheb"`, CPU', "cheb cpu", "total_s"),
                     ('`"cheb"`, MPS', "cheb mps", "total_s"),
                     ('`"cheb"`, MPS, warm', "cheb mps", "warm_total_s"),
                     ('spreg `"LU"`', "spreg LU", "total_s")])
mem_rows = rows_of([('`"cheb"`, CPU', "cheb cpu", "peak_memory_gib"),
                    ('`"cheb"`, MPS', "cheb mps", "peak_memory_gib"),
                    ('spreg `"LU"`', "spreg LU", "peak_memory_gib")])
for rec, by in zip(rs, by_rec, strict=True):
    for m in ("lag", "error"):
        cpu, mps = by[m, "cheb cpu"], by[m, "cheb mps"]
        sp_ = by.get((m, "spreg LU"))
        if sp_:
            ref = np.r_[sp_["betas"], sp_["spatial"]]
            se = np.r_[sp_["std_err"], sp_["se_spatial"]]
            spreg_d += [np.max(np.abs(np.r_[r["betas"], r["spatial"]] - ref) / se)
                        for r in (cpu, mps)]
big = {r["model"]: r for r in rs[1]["results"] if r["label"] == "cheb cpu"}
Markdown(
    "Time (s), `\"cheb\"` against spreg `\"LU\"`:\n\n" + table(head, time_rows)
    + "\n\nPeak memory (GiB):\n\n" + table(head, mem_rows)
    + "\n\n—: not run (spreg's dense n × n inverse). *warm*: the fastest later fit "
    "in the same process."
    + f"\n\n* At n = {rs[1]['design']['n']:,}: ρ̂ = {big['lag']['spatial']:.4f} "
    f"(SE {big['lag']['se_spatial']:.4f}), λ̂ = {big['error']['spatial']:.4f} "
    f"(SE {big['error']['se_spatial']:.4f}); true value {rs[1]['design']['rho']}."
    + f"\n* At n = {rs[0]['design']['n']:,}, `\"cheb\"` and spreg agree within "
    f"{max(spreg_d):.3f} SE."
)
```

(results-tutorial-raster)=
## Raster tutorial

```{code-cell} ipython3
:tags: [remove-input]

TR = "tutorial-raster-small-apple-m2.json"
tr = load(TR)
recorded([TR], f"`--config small`: {tr['settings']['repeat']} timed fits after "
         f"{tr['settings']['warmup']} warm-up, n ≤ 10⁵, "
         f"{tr['settings']['threads']['threads']} threads, a laptop")
```

The {doc}`raster tutorial's <../user-guide/tutorial-raster>` masked {term}`raster`;
its {ref}`Timings <tutorial-raster-timings>` section has IQR, memory and
accuracy.

```{code-cell} ipython3
:tags: [remove-input]

LABS = ["full cpu", "ord cpu", "lu cpu", "cheb cpu", "mc cpu", "cheb mps", "spreg LU"]
by = {(r["n"], r["label"]): r for r in tr["results"] if r["model"] == "lag"}
ns = sorted({r["n"] for r in tr["results"]})
d_lab = {lab: dec([by[n, lab]["stats"]["median"] for n in ns
                   if "skipped" not in by[n, lab]]) for lab in LABS}
rows = []
for n in ns:
    rows.append([f"{n:,}", *("—" if "skipped" in by[n, lab]
                             else s(by[n, lab]["stats"]["median"], d_lab[lab])
                             for lab in LABS)])
head = ["n", *(f'`"{lab.split()[0]}"`, {lab.split()[1].upper()}' for lab in LABS[:-1]),
        'spreg `"LU"`']
Markdown("Lag model, median time (— : not run at that size).\n\n" + table(head, rows)
         + "\n\n* Equivalence checks: "
         + ("all passed." if tr["equivalence"]["passed"] else "**failed**.")
         + "\n* Pending: 10⁶ and 10⁷ cells (`--config full`), and CUDA.")
```

(results-panels)=
## Panels (NCOVR)

```{code-cell} ipython3
:tags: [remove-input]

PN = "panel-ncovr-apple-m2.json"
pn = load(PN)
recorded([PN], f"{pn['design']['timing']}, a laptop")
```

```{code-cell} ipython3
:tags: [remove-input]

med_ms = {lib: [1e3 * r[lib]["stats"]["median"] for r in pn["results"]]
          for lib in ("torchspreg", "spreg")}
d_ms = {lib: dec(v, base=1) for lib, v in med_ms.items()}
d_ratio = dec([sp_t / t for t, sp_t in zip(med_ms["torchspreg"], med_ms["spreg"],
                                            strict=True)], base=1)
rows = [[f"`{r['model']}`", num(t, d_ms["torchspreg"]), num(sp_t, d_ms["spreg"]),
         f"{sp_t / t:.{d_ratio}f}×"]
        for r, t, sp_t in zip(pn["results"], med_ms["torchspreg"], med_ms["spreg"],
                              strict=True)]
worst, where = max((v, f"`{r['model']}` {k}") for r in pn["results"]
                   for k, v in r["max_rel_diff"].items())
Markdown(
    f"{pn['design']['data']}; {pn['design']['model']}; {pn['design']['weights']}. "
    "Median time (ms):\n\n"
    + table(["model", "torchspreg", "spreg", "spreg / torchspreg"], rows)
    + "\n\n* Largest relative difference from spreg in estimates, standard errors and "
    f"log-likelihood: {worst:.1e} ({where}); "
    + ("no failures." if not pn["failures"] else "**failures**.")
)
```

(results-spatial-ml)=
## Spatial ML on devices

```{code-cell} ipython3
:tags: [remove-input]

ML = "spatial-ml-devices-apple-m2.json"
ml = load(ML)
recorded([ML], f"{ml['design']['epochs']:,} epochs, median per epoch over the last "
         f"{ml['design']['timed_epochs']:,}, a laptop")
```

The {doc}`spatial ML tutorial's <../user-guide/tutorial-spatial-ml>` part 2
model, with `method="cheb"`.

```{code-cell} ipython3
:tags: [remove-input]

d = ml["design"]
d_setup = dec([r["setup_s"] for r in ml["results"]])
d_total = dec([r["total_s"] for r in ml["results"]])
rows = [[f"{r['n']:,}", r["device"].upper(), r["dtype"], s(r["setup_s"], d_setup),
         f"{1e3 * r['epoch_median_s']:,.2f}", s(r["total_s"], d_total),
         gib(r["peak_memory_gib"])]
        for r in ml["results"]]
Markdown(f"{d['model']}; {d['weights']}; f(x) = {d['f']}.\n\n"
         + table(["n", "device", "dtype", "setup", "ms / epoch (median)",
                 f"total, {d['epochs']:,} epochs", "peak memory"], rows))
```

(results-cuda-t4)=
## CUDA on a T4 (preliminary)

```{code-cell} ipython3
:tags: [remove-input]

import re
import xml.etree.ElementTree as ET

T4 = "colab-cuda-t4-2026-12-09"
env = load(f"{T4}/env.json")
Markdown(
    f"**{env['gpu']}**, Google Colab · {T4[-10:]} · torchspreg 0.1.4 from PyPI, "
    f"torch {env['packages']['torch']} (CUDA {env['torch_cuda']}) · "
    f"[#228]({REPO}/issues/228) · [`{T4}/`]({REPO}/tree/main/benchmarks/results/{T4})"
    "\n\n**Preliminary:** one fit per check; no timing, because Colab GPUs are "
    "shared.")
```

Correctness and memory on CUDA, from the
[validation notebook](https://github.com/jameshorine/torchspreg/blob/main/notebooks/colab_cuda_validation.ipynb).

```{code-cell} ipython3
:tags: [remove-input]


def junit(name):
    """Cases run, failed, and CUDA cases run, from a JUnit XML file."""
    path = ROOT / "benchmarks" / "results" / T4 / name
    cases = list(ET.parse(path).getroot().iter("testcase"))
    failed = sum(c.find("failure") is not None or c.find("error") is not None
                 for c in cases)
    ran = sum(c.find("skipped") is None for c in cases)
    cuda = sum(bool(re.search(r"\[[^\]]*\bcuda\b", c.get("name", "")))
               and c.find("skipped") is None for c in cases)
    return f"{ran:,} run, {failed} failed ({cuda} `cuda` cases)"


def val(x):
    """A number from this run's formatted strings ("9,998,244", "0.48")."""
    return float(str(x).replace(",", ""))


prec = load(f"{T4}/precision.json")["rows"]
nn = load(f"{T4}/nn.json")["rows"]
def worst(method, ref):
    """The largest difference in SE, and the sizes, against one reference."""
    rows = [r for r in prec if r["method"] == method and r["reference"].startswith(ref)]
    return (max(val(r["max |diff| / SE"]) for r in rows),
            " and ".join(sorted({r["n"] for r in rows}, key=val)))


def within(x):
    """'within x' at 3 decimals; a stored 0 (rounded at 3 decimals) is 'below 0.0005'."""
    return "below 0.0005" if x == 0 else f"within {x:.3f}"


precision_rows = [
    [f"`{m}`, float32 and float64, against `{ref}` on the CPU in float64",
     "{} s.e. (n = {}; lag and error)".format(within(worst(m, ref)[0]), worst(m, ref)[1])]
    for m in ("cheb", "mc") for ref in ("lu", "cheb")
]
impacts = max(float(r["value"].split()[-1]) for r in nn
              if r["check"].startswith("impacts"))
train = next(r for r in nn if r["check"].startswith("nn"))
Markdown(table(["check", "result"], [
    ["test suite", junit("tests.xml")],
    ["scale checks", junit("scale.xml")],
    *precision_rows,
    ["impacts against CPU float64", f"max relative difference {impacts:.1e}"],
    ["`torchspreg.nn` training (Adam)",
     f"ρ̂ {train['value'].replace(' vs ', ' vs `ML_Lag` ')}"],
]))
```

```{code-cell} ipython3
:tags: [remove-input]

mem = load(f"{T4}/memory.json")["rows"]
peak = {(r["n"], r["dtype"]): r["device peak (GiB)"] for r in mem}
ns = sorted({r["n"] for r in mem}, key=val)
Markdown("Peak GPU memory (`torch.cuda.max_memory_allocated`), one `cheb` lag fit, "
         "GiB:\n\n" + table(["n", "float32", "float64"],
                             [[n, peak[n, "float32"], peak[n, "float64"]] for n in ns]))
```

(results-scale)=
## Scale checks

Pass or fail per release, with the hardware, on the release issue
({ref}`setup <setup-scale-checks>`). No timing or memory recorded yet; that
waits for [#126](https://github.com/jameshorine/torchspreg/issues/126)'s
follow-up.

## Pending

| Run | Issue |
|---|---|
| full #2 protocol run, dedicated CPU box | [#2](https://github.com/jameshorine/torchspreg/issues/2) |
| {term}`CUDA` timing | [#48](https://github.com/jameshorine/torchspreg/issues/48) |
| NYC block-level earnings | [#97](https://github.com/jameshorine/torchspreg/issues/97) |

New machines are added here as sections; {doc}`design` and {doc}`setup` do
not change.
