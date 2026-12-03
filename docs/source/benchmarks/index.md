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

# Benchmarks

Speed, memory and accuracy of torchspreg's ML estimators against exact
computation and [spreg](https://github.com/pysal/spreg).

```{code-cell} ipython3
:tags: [remove-input]

import json
from pathlib import Path

from IPython.display import Markdown

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents]
            if (p / "benchmarks" / "results").is_dir())


def load(name):
    return json.loads((ROOT / "benchmarks" / "results" / name).read_text())


def fmt(t):
    return f"{t:.0f}" if t >= 10 else f"{t:.1f}"


def mem(m):
    return f"{m:.1f}" if m >= 10 else f"{m:.2f}"


ca_rec, rs_rec = load("california-4nn-apple-m2.json"), load("raster-1000x1000-apple-m2.json")
ca = {r["label"]: r for r in ca_rec["results"]
      if r["model"] == "error" and "skipped" not in r}
rs = {r["label"]: r for r in rs_rec["results"] if r["model"] == "lag"}
sp, lu = ca["spreg LU"], ca["lu cpu"]
same = max(sp["d_spatial_in_se"], sp["max_d_beta_in_se"]) < 1e-3
cpu, mps = rs["cheb cpu"], rs["cheb mps"]
Markdown(
    "| Data | n | spreg `\"LU\"` | torchspreg |\n|---|---:|---|---|\n"
    f"| California housing, spatial error | {ca_rec['data']['n']:,} | "
    f"{fmt(sp['total_s'])} s, {mem(sp['peak_memory_gib'])} GiB | "
    f"`\"lu\"`: {fmt(lu['total_s'])} s, {mem(lu['peak_memory_gib'])} GiB"
    + (", same estimates |" if same else " |")
    + f"\n| simulated raster, spatial lag | {rs_rec['design']['n']:,} | "
    "not run (dense n × n inverse) | "
    f"`\"cheb\"`: {fmt(mps['total_s'])} s, {mem(mps['peak_memory_gib'])} GiB (MPS, float32); "
    f"{fmt(cpu['total_s'])} s, {mem(cpu['peak_memory_gib'])} GiB (CPU, float64) |"
)
```

**Status: preliminary.** Every result so far is from one Apple M2 laptop,
below [#2](https://github.com/jameshorine/torchspreg/issues/2)'s protocol. The
full run on dedicated hardware and CUDA
([#48](https://github.com/jameshorine/torchspreg/issues/48)) are pending.

| Page | Answers |
|---|---|
| {doc}`design` | what is measured, and why this way |
| {doc}`setup` | how it is measured, on what, and how to reproduce it |
| {doc}`results` | what happened, on which machine, at which commit |
| {doc}`study` | planned: speed against accuracy by method, precision and device ([#169](https://github.com/jameshorine/torchspreg/issues/169)) |

```{toctree}
:hidden:

design
setup
results
study
```
