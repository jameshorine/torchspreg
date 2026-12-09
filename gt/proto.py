"""Prototype: three flagged #226 tables rendered with Great Tables, from the built docs' values."""
import io, sys
from pathlib import Path
import pandas as pd
from bs4 import BeautifulSoup
from great_tables import GT, md

H = Path("/Users/jameshorine/repos/torchspreg/docs/build/html/user-guide")
OUT = Path(sys.argv[1])

def table(page, idx, **kw):
    s = BeautifulSoup((H / page).read_text(), "html.parser")
    return pd.read_html(io.StringIO(str(s.select("div.cell_output")[idx].find("table"))), **kw)[0]

def themed(gt):
    return gt.tab_options(table_font_size="0.8rem", heading_title_font_size="0.9rem",
                          heading_subtitle_font_size="0.75rem", column_labels_font_weight="bold",
                          source_notes_font_size="0.7rem", data_row_padding="4px")

# A. raster sizes (tutorial-raster, "Cells and weights at each size"): transposed, separators
sz = table("tutorial-raster.html", 13, index_col=0)
sz.index = [i.replace(" x ", " × ") for i in sz.index]
iso = sz.pop("isolated cells (rook, queen)"); comp = sz.pop("components (rook, queen)")
long = sz.T.astype("int64")
long = long.astype(object)
long.loc["isolated cells (rook, queen)"] = iso.values
long.loc["components (rook, queen)"] = comp.values
long = long.reset_index(names="quantity")
long["group"] = ["grid"] + ["removed"] * 4 + ["result"] * 3 + ["result"] * 2
long["quantity"] = long["quantity"].str.replace("removed: ", "")
a = (GT(long, rowname_col="quantity", groupname_col="group")
     .tab_header("Cells and weights at each raster size")
     .fmt_integer(columns=list(sz.index), rows=list(range(8)))
     .cols_align("right", columns=list(sz.index))
     .tab_source_note("Rook and queen contiguity on the land mask; valid cells = grid cells − removed."))

# B. agreement with spreg (tutorial-panels): row groups by model, scientific columns
ag = table("tutorial-panels.html", 19, index_col=0)
for c in ["max abs. diff.", "max rel. diff.", "rtol", "atol"]:
    ag[c] = pd.to_numeric(ag[c])
ag["ok"] = ag["ok"].map({True: "✓", False: "✗"})
b = (GT(ag, rowname_col="quantity", groupname_col="model")
     .tab_header("Agreement with spreg", "Largest difference per quantity, and the tolerance it is checked against")
     .fmt_scientific(columns=["max abs. diff.", "max rel. diff."], decimals=1)
     .fmt_scientific(columns=["rtol", "atol"], decimals=0)
     .sub_missing(missing_text="—")
     .tab_spanner("difference", columns=["max abs. diff.", "max rel. diff.", "at"])
     .tab_spanner("tolerance", columns=["rtol", "atol", "ok"])
     .cols_label(**{"max abs. diff.": "max abs.", "max rel. diff.": "max rel.", "spreg": "spreg fit"}))

# C. durbin impacts: two-level header as spanners
du = table("durbin.html", 2, header=[0, 1], index_col=0)
du.columns = [f"{a}|{b}" for a, b in du.columns]
du = du.reset_index(names="variable")
cs = [c for c in du.columns if c != "variable"]
c = (GT(du, rowname_col="variable")
     .tab_header("Impacts: spreg against LeSage–Pace")
     .tab_spanner("spreg", columns=[x for x in cs if x.startswith("spreg|")])
     .tab_spanner("LeSage–Pace", columns=[x for x in cs if x.startswith("LeSage")])
     .cols_label(**{x: x.split("|")[1].replace("SE ", "s.e. ") for x in cs})
     .fmt_number(columns=cs, decimals=3))

for name, gt in {"gt-a-sizes": a, "gt-b-agreement": b, "gt-c-durbin": c}.items():
    (OUT / f"{name}.frag.html").write_text(themed(gt).as_raw_html())
print("ok")
