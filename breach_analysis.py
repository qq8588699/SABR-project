#!/usr/bin/env python3
"""
Breach analysis across COB dates.

For each record, a breach = historical value > 97.7th percentile of that
record's simulated values. Each input file is one COB date (up to ~52 files).

Input  : files (CSV / Excel / Parquet). Each row is one record with one
         "historical" column and N simulation columns (e.g. 1000).
         The COB date is read from the file name (e.g. pnl_2026-03-14.csv,
         sims_20260314.parquet). Files without a date are kept in name order.
Output : breach_summary.csv         - one row per COB date
         breach_detail.csv          - one row per record
         breach_over_time.png       - breach % per date + cumulative breaches
         percentile_heatmap.png     - where historical values fall within their
                                      simulations, per date

Usage examples
--------------
  python breach_analysis.py data/*.csv --hist-col Historical
  python breach_analysis.py data/*.xlsx --hist-col 0 --sim-cols 1:1001
  python breach_analysis.py data/*.csv --id-cols RecordID --hist-col Hist
  python breach_analysis.py data/*.csv --date-format %d%m%Y
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import binom

# ---- chart styling ---------------------------------------------------------
BLUE, RED, GREEN = "#257de0", "#dc3c3d", "#0aac23"
INK, INK2, GRID, BAND = "#191919", "#666666", "#e6e6e6", "#e9e9e9"
DIVERGING = LinearSegmentedColormap.from_list(
    "blue_gray_red", ["#1757ac", "#84b9f3", "#efefef", "#f18a59", "#b3262a"])
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlecolor": INK,
})


# ---- loading ---------------------------------------------------------------
def read_any(path: Path) -> pd.DataFrame:
    ext = path.suffix.lower()
    if ext in (".csv", ".txt"):
        return pd.read_csv(path)
    if ext in (".xlsx", ".xls"):
        return pd.read_excel(path)
    if ext == ".parquet":
        return pd.read_parquet(path)
    raise ValueError(f"Unsupported file type: {path}")


def cob_date(path: Path, fmt=None):
    """Pull the COB date out of a file name; None if not found."""
    name = path.stem
    if fmt:
        digits = re.search(r"\d[\d\-_.]{5,}\d", name)
        try:
            return pd.to_datetime(digits.group(0), format=fmt) if digits else None
        except ValueError:
            return None
    m = re.search(r"(\d{4})[-_.]?(\d{2})[-_.]?(\d{2})", name)
    if m:
        try:
            return pd.Timestamp(int(m[1]), int(m[2]), int(m[3]))
        except ValueError:
            pass
    return None


def pick_column(df, spec):
    """spec may be a column name or a 0-based integer position."""
    if spec is None:
        return df.columns[0]
    if spec in df.columns:
        return spec
    try:
        return df.columns[int(spec)]
    except (ValueError, IndexError):
        raise KeyError(f"Historical column '{spec}' not found")


def split_columns(df, hist_spec, sim_spec, id_cols):
    hist_col = pick_column(df, hist_spec)
    if sim_spec:                                    # e.g. "1:1001"
        a, b = (int(x) if x else None for x in sim_spec.split(":"))
        sim_cols = list(df.columns[a:b])
    else:                                           # everything else numeric
        drop = {hist_col, *(id_cols or [])}
        sim_cols = [c for c in df.columns
                    if c not in drop and pd.api.types.is_numeric_dtype(df[c])]
    return hist_col, sim_cols


# ---- core calculation ------------------------------------------------------
def analyse(df, hist_col, sim_cols, pct):
    hist = df[hist_col].to_numpy(dtype=float)
    sims = df[sim_cols].to_numpy(dtype=float)
    ok = ~np.isnan(hist)
    hist, sims = hist[ok], sims[ok]
    pfun = np.nanpercentile if np.isnan(sims).any() else np.percentile
    threshold = pfun(sims, pct, axis=1)                  # per-record 97.7th pct
    breach = hist > threshold
    rank = np.nanmean(sims < hist[:, None], axis=1) * 100  # 0-100
    return hist, breach, threshold, rank


def band(n, p, conf=0.95):
    """Breach counts consistent with a correctly calibrated model."""
    a = (1 - conf) / 2
    return binom.ppf(a, n, p), binom.ppf(1 - a, n, p)


def status_of(k, lo, hi):
    return "Too many" if k > hi else "Too few" if k < lo else "OK"


# ---- plots -----------------------------------------------------------------
def _x(summary):
    """Real dates if every file had one, else 1..N with labels."""
    if summary.cob_date.notna().all():
        return summary.cob_date, True
    return np.arange(len(summary)), False


def _mark_status(ax, x, y, status):
    for s, color, marker in (("Too many", RED, "^"), ("Too few", GREEN, "v")):
        m = (status == s).to_numpy()
        if m.any():
            ax.scatter(np.asarray(x)[m], np.asarray(y)[m], s=70, color=color,
                       marker=marker, zorder=5, edgecolor="white", linewidth=1.5)


def plot_over_time(summary, pct, out):
    exp = 100 - pct
    x, is_date = _x(summary)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7.5), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 2], "hspace": 0.28})

    # --- top: breach % per COB date
    ax1.fill_between(x, summary.accept_lo_pct, summary.accept_hi_pct,
                     color=BAND, lw=0, step="mid", zorder=0)
    ax1.axhline(exp, color=INK, ls="--", lw=1.2, zorder=1)
    ax1.plot(x, summary.breach_pct, color=BLUE, lw=2, marker="o", ms=5,
             markeredgecolor="white", markeredgewidth=1, zorder=3)
    _mark_status(ax1, x, summary.breach_pct, summary.status)
    ax1.set_ylabel("Records breaching (%)")
    ax1.set_ylim(0, max(summary.breach_pct.max(), summary.accept_hi_pct.max()) * 1.25)
    ax1.yaxis.grid(True, color=GRID); ax1.set_axisbelow(True)
    pooled = 100 * summary.breaches.sum() / summary.records.sum()
    n_out = (summary.status != "OK").sum()
    ax1.set_title(f"Breach rate by COB date  ·  historical > {pct}th percentile of "
                  f"simulations\nOverall {pooled:.2f}% vs expected {exp:.1f}%  ·  "
                  f"{n_out} of {len(summary)} dates outside the expected range",
                  loc="left", fontsize=11)
    ax1.legend(handles=[
        Line2D([], [], color=BLUE, lw=2, marker="o", label="Breach % that date"),
        Patch(color=BAND, label="95% range if model is calibrated"),
        Line2D([], [], color=INK, ls="--", label=f"Expected {exp:.1f}%"),
        Line2D([], [], color=RED, marker="^", ls="", ms=8, label="Too many breaches"),
        Line2D([], [], color=GREEN, marker="v", ls="", ms=8, label="Too few breaches")],
        frameon=False, fontsize=8, ncol=5, loc="upper left", bbox_to_anchor=(0, 1.0))

    # --- bottom: cumulative breaches vs expected
    p = exp / 100
    cum_n = summary.records.cumsum().to_numpy()
    cum_k = summary.breaches.cumsum().to_numpy()
    lo, hi = band(cum_n, p)
    ax2.fill_between(x, lo, hi, color=BAND, lw=0, zorder=0)
    ax2.plot(x, cum_n * p, color=INK, ls="--", lw=1.2, zorder=1)
    ax2.plot(x, cum_k, color=BLUE, lw=2, zorder=3)
    ax2.annotate(f"{cum_k[-1]:,} actual", (np.asarray(x)[-1], cum_k[-1]),
                 xytext=(6, 0), textcoords="offset points", va="center", fontsize=8, color=INK)
    ax2.annotate(f"{cum_n[-1]*p:,.0f} expected", (np.asarray(x)[-1], cum_n[-1] * p),
                 xytext=(6, -10 if cum_k[-1] > cum_n[-1]*p else 10),
                 textcoords="offset points", va="center", fontsize=8, color=INK2)
    ax2.set_ylabel("Cumulative breaches")
    ax2.set_title("Running total of breaches vs expected (grey: 95% range)",
                  loc="left", fontsize=10)
    ax2.yaxis.grid(True, color=GRID); ax2.set_axisbelow(True)

    if is_date:
        ax2.xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%Y"))
    else:
        step = max(1, len(summary) // 13)
        ax2.set_xticks(x[::step], summary.label[::step], rotation=45, ha="right")
    fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)


def plot_heatmap(ranks, summary, pct, out, n_bins=20):
    edges = np.linspace(0, 100, n_bins + 1)
    ratio = np.array([np.histogram(r, edges)[0] / (len(r) / n_bins) for r in ranks]).T
    lr = np.log2(np.clip(ratio, 0.25, 4))           # 0 = as expected

    fig, ax = plt.subplots(figsize=(12, 5.2))
    im = ax.imshow(lr, origin="lower", aspect="auto", cmap=DIVERGING,
                   norm=TwoSlopeNorm(0, -2, 2), extent=(-0.5, len(ranks) - 0.5, 0, 100),
                   interpolation="nearest")
    ax.axhline(pct, color=INK, lw=1, ls="--")
    ax.text(len(ranks) - 0.4, pct, f" {pct}th\n (breach\n above)", fontsize=8,
            color=INK, va="center", ha="left", clip_on=False)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Percentile of historical within its simulations")
    step = max(1, len(summary) // 13)
    idx = np.arange(0, len(summary), step)
    ax.set_xticks(idx, summary.label.iloc[idx], rotation=45, ha="right")
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.08)
    cb.set_ticks([-2, -1, 0, 1, 2], labels=["¼× or less", "½×", "as expected",
                                            "2×", "4× or more"])
    cb.set_label("Records in bin vs a calibrated model", color=INK2)
    cb.outline.set_visible(False)
    ax.set_title("Where historical values fall within their simulations, by COB date\n"
                 "Red = more records than expected in that percentile band · blue = fewer · "
                 "a calibrated model is grey throughout", loc="left", fontsize=11)
    fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)


# ---- main ------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--hist-col", default=None,
                    help="Historical column name or 0-based index (default: first column)")
    ap.add_argument("--sim-cols", default=None,
                    help="Slice of simulation columns, e.g. 1:1001 (default: all other numeric columns)")
    ap.add_argument("--id-cols", nargs="*", default=[],
                    help="Non-simulation columns to ignore (IDs, dates)")
    ap.add_argument("--date-format", default=None,
                    help="Date format in file names if not YYYYMMDD / YYYY-MM-DD, e.g. %%d%%m%%Y")
    ap.add_argument("--pct", type=float, default=97.7, help="Percentile threshold")
    ap.add_argument("--out", type=Path, default=Path("breach_output"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    files = sorted(args.files, key=lambda f: (cob_date(f, args.date_format) or pd.Timestamp.max, f.name))
    p = (100 - args.pct) / 100
    rows, ranks, details = [], [], []
    for f in files:
        d = cob_date(f, args.date_format)
        df = read_any(f)
        hist_col, sim_cols = split_columns(df, args.hist_col, args.sim_cols, args.id_cols)
        hist, breach, thr, rank = analyse(df, hist_col, sim_cols, args.pct)
        n, k = len(breach), int(breach.sum())
        lo, hi = band(n, p)
        st = status_of(k, lo, hi)
        label = d.strftime("%Y-%m-%d") if d is not None else f.stem
        rows.append(dict(cob_date=d, label=label, file=f.name, records=n,
                         n_sims=len(sim_cols), breaches=k, breach_pct=100 * k / n,
                         expected_pct=100 * p, accept_lo_pct=100 * lo / n,
                         accept_hi_pct=100 * hi / n,
                         p_value=min(1.0, 2 * min(binom.cdf(k, n, p), binom.sf(k - 1, n, p))),
                         status=st))
        ranks.append(rank)
        details.append(pd.DataFrame({"cob_date": label, "historical": hist,
                                     "threshold": thr, "pct_rank": rank, "breach": breach}))
        print(f"{label}: {k:,}/{n:,} breaches ({100*k/n:.2f}%)  {st}")

    summary = pd.DataFrame(rows)
    summary.drop(columns="label").to_csv(args.out / "breach_summary.csv", index=False)
    pd.concat(details).to_csv(args.out / "breach_detail.csv", index=False)
    plot_over_time(summary, args.pct, args.out / "breach_over_time.png")
    plot_heatmap(ranks, summary, args.pct, args.out / "percentile_heatmap.png")
    print(f"\nSaved results to {args.out.resolve()}")


if __name__ == "__main__":
    main()
