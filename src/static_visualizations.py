"""
HomeScope - Static Visualizations
=================================

Builds four publication-style figures from the cleaned King County sales data
(data/clean/kc_house_clean.csv) and saves them to figures/:

  1. price_distribution.png    - how sale prices are spread out (log axis)
  2. price_by_region.png       - price ranges in each King County region
  3. price_vs_living_area.png  - how price grows with living area
  4. median_price_by_zip.png   - median price for every ZIP code, grouped by region

See reports/static_visualizations.md for what each figure shows and why it
was chosen.

Run from the repository root (after src/clean_data.py):
    python src/static_visualizations.py
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
CLEAN_PATH = ROOT / "data" / "clean" / "kc_house_clean.csv"
FIGS = ROOT / "figures"

REGION_ORDER = ["Eastside", "Seattle", "North King", "Rural / East County", "South King"]
# same color-blind-safe (Okabe-Ito) colors as the dashboard, so a region looks
# the same everywhere in the project
REGION_COLORS = dict(zip(REGION_ORDER, ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00"]))
INK, MUTED, GRID = "#222222", "#666666", "#E5E5E5"
SEQ_BLUE = "#0072B2"

plt.rcParams.update({
    "text.usetex": False, "text.parse_math": False,  # treat "$" as a literal dollar sign
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.labelcolor": INK, "axes.edgecolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 100, "savefig.dpi": 150, "savefig.bbox": "tight",
})


# ----------------------------------------------------------------- helpers --
def load() -> pd.DataFrame:
    return pd.read_csv(CLEAN_PATH, dtype={"zipcode": str, "id": str})


def dollars(x: float, _pos=None) -> str:
    """$300K / $1.2M style tick labels."""
    if x >= 1e6:
        return f"${x / 1e6:.1f}M".replace(".0M", "M")
    return f"${x / 1e3:.0f}K"


def log_price_axis(axis, ticks=(100e3, 200e3, 300e3, 500e3, 1e6, 2e6, 4e6, 8e6)) -> None:
    axis.set_major_locator(mticker.FixedLocator(ticks))
    axis.set_major_formatter(mticker.FuncFormatter(dollars))
    axis.set_minor_locator(mticker.NullLocator())


def caption(ax, text: str, width: int = 120) -> None:
    """Small grey note under the x-axis label, anchored to the axes."""
    ax.annotate(textwrap.fill(text, width), xy=(0, 0), xycoords="axes fraction",
                xytext=(0, -42), textcoords="offset points", ha="left", va="top",
                fontsize=8, color=MUTED)


def save(fig, name: str) -> Path:
    path = FIGS / name
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


# ----------------------------------------------------------------- figures --
def price_distribution(df: pd.DataFrame) -> Path:
    """Histogram of sale price on a log axis with the median and mean marked."""
    price = df["price"]
    med, mean = price.median(), price.mean()
    p05, p95 = price.quantile([0.05, 0.95])

    fig, ax = plt.subplots(figsize=(9, 4.2))
    bins = np.logspace(np.log10(price.min()), np.log10(price.max()), 70)
    ax.hist(price, bins=bins, color=SEQ_BLUE, edgecolor="white", linewidth=0.6)
    ax.set_xscale("log")
    log_price_axis(ax.xaxis)
    ax.axvspan(p05, p95, color=GRID, alpha=0.5, zorder=0)
    ymax = ax.get_ylim()[1]
    for x, label, ls in [(med, f"Median {dollars(med)}", "-"), (mean, f"Mean {dollars(mean)}", "--")]:
        ax.axvline(x, color=INK, lw=1.2, ls=ls)
        ax.text(x * 1.03, ymax * (0.95 if ls == "-" else 0.85), label, fontsize=9, va="top")
    ax.text(p05 * 1.03, ymax * 0.99, "middle 90% of sales", fontsize=8, color=MUTED, va="top")
    ax.set(title=f"90% of King County homes sold for {dollars(p05)}-{dollars(p95)}, "
                 "with a long tail of expensive homes",
           xlabel="Sale price (log scale)", ylabel="Number of homes")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    caption(ax, f"{len(df):,} sales, May 2014 - May 2015. The mean is pulled above the median "
                 "by a small number of very expensive homes, so the analysis uses medians and log(price).")
    return save(fig, "price_distribution.png")


def price_by_region(df: pd.DataFrame) -> Path:
    """Horizontal box plots of price per region, ordered by median price."""
    order = df.groupby("region")["price"].median().reindex(REGION_ORDER).sort_values().index
    data = [df.loc[df["region"] == r, "price"] for r in order]

    fig, ax = plt.subplots(figsize=(9, 4.4))
    bp = ax.boxplot(data, vert=False, widths=0.6, patch_artist=True, whis=(5, 95),
                    showfliers=False, medianprops=dict(color=INK, lw=1.6),
                    whiskerprops=dict(color=MUTED), capprops=dict(color=MUTED))
    for patch, r in zip(bp["boxes"], order):
        patch.set(facecolor=REGION_COLORS[r], alpha=0.85, edgecolor="white", linewidth=2)
    ax.set_xscale("log")
    log_price_axis(ax.xaxis, ticks=(100e3, 200e3, 300e3, 500e3, 1e6, 2e6))
    ax.set_yticks(range(1, len(order) + 1), [f"{r}\n(n = {len(d):,})" for r, d in zip(order, data)],
                  color=INK)
    for i, d in enumerate(data, start=1):
        ax.text(d.quantile(0.95) * 1.06, i, f"median {dollars(d.median())}", va="center", fontsize=9)
    ax.set_xlim(right=ax.get_xlim()[1] * 1.6)
    ax.set(title="Eastside homes sold for about twice as much as South King homes",
           xlabel="Sale price (log scale)")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    caption(ax, "Boxes show the middle 50% of sales, the dark line is the median and whiskers span "
                 "the 5th-95th percentile. Region is the USPS city of each ZIP code grouped into five areas.")
    return save(fig, "price_by_region.png")


def price_vs_living_area(df: pd.DataFrame) -> Path:
    """Hexbin density of price vs living area (log-log) with a fitted trend line."""
    x, y = df["sqft_living"], df["price"]
    slope, intercept = np.polyfit(np.log(x), np.log(y), 1)
    r = np.corrcoef(np.log(x), np.log(y))[0, 1]

    fig, ax = plt.subplots(figsize=(8, 5.4))
    hb = ax.hexbin(x, y, xscale="log", yscale="log", gridsize=55, mincnt=1, bins="log",
                   cmap="Blues", linewidths=0.2, edgecolors="white")
    xs = np.logspace(np.log10(x.quantile(0.005)), np.log10(x.quantile(0.995)), 50)
    ax.plot(xs, np.exp(intercept) * xs ** slope, color=INK, lw=2)
    ax.annotate(f"trend: +10% size\n≈ +{(1.1 ** slope - 1) * 100:.0f}% price",
                xy=(xs[-1], np.exp(intercept) * xs[-1] ** slope), xytext=(12, -28),
                textcoords="offset points", ha="left", va="top", fontsize=9,
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    log_price_axis(ax.yaxis)
    ax.xaxis.set_major_locator(mticker.FixedLocator([500, 1000, 2000, 4000, 8000]))
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.xaxis.set_minor_locator(mticker.NullLocator())
    cb = fig.colorbar(hb, ax=ax, pad=0.02)
    cb.set_label("Homes per hexagon (log scale)", color=MUTED)
    cb.ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    cb.outline.set_visible(False)
    ax.set(title="Bigger homes sell for more, but price grows slower than size",
           xlabel="Living area (sq ft, log scale)", ylabel="Sale price (log scale)")
    caption(ax, f"Each hexagon counts the homes in that size/price range (darker = more homes). "
                 f"Line is a log-log least-squares fit (r = {r:.2f}); the wide vertical spread at any "
                 "size shows that location and quality matter too.")
    return save(fig, "price_vs_living_area.png")


def median_price_by_zip(df: pd.DataFrame) -> Path:
    """Sorted bar chart of median price for every ZIP, colored by region."""
    z = (df.groupby(["zipcode", "city", "region"])["price"]
           .agg(median="median", n="size").reset_index()
           .sort_values("median"))
    county_median = df["price"].median()

    fig, ax = plt.subplots(figsize=(8.5, 14))
    ypos = np.arange(len(z))
    ax.barh(ypos, z["median"], height=0.72, color=z["region"].map(REGION_COLORS),
            edgecolor="white", linewidth=0.5)
    ax.set_yticks(ypos, [f"{zc}  {c}" for zc, c in zip(z["zipcode"], z["city"])], fontsize=7.5,
                  color=INK)
    ax.set_ylim(-0.7, len(z) - 0.3)
    ax.axvline(county_median, color=INK, lw=1, ls="--")
    ax.text(county_median * 1.02, 1, f"county median\n{dollars(county_median)}", fontsize=8.5,
            va="bottom")
    for i, (m, n) in enumerate(zip(z["median"], z["n"])):
        if i >= len(z) - 5 or i < 5:  # label only the extremes
            ax.text(m + 15e3, i, dollars(m), va="center", fontsize=7.5, color=INK)
    ax.xaxis.set_major_locator(mticker.MultipleLocator(500e3))
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: "$0" if v == 0 else dollars(v)))
    ax.set_xlim(0, z["median"].max() * 1.12)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(handles=[Patch(color=REGION_COLORS[r], label=r) for r in REGION_ORDER],
              title="Region", loc="lower right", frameon=False, fontsize=8.5, title_fontsize=9)
    lo, hi = z.iloc[0], z.iloc[-1]
    ax.set_title(f"Median price ranges {hi['median'] / lo['median']:.0f}x across King County ZIP codes",
                 pad=10)
    ax.set_xlabel("Median sale price")
    small = z.loc[z["n"].idxmin()]
    caption(ax, width=95, text=f"All {len(z)} ZIP codes, sorted by median sale price (May 2014 - May 2015). "
                 f"The smallest sample is {small['zipcode']} {small['city']} ({small['n']} sales), "
                 "so its median is less certain than the rest.")
    return save(fig, "median_price_by_zip.png")


def main() -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    df = load()
    for build in (price_distribution, price_by_region, price_vs_living_area, median_price_by_zip):
        print(f"Figure -> {build(df).relative_to(ROOT)}")


if __name__ == "__main__":
    main()
