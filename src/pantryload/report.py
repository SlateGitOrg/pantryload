"""Markdown report and the dip-profile chart."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .decompose import Decomposition  # noqa: E402
from .model import FitResult  # noqa: E402
from .render import (  # noqa: E402
    fmt_int,
    fmt_pct,
    fmt_roi,
    fmt_str,
    markdown_table,
)
from .roi import band_summary, rank  # noqa: E402
from .score import score  # noqa: E402

RANK_COLUMNS = [
    ("Rank", "rank", fmt_int),
    ("Event", "event_id", fmt_str),
    ("Retailer", "retailer", fmt_str),
    ("SKU", "sku", fmt_str),
    ("Depth", "depth", fmt_pct),
    ("Net lift", "net", fmt_int),
    ("ROI", "roi", fmt_roi),
    ("Naive ROI", "naive_roi", fmt_roi),
]
EVENT_COLUMNS = [
    ("Event", "event_id", fmt_str),
    ("Retailer", "retailer", fmt_str),
    ("SKU", "sku", fmt_str),
    ("Start", "start_date", fmt_str),
    ("Wks", "n_weeks", fmt_int),
    ("Depth", "depth", fmt_pct),
    ("Baseline", "baseline", fmt_int),
    ("Gross", "gross", fmt_int),
    ("Dip", "dip", fmt_int),
    ("Cannib.", "cannibalisation", fmt_int),
    ("Net", "net", fmt_int),
    ("ROI", "roi", fmt_roi),
    ("Naive ROI", "naive_roi", fmt_roi),
    ("Overlap", "flag", fmt_str),
]
BAND_COLUMNS = [
    ("Depth band", "band", fmt_str),
    ("Events", "events", fmt_int),
    ("Naive lift", "naive_lift", fmt_int),
    ("Net lift", "net_lift", fmt_int),
    ("Naive ROI", "naive_roi", fmt_roi),
    ("Model ROI", "model_roi", fmt_roi),
    ("Naive profitable", "naive_profitable", fmt_int),
    ("Model profitable", "model_profitable", fmt_int),
]


def dip_profile(
    table: pd.DataFrame, events: pd.DataFrame, decomp: Decomposition, lo: int = -4, hi: int = 4
) -> pd.DataFrame:
    """Mean fitted-over-baseline multiplier by week relative to event start, by event length."""
    ratio = decomp.fitted_units / decomp.baseline_units
    keep = set(table.loc[~table["overlap"], "event_id"])
    rows = []
    for n_weeks in (1, 2):
        sel = events[(events["n_weeks"] == n_weeks) & events["event_id"].isin(keep)]
        for k in range(lo, hi + 1):
            vals = [
                ratio[e.series, e.start + k]
                for e in sel.itertuples()
                if 0 <= e.start + k < ratio.shape[1]
            ]
            rows.append({"n_weeks": n_weeks, "week": k, "multiplier": float(np.mean(vals))})
    return pd.DataFrame(rows)


def plot_dip_profile(profile: pd.DataFrame, path: str | Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for ax, zoom in zip(axes, (False, True), strict=True):
        for n_weeks, style in ((1, "o-"), (2, "s--")):
            g = profile[profile["n_weeks"] == n_weeks]
            ax.plot(g["week"], g["multiplier"], style, label=f"{n_weeks}-week events")
        ax.axhline(1.0, color="grey", linewidth=0.8)
        ax.set_xlabel("weeks since event start")
        ax.set_ylabel("fitted units / baseline")
        if zoom:
            ax.set_ylim(0.75, 1.1)
            ax.set_title("zoom on the dip")
        else:
            ax.set_title("average fitted multiplier")
        ax.legend()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _pooled_block(fit: FitResult, truth: dict | None) -> str:
    true = {
        "lag1": "lag1",
        "lag2": "lag2",
        "cross": "cross",
        "feature": "feature",
        "display": "display",
    }
    lines = ["| Term | Estimate | 95% CI | True |", "| :-- | --: | :-- | --: |"]
    for term in ("lag1", "lag2", "cross", "feature", "display"):
        p = fit.pooled(term)
        t = f"{truth['params'][true[term]]:.2f}" if truth else "n/a"
        lines.append(f"| {term} | {p.estimate:.3f} | [{p.lo:.3f}, {p.hi:.3f}] | {t} |")
    return "\n".join(lines)


def build_report(
    fit: FitResult,
    events: pd.DataFrame,
    table: pd.DataFrame,
    decomp: Decomposition,
    truth: dict | None = None,
) -> str:
    ranked = rank(table)
    ranked.insert(0, "rank", np.arange(1, len(ranked) + 1))
    shown = table.copy()
    shown["flag"] = np.where(shown["overlap"], "overlap", "")
    bands = band_summary(table)
    out = [
        "# Trade-promotion post-event report",
        "",
        f"{len(table)} events in {fit.panel.n_series} retailer-SKU series over "
        f"{fit.panel.n_weeks} weeks; {int(table['overlap'].sum())} marked `overlap` and left out "
        f"of the ranking and the band summary. Seasonality terms: "
        f"{'on' if fit.seasonality else 'off'}. Components are in units; the closure check "
        f"(baseline plus credited components against fitted units) is within "
        f"{decomp.closure_error():.1e} units in every series-week.",
        "",
        "## Pooled coefficients",
        "",
        _pooled_block(fit, truth),
        "",
        "## Naive vs model by depth band",
        "",
        markdown_table(bands, BAND_COLUMNS),
        "",
        "## ROI ranking",
        "",
        markdown_table(ranked, RANK_COLUMNS),
        "",
        "## Events",
        "",
        markdown_table(shown, EVENT_COLUMNS),
        "",
        "## Dip profile",
        "",
        "![dip profile](dip_profile.png)",
    ]
    if truth is not None:
        s = score(table, events, truth)
        out += [
            "",
            "## Scored against the simulator",
            "",
            f"- Net lift: correlation {s['net_correlation']:.3f} with the true net lift; total "
            f"{s['net_total_ratio'] * 100:.1f}% of the true total.",
            f"- The naive total lift is {s['naive_total_ratio']:.2f}x the true total net lift.",
            f"- ROI sign wrong on {s['model_sign_errors']} events for the model and "
            f"{s['naive_sign_errors']} for the naive method ({s['events']} events).",
            f"- {s['profitable_share'] * 100:.0f}% of events are profitable in truth.",
        ]
    return "\n".join(out) + "\n"


def write_report(
    out_dir: str | Path,
    fit: FitResult,
    events: pd.DataFrame,
    table: pd.DataFrame,
    decomp: Decomposition,
    truth: dict | None = None,
) -> tuple[Path, Path]:
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    md = d / "report.md"
    png = d / "dip_profile.png"
    md.write_text(build_report(fit, events, table, decomp, truth))
    plot_dip_profile(dip_profile(table, events, decomp), png)
    return md, png
