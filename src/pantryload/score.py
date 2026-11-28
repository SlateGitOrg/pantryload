"""Score an analysis against the simulator's true per-event components."""

from __future__ import annotations

import numpy as np
import pandas as pd

CROWDED_GAP = 5  # prev end + 2 (last dip week) >= start - 4 (first pre-window week)
TRUTH_COLUMNS = ["baseline", "gross", "dip", "cannibalisation", "net", "profit", "roi"]


def truth_frame(truth: dict) -> pd.DataFrame:
    frame = pd.DataFrame(truth["events"])
    return frame[["event_id", *TRUTH_COLUMNS]].rename(
        columns={c: f"true_{c}" for c in TRUTH_COLUMNS}
    )


def with_truth(table: pd.DataFrame, truth: dict) -> pd.DataFrame:
    """The analysis table with the true components added as ``true_*`` columns."""
    return table.merge(truth_frame(truth), on="event_id", how="left")


def previous_event_gap(table: pd.DataFrame, events: pd.DataFrame) -> pd.Series:
    """Unpromoted weeks between each event and the previous event of the same series.

    The previous event's second post-window week falls inside the next event's four-week
    pre-window when this gap is at most ``CROWDED_GAP``.
    """
    gap = {}
    for _, g in events.sort_values("start").groupby("series"):
        ends = g["end"].shift(1)
        for eid, start, prev in zip(g["event_id"], g["start"], ends, strict=True):
            gap[eid] = np.nan if pd.isna(prev) else start - prev - 1
    return table["event_id"].map(gap)


def deep_no_display(table: pd.DataFrame, events: pd.DataFrame) -> pd.Series:
    """R2 family-size events at 35%+ depth with no displayed week."""
    flags = events.set_index("event_id")["display_weeks"]
    return (
        (table["retailer"] == "R2")
        & table["sku"].str.endswith("-F")
        & (table["depth"] >= 0.35 - 1e-9)
        & (table["event_id"].map(flags) == 0)
    )


def score(table: pd.DataFrame, events: pd.DataFrame, truth: dict) -> dict:
    t = with_truth(table, truth)
    keep = t[~t["overlap"]]
    gap = previous_event_gap(t, events)
    crowded = t[(gap <= CROWDED_GAP) & ~t["overlap"]]
    deep = t[deep_no_display(t, events)]
    return {
        "events": int(len(keep)),
        "net_correlation": float(np.corrcoef(keep["net"], keep["true_net"])[0, 1]),
        "net_total_ratio": float(keep["net"].sum() / keep["true_net"].sum()),
        "naive_total_ratio": float(keep["naive_lift"].sum() / keep["true_net"].sum()),
        "model_sign_errors": int(((keep["roi"] > 0) != (keep["true_roi"] > 0)).sum()),
        "naive_sign_errors": int(((keep["naive_roi"] > 0) != (keep["true_roi"] > 0)).sum()),
        "profitable_share": float((t["true_roi"] > 0).mean()),
        "crowded_events": int(len(crowded)),
        "crowded_baseline_shortfall": float(
            (crowded["naive_baseline"] / crowded["true_baseline"]).mean() - 1.0
        ),
        "deep_events": int(len(deep)),
        "deep_all_negative": bool(
            len(deep) > 0 and (deep["true_roi"] < 0).all() and (deep["roi"] < 0).all()
        ),
        "deep_naive_above_model": bool(len(deep) > 0 and (deep["naive_roi"] > deep["roi"]).all()),
    }
