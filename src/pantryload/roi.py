"""Event economics: incremental gross profit, trade spend, ROI and the naive comparison."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import FUNDED_SHARE, PRE_WEEKS, week_start
from .data import Panel
from .decompose import Decomposition

BANDS = [
    (0.10, 0.20, "10-19%"),
    (0.20, 0.30, "20-29%"),
    (0.30, 0.40, "30-39%"),
    (0.40, 1.01, "40%+"),
]


def fee_arrays(panel: Panel, fees: pd.DataFrame) -> np.ndarray:
    """(series, week) array of feature plus display fees."""
    out = np.zeros((panel.n_series, panel.n_weeks))
    index = {key: i for i, key in enumerate(panel.series)}
    weeks = (pd.to_datetime(fees["week_start"]) - pd.Timestamp(week_start(0))).dt.days // 7
    for r, s, w, ff, fd in zip(
        fees["retailer"], fees["sku"], weeks, fees["feature_fee"], fees["display_fee"], strict=True
    ):
        out[index[(r, s)], int(w)] += float(ff) + float(fd)
    return out


def naive_baseline(panel: Panel, events: pd.DataFrame) -> np.ndarray:
    """Pre-period method: mean units of the PRE_WEEKS weeks before the event, times its length."""
    out = np.zeros(len(events))
    for k, e in enumerate(events.itertuples()):
        lo = max(0, e.start - PRE_WEEKS)
        pre = panel.units[e.series, lo : e.start]
        out[k] = (pre.mean() if len(pre) else panel.units[e.series, e.start]) * e.n_weeks
    return out


def promoted_units(panel: Panel, events: pd.DataFrame, units: np.ndarray) -> np.ndarray:
    return np.array([units[e.series, e.start : e.end + 1].sum() for e in events.itertuples()])


def economics(
    panel: Panel,
    events: pd.DataFrame,
    lift: np.ndarray,
    units: np.ndarray,
    fees: pd.DataFrame,
) -> pd.DataFrame:
    """Profit and ROI of each event for a given incremental-unit estimate ``lift``.

    ``units`` supplies the units sold in promoted weeks that the funded allowance is paid on.
    """
    sku = panel.skus
    fee_week = fee_arrays(panel, fees)
    rows = []
    for k, e in enumerate(events.itertuples()):
        weeks = slice(e.start, e.end + 1)
        price = float(sku.loc[e.sku, "retail_price"])
        margin = float(sku.loc[e.sku, "list_price"] - sku.loc[e.sku, "unit_cost"])
        allowance = (
            FUNDED_SHARE
            * price
            * float(np.sum(panel.depth[e.series, weeks] * units[e.series, weeks]))
        )
        fee = float(fee_week[e.series, weeks].sum())
        profit = lift[k] * margin - allowance - fee
        spend = allowance + fee
        rows.append(
            {
                "event_id": e.event_id,
                "allowance": allowance,
                "fees": fee,
                "profit": profit,
                "roi": profit / spend if spend > 0 else 0.0,
            }
        )
    return pd.DataFrame(rows)


def analyse(
    panel: Panel,
    events: pd.DataFrame,
    decomp: Decomposition,
    fees: pd.DataFrame,
) -> pd.DataFrame:
    """One row per event: model components, model ROI and naive ROI."""
    comp = decomp.components.copy()
    model = economics(panel, events, comp["net"].to_numpy(), panel.units, fees)
    n_base = naive_baseline(panel, events)
    naive_lift = promoted_units(panel, events, panel.units) - n_base
    naive = economics(panel, events, naive_lift, panel.units, fees)
    out = events[
        ["event_id", "retailer", "sku", "start", "start_date", "n_weeks", "depth", "overlap"]
    ].copy()
    out = out.merge(comp, on="event_id")
    out["allowance"] = model["allowance"].to_numpy()
    out["fees"] = model["fees"].to_numpy()
    out["profit"] = model["profit"].to_numpy()
    out["roi"] = model["roi"].to_numpy()
    out["naive_baseline"] = n_base
    out["naive_lift"] = naive_lift
    out["naive_profit"] = naive["profit"].to_numpy()
    out["naive_roi"] = naive["roi"].to_numpy()
    return out


def rank(table: pd.DataFrame, key: str = "roi") -> pd.DataFrame:
    """Non-overlap events by ROI descending, ties broken by event id."""
    keep = table[~table["overlap"]]
    return keep.sort_values([key, "event_id"], ascending=[False, True], kind="stable").reset_index(
        drop=True
    )


def band_label(depth: float) -> str:
    for lo, hi, label in BANDS:
        if lo - 1e-9 <= depth < hi - 1e-9:
            return label
    return BANDS[-1][2] if depth >= BANDS[-1][0] else BANDS[0][2]


def band_summary(table: pd.DataFrame) -> pd.DataFrame:
    """Naive vs model by depth band, over non-overlap events."""
    keep = table[~table["overlap"]].copy()
    keep["band"] = [band_label(d) for d in keep["depth"]]
    rows = []
    for _, _, label in BANDS:
        g = keep[keep["band"] == label]
        if g.empty:
            continue
        rows.append(
            {
                "band": label,
                "events": len(g),
                "naive_lift": g["naive_lift"].sum(),
                "net_lift": g["net"].sum(),
                "naive_roi": g["naive_profit"].sum() / (g["allowance"] + g["fees"]).sum(),
                "model_roi": g["profit"].sum() / (g["allowance"] + g["fees"]).sum(),
                "naive_profitable": int((g["naive_profit"] > 0).sum()),
                "model_profitable": int((g["profit"] > 0).sum()),
            }
        )
    return pd.DataFrame(rows)
