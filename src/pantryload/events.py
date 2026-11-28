"""Promotion events: runs of consecutive promoted weeks in one retailer-SKU series."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import POST_WINDOW, week_start
from .data import Panel

EVENT_COLUMNS = [
    "event_id",
    "retailer",
    "sku",
    "series",
    "start",
    "end",
    "n_weeks",
    "start_date",
    "depth",
    "feature_weeks",
    "display_weeks",
    "overlap",
]


def derive_events(panel: Panel) -> pd.DataFrame:
    """Events ordered by (start week, retailer, sku); ids are E001, E002, ...

    The post window is the POST_WINDOW weeks after the last promoted week. An event is marked
    ``overlap`` when a same-flavour sibling at the same retailer is promoted in any week from the
    event's first promoted week to the end of its post window.
    """
    rows = []
    n_weeks = panel.n_weeks
    for i, (retailer, sku) in enumerate(panel.series):
        promoted = panel.promoted[i]
        t = 0
        while t < n_weeks:
            if not promoted[t]:
                t += 1
                continue
            end = t
            while end + 1 < n_weeks and promoted[end + 1]:
                end += 1
            weeks = slice(t, end + 1)
            window = slice(t, min(end + POST_WINDOW, n_weeks - 1) + 1)
            clash = any(panel.promoted[j][window].any() for j in panel.siblings[i])
            rows.append(
                {
                    "retailer": retailer,
                    "sku": sku,
                    "series": i,
                    "start": t,
                    "end": end,
                    "n_weeks": end - t + 1,
                    "start_date": week_start(t).isoformat(),
                    "depth": float(np.mean(panel.depth[i][weeks])),
                    "feature_weeks": int(panel.feature[i][weeks].sum()),
                    "display_weeks": int(panel.display[i][weeks].sum()),
                    "overlap": bool(clash),
                }
            )
            t = end + 1
    frame = pd.DataFrame(rows).sort_values(["start", "retailer", "sku"], kind="stable")
    frame = frame.reset_index(drop=True)
    frame.insert(0, "event_id", [f"E{k + 1:03d}" for k in range(len(frame))])
    return frame[EVENT_COLUMNS]


def event_index(panel: Panel, events: pd.DataFrame) -> np.ndarray:
    """(series, week) array holding the event number (row of ``events``) or -1."""
    out = np.full((panel.n_series, panel.n_weeks), -1, dtype=int)
    for k, row in enumerate(events.itertuples()):
        out[row.series, row.start : row.end + 1] = k
    return out
