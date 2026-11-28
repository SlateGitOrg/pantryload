"""Weekly scan data as a panel of aligned arrays, plus CSV loading."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .config import START

WEEKLY_COLUMNS = [
    "retailer",
    "sku",
    "week_start",
    "units",
    "shelf_price",
    "tpr_depth",
    "feature",
    "display",
]


@dataclass
class Panel:
    """Arrays of shape (series, week). Series are ordered by (retailer, sku)."""

    series: list[tuple[str, str]]
    skus: pd.DataFrame  # indexed by sku id: flavour, size, retail_price, list_price, unit_cost
    units: np.ndarray
    depth: np.ndarray
    feature: np.ndarray
    display: np.ndarray
    siblings: list[list[int]] = field(init=False)

    def __post_init__(self) -> None:
        index = {key: i for i, key in enumerate(self.series)}
        flavour = self.skus["flavour"]
        self.siblings = []
        for retailer, sku in self.series:
            same = [
                index[(retailer, other)]
                for (r, other) in self.series
                if r == retailer and other != sku and flavour[other] == flavour[sku]
            ]
            self.siblings.append(sorted(same, key=lambda i: self.series[i][1]))

    @property
    def n_series(self) -> int:
        return len(self.series)

    @property
    def n_weeks(self) -> int:
        return self.units.shape[1]

    @property
    def promoted(self) -> np.ndarray:
        return self.depth > 0


@dataclass
class Dataset:
    panel: Panel
    skus: pd.DataFrame
    fees: pd.DataFrame
    truth: dict | None


def build_panel(weekly: pd.DataFrame, skus: pd.DataFrame) -> Panel:
    """Pivot the long weekly table into series x week arrays."""
    weekly = weekly.copy()
    days = (pd.to_datetime(weekly["week_start"]) - pd.Timestamp(START)).dt.days
    weekly["week"] = days // 7
    keys = sorted(set(zip(weekly["retailer"], weekly["sku"], strict=True)))
    n_weeks = int(weekly["week"].max()) + 1
    index = {key: i for i, key in enumerate(keys)}
    arrays = {
        c: np.zeros((len(keys), n_weeks)) for c in ("units", "tpr_depth", "feature", "display")
    }
    rows = np.array([index[k] for k in zip(weekly["retailer"], weekly["sku"], strict=True)])
    cols = weekly["week"].to_numpy()
    for column, arr in arrays.items():
        arr[rows, cols] = weekly[column].to_numpy(dtype=float)
    return Panel(
        series=keys,
        skus=skus.set_index("sku") if "sku" in skus.columns else skus,
        units=arrays["units"],
        depth=arrays["tpr_depth"],
        feature=arrays["feature"],
        display=arrays["display"],
    )


def load_dataset(directory: str | Path) -> Dataset:
    d = Path(directory)
    skus = pd.read_csv(d / "skus.csv")
    weekly = pd.read_csv(d / "weekly.csv")
    fees = pd.read_csv(d / "fees.csv")
    truth_path = d / "truth.json"
    truth = json.loads(truth_path.read_text()) if truth_path.exists() else None
    return Dataset(
        panel=build_panel(weekly, skus),
        skus=skus.set_index("sku"),
        fees=fees,
        truth=truth,
    )
