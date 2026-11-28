"""Seeded simulator of weekly scan data with a known true promotion model.

True model, per retailer-SKU series and week ``t`` (``x = log(1 - depth)``)::

    log units = level + trend + season(flavour) + holidays
                + own * x_t + 0.20 feature + 0.30 display
                + 0.9 * x_{t-1} + 0.4 * x_{t-2}          (pantry-loading dip)
                + 0.5 * sum of siblings' x_t              (cannibalisation)
                + N(0, 0.06)

Retailer R3 puts about 70% of its promotions into the eight highest-seasonal weeks of each year,
and the prices, costs and fees are set so that a minority of events earn money.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import (
    N_WEEKS,
    PERIOD,
    POST_WINDOW,
    RETAILERS,
    all_holiday_weeks,
    holiday_weeks,
    week_start,
)
from .data import Panel
from .decompose import decompose
from .events import derive_events
from .roi import economics

NOISE_SD = 0.06
FEATURE_EFFECT = 0.20
DISPLAY_EFFECT = 0.30
LAG_EFFECTS = (0.9, 0.4)
CROSS_EFFECT = 0.5
SEASON_AMPLITUDE = 0.15
MIN_SERIES_GAP = 4  # unpromoted weeks between events of one series
MIN_SIBLING_GAP = 2  # unpromoted weeks between events of same-flavour siblings
N_PLANTED_OVERLAPS = 4
R3_PEAK_SHARE = 0.70
R3_TWO_WEEK_SHARE = 0.35
R3_SHOULDER_MIN_SEASON = 0.06
PEAK_WEEKS_PER_YEAR = 8
DEPTHS = np.array([0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45])
DEPTH_WEIGHTS = np.array([3, 2, 2, 1, 1, 2, 2, 3], dtype=float)
R3_DEPTH_WEIGHTS = np.array([1, 3, 3, 3, 2, 1, 0, 0], dtype=float)  # peak weeks need less

# id, flavour, size, retail price, list price, unit cost, typical weekly units, own elasticity
SKU_ROWS = [
    ("BBQ-F", "Smoky BBQ", "family", 5.99, 4.49, 1.85, 900, -2.15),
    ("BBQ-M", "Smoky BBQ", "multipack", 10.99, 8.24, 5.60, 1000, -2.60),
    ("BBQ-S", "Smoky BBQ", "single", 2.99, 2.24, 0.60, 1200, -2.95),
    ("SALT-F", "Sea Salt", "family", 5.99, 4.49, 1.85, 950, -2.25),
    ("SALT-M", "Sea Salt", "multipack", 10.99, 8.24, 5.60, 1050, -2.65),
    ("SALT-S", "Sea Salt", "single", 2.99, 2.24, 0.60, 1250, -3.00),
]
RETAILER_SCALE = {"R1": 1.0, "R2": 0.8, "R3": 1.3}
RETAILER_ELASTICITY_SHIFT = {"R1": 0.0, "R2": 0.0, "R3": 0.30}
RETAILER_FEES = {"R1": (455.0, 280.0), "R2": (315.0, 175.0), "R3": (105.0, 70.0)}
SEASON_PEAK = {  # week of a seasonal high point, by SKU; the wave repeats every PERIOD / 3 weeks
    "SALT-S": 2,
    "BBQ-S": 5,
    "SALT-M": 8,
    "BBQ-M": 11,
    "SALT-F": 14,
    "BBQ-F": 17,
}
HOLIDAY_EFFECT = {  # log-unit spike per holiday by pack size
    "single": (0.08, 0.10, 0.10, 0.06),
    "multipack": (0.12, 0.12, 0.14, 0.10),
    "family": (0.30, 0.14, 0.16, 0.12),
}


@dataclass
class Simulation:
    skus: pd.DataFrame
    retailers: pd.DataFrame
    weekly: pd.DataFrame
    fees: pd.DataFrame
    truth: dict


def season_curve(sku: str) -> np.ndarray:
    """Log seasonal effect of a SKU: three equal highs a year, peak magnitude SEASON_AMPLITUDE."""
    t = np.arange(N_WEEKS) - SEASON_PEAK[sku]
    return SEASON_AMPLITUDE * np.cos(3.0 * 2.0 * np.pi * t / PERIOD)


def peak_weeks(sku: str) -> list[int]:
    """The PEAK_WEEKS_PER_YEAR highest-seasonal weeks of each 52-week year, ascending."""
    curve = season_curve(sku)
    out: list[int] = []
    for year in range(N_WEEKS // 52):
        block = range(year * 52, year * 52 + 52)
        order = sorted(block, key=lambda w: (-curve[w], w))
        out += sorted(int(w) for w in order[:PEAK_WEEKS_PER_YEAR])
    return out


class _Schedule:
    """Event placement with the spacing rules between series and between siblings."""

    def __init__(self, keys: list[tuple[str, str]], flavour_of: dict[str, str]):
        self.keys = keys
        self.index = {k: i for i, k in enumerate(keys)}
        self.events: list[list[tuple[int, int]]] = [[] for _ in keys]
        self.sibs = [
            [
                self.index[(r, o)]
                for (r2, o) in keys
                if r2 == r and o != s and flavour_of[o] == flavour_of[s]
            ]
            for (r, s) in keys
        ]
        self.blocked = all_holiday_weeks()

    def fits(self, i: int, p: int, q: int, ignore: tuple[int, int, int] | None = None) -> bool:
        if (
            p < 4
            or q > N_WEEKS - 1 - POST_WINDOW
            or any(w in self.blocked for w in range(p, q + 1))
        ):
            return False
        if any(
            not (p >= b + MIN_SERIES_GAP + 1 or a >= q + MIN_SERIES_GAP + 1)
            for a, b in self.events[i]
        ):
            return False
        for j in self.sibs[i]:
            for a, b in self.events[j]:
                if ignore == (j, a, b):
                    continue
                if not (p >= b + MIN_SIBLING_GAP + 1 or a >= q + MIN_SIBLING_GAP + 1):
                    return False
        return True

    def add(self, i: int, p: int, q: int) -> None:
        self.events[i].append((p, q))
        self.events[i].sort()


def _group_indices(sched: _Schedule, retailer: str, flavour_of: dict[str, str], flavour: str):
    return [sched.index[k] for k in sched.keys if k[0] == retailer and flavour_of[k[1]] == flavour]


def _schedule_sequential(sched: _Schedule, group: list[int], rng: np.random.Generator) -> None:
    """Walk along the timeline, one promotion at a time, for one retailer and flavour."""
    t = int(rng.integers(4, 8))
    last = None
    extras, extra_p = [0, 1, 2, 3], [0.25, 0.25, 0.25, 0.25]
    while t <= N_WEEKS - 1 - POST_WINDOW:
        q = t + int(rng.random() < 0.5)
        ok = [i for i in group if sched.fits(i, t, q)]
        if not ok:
            t += 1
            continue
        i = last if last in ok and rng.random() < 0.35 else int(rng.choice(ok))
        sched.add(i, t, q)
        last = i
        t = q + MIN_SIBLING_GAP + 1 + int(rng.choice(extras, p=extra_p))


def _schedule_peaks(sched: _Schedule, i: int, sku: str, rng: np.random.Generator) -> None:
    """R3: one promotion per seasonal high, 70% inside the SKU's peak weeks, 30% on a shoulder.

    A shoulder is the stretch of up to three weeks next to a peak cluster that is still seasonally
    strong (at least R3_SHOULDER_MIN_SEASON), so R3 promotes in high season even off its peak.
    """
    peaks = peak_weeks(sku)
    peak_set = set(peaks)
    curve = season_curve(sku)
    clusters: list[list[int]] = []
    for w in peaks:
        if clusters and clusters[-1][-1] == w - 1:
            clusters[-1].append(w)
        else:
            clusters.append([w])
    for cluster in clusters:
        on_peak = rng.random() < R3_PEAK_SHARE
        if on_peak:
            allowed = set(cluster)
        else:
            around = [*range(cluster[0] - 3, cluster[0]), *range(cluster[-1] + 1, cluster[-1] + 4)]
            allowed = {
                w
                for w in around
                if 0 <= w < N_WEEKS and w not in peak_set and curve[w] >= R3_SHOULDER_MIN_SEASON
            }
        starts = sorted(allowed)
        for _ in range(10):
            if not starts:
                break
            p = starts[int(rng.integers(0, len(starts)))]
            q = p + int(rng.random() < R3_TWO_WEEK_SHARE and p + 1 in allowed)
            if sched.fits(i, p, q):
                sched.add(i, p, q)
                break


def _plant_overlaps(sched: _Schedule, rng: np.random.Generator) -> list[tuple[int, int, int]]:
    """Promote a sibling inside an earlier event's post window, N_PLANTED_OVERLAPS times."""
    planted: list[tuple[int, int, int]] = []
    used: set[tuple[int, int]] = set()
    candidates = [
        (i, a, b) for i, evs in enumerate(sched.events) if sched.keys[i][0] != "R3" for a, b in evs
    ]
    rng.shuffle(candidates)  # type: ignore[arg-type]
    for i, a, b in candidates:
        if len(planted) == N_PLANTED_OVERLAPS:
            break
        if (i, a) in used:
            continue
        for j in rng.permutation(sched.sibs[i]):
            j = int(j)
            offset = 1 + int(rng.integers(0, POST_WINDOW))
            p = b + offset
            q = p + int(rng.random() < 0.5)
            if (j, p) not in used and sched.fits(j, p, q, ignore=(i, a, b)):
                sched.add(j, p, q)
                used.update({(i, a), (j, p)})
                planted.append((i, a, b))
                break
    if len(planted) != N_PLANTED_OVERLAPS:
        raise RuntimeError("could not plant the overlap events")
    return planted


def _holiday_log(size: str) -> np.ndarray:
    out = np.zeros(N_WEEKS)
    weeks = holiday_weeks()
    for name, effect in zip(weeks, HOLIDAY_EFFECT[size], strict=True):
        out[weeks[name]] = effect
    return out


def simulate(seed: int = 13) -> Simulation:
    rng = np.random.default_rng(seed)
    skus = pd.DataFrame(
        SKU_ROWS,
        columns=[
            "sku",
            "flavour",
            "size",
            "retail_price",
            "list_price",
            "unit_cost",
            "base_units",
            "elasticity",
        ],
    )
    sku_info = skus.set_index("sku")
    flavour_of = sku_info["flavour"].to_dict()
    keys = sorted((r, s) for r in RETAILERS for s in skus["sku"])
    n = len(keys)
    sched = _Schedule(keys, flavour_of)
    for retailer in RETAILERS:
        if retailer == "R3":
            for i, (_, sku) in enumerate(keys):
                if keys[i][0] == "R3":
                    _schedule_peaks(sched, i, sku, rng)
            continue
        for flavour in sorted(set(flavour_of.values())):
            _schedule_sequential(sched, _group_indices(sched, retailer, flavour_of, flavour), rng)
    planted = _plant_overlaps(sched, rng)

    depth = np.zeros((n, N_WEEKS))
    feature = np.zeros((n, N_WEEKS))
    display = np.zeros((n, N_WEEKS))
    deep_counter = 0
    for i, (retailer, sku) in enumerate(keys):
        is_deep_series = retailer == "R2" and sku_info.loc[sku, "size"] == "family"
        weeks = [w for a, b in sched.events[i] for w in range(a, b + 1)]
        # feature and display on about half of the promoted weeks each, independently of each
        # other and of depth: a shuffled, balanced 2 x 2 assignment
        cells = rng.permutation(np.arange(len(weeks)) % 4)
        feature[i, weeks] = (cells % 2).astype(float)
        display[i, weeks] = (cells // 2).astype(float)
        for k, (a, b) in enumerate(sched.events[i]):
            w = R3_DEPTH_WEIGHTS if retailer == "R3" else DEPTH_WEIGHTS
            d = float(rng.choice(DEPTHS, p=w / w.sum()))
            if is_deep_series and k % 3 == 0:
                d = float(DEPTHS[5 + deep_counter % 3])
                display[i, a : b + 1] = 0.0
                deep_counter += 1
            depth[i, a : b + 1] = d

    # true parameters and noise-free log baseline
    t = np.arange(N_WEEKS)
    base_log = np.zeros((n, N_WEEKS))
    own = np.zeros(n)
    for i, (retailer, sku) in enumerate(keys):
        row = sku_info.loc[sku]
        scale = RETAILER_SCALE[retailer] * (0.85 if row["flavour"] == "Smoky BBQ" else 1.0)
        level = np.log(row["base_units"] * scale) + rng.normal(0, 0.05)
        trend = rng.uniform(-0.05, 0.08)
        own[i] = min(row["elasticity"] + RETAILER_ELASTICITY_SHIFT[retailer], -2.0)
        base_log[i] = level + trend * t / PERIOD + season_curve(sku) + _holiday_log(row["size"])
    panel_stub = Panel(keys, sku_info, np.ones((n, N_WEEKS)), depth, feature, display)
    cross_coefs = [
        {panel_stub.series[j][1]: CROSS_EFFECT for j in panel_stub.siblings[i]} for i in range(n)
    ]
    coefs = [
        {
            "own": own[i],
            "feature": FEATURE_EFFECT,
            "display": DISPLAY_EFFECT,
            "lag1": LAG_EFFECTS[0],
            "lag2": LAG_EFFECTS[1],
            "cross": cross_coefs[i],
        }
        for i in range(n)
    ]
    events = derive_events(panel_stub)
    true = decompose(panel_stub, events, base_log, np.ones(n), coefs)
    log_units = np.log(true.fitted_units) + rng.normal(0, NOISE_SD, size=(n, N_WEEKS))
    units = np.maximum(np.rint(np.exp(log_units)), 1.0)

    # tables
    weekly_rows, fee_rows = [], []
    for i, (retailer, sku) in enumerate(keys):
        price = float(sku_info.loc[sku, "retail_price"])
        ff, fd = RETAILER_FEES[retailer]
        for w in range(N_WEEKS):
            d = float(depth[i, w])
            weekly_rows.append(
                (
                    retailer,
                    sku,
                    week_start(w).isoformat(),
                    int(units[i, w]),
                    round(price * (1 - d), 2),
                    d,
                    int(feature[i, w]),
                    int(display[i, w]),
                )
            )
            if feature[i, w] or display[i, w]:
                fee_rows.append(
                    (
                        retailer,
                        sku,
                        week_start(w).isoformat(),
                        ff if feature[i, w] else 0.0,
                        fd if display[i, w] else 0.0,
                    )
                )
    weekly = pd.DataFrame(
        weekly_rows,
        columns=[
            "retailer",
            "sku",
            "week_start",
            "units",
            "shelf_price",
            "tpr_depth",
            "feature",
            "display",
        ],
    )
    fees = pd.DataFrame(
        fee_rows, columns=["retailer", "sku", "week_start", "feature_fee", "display_fee"]
    )
    skus_out = skus[["sku", "flavour", "size", "retail_price", "list_price", "unit_cost"]]
    retailers = pd.DataFrame(
        {"retailer": list(RETAILERS), "name": [f"Grocer {r[1]}" for r in RETAILERS]}
    )

    econ = economics(panel_stub, events, true.components["net"].to_numpy(), true.fitted_units, fees)
    ev = events.merge(true.components, on="event_id").merge(econ, on="event_id")
    planted_ids = [
        events[(events["series"] == i) & (events["start"] == a)]["event_id"].iloc[0]
        for i, a, _ in planted
    ]
    truth = {
        "seed": seed,
        "params": {
            "own_elasticity": {f"{r}|{s}": float(own[i]) for i, (r, s) in enumerate(keys)},
            "feature": FEATURE_EFFECT,
            "display": DISPLAY_EFFECT,
            "lag1": LAG_EFFECTS[0],
            "lag2": LAG_EFFECTS[1],
            "cross": CROSS_EFFECT,
            "noise_sd": NOISE_SD,
        },
        "planted_overlap_event_ids": sorted(planted_ids),
        "events": [
            {k: (round(v, 6) if isinstance(v, float) else v) for k, v in rec.items()}
            for rec in ev.drop(columns=["series"]).to_dict("records")
        ],
    }
    return Simulation(skus_out, retailers, weekly, fees, truth)


def write_simulation(sim: Simulation, out: str | Path) -> Path:
    d = Path(out)
    d.mkdir(parents=True, exist_ok=True)
    sim.skus.to_csv(d / "skus.csv", index=False)
    sim.retailers.to_csv(d / "retailers.csv", index=False)
    sim.weekly.to_csv(d / "weekly.csv", index=False)
    sim.fees.to_csv(d / "fees.csv", index=False)
    (d / "truth.json").write_text(json.dumps(sim.truth, indent=1, sort_keys=True) + "\n")
    return d
