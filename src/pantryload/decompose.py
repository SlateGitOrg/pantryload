"""Split fitted units into a baseline and per-event components that close exactly.

The model is multiplicative, ``units = smear * exp(base + sum of term effects)``. In each
series-week the terms are applied one at a time in a fixed order (own promotion, lag 1, lag 2, then
each sibling), and a term's units are the change it makes on top of the terms applied before it.
The units of every term are credited to exactly one event, so nothing is counted twice and
``baseline + credited components == fitted units`` holds in every series-week.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data import Panel
from .events import event_index
from .model import FitResult, lagged, promo_x

COMPONENT_COLUMNS = ["event_id", "baseline", "gross", "dip", "cannibalisation", "net"]


@dataclass
class Decomposition:
    components: pd.DataFrame
    baseline_units: np.ndarray  # (series, week) with every promotion term off
    fitted_units: np.ndarray  # (series, week) with every term on
    credited_units: np.ndarray  # (series, week) sum of every term's units

    def closure_error(self) -> float:
        """Largest absolute gap between baseline + credited components and fitted units."""
        return float(np.max(np.abs(self.baseline_units + self.credited_units - self.fitted_units)))

    def credited_total(self) -> float:
        c = self.components
        return float((c["gross"] - c["dip"] - c["cannibalisation"]).sum())


def _shift_ids(ids: np.ndarray, lag: int) -> np.ndarray:
    out = np.full_like(ids, -1)
    out[lag:] = ids[: len(ids) - lag]
    return out


def decompose(
    panel: Panel,
    events: pd.DataFrame,
    log_base: np.ndarray,
    smear: np.ndarray,
    coefs: list[dict],
) -> Decomposition:
    """Decompose every series. ``coefs[i]`` holds own, feature, display, lag1, lag2 and the
    sibling coefficients as ``cross`` (a dict keyed by the sibling's SKU id)."""
    ev = event_index(panel, events)
    n, weeks = panel.n_series, panel.n_weeks
    n_events = len(events)
    gross, dip, cann, base_ev = (np.zeros(n_events) for _ in range(4))
    baseline = smear[:, None] * np.exp(log_base)
    fitted = np.zeros((n, weeks))
    credited = np.zeros((n, weeks))
    for j in range(n):
        c = coefs[j]
        xj = promo_x(panel.depth[j])
        factors = [
            (
                gross,
                c["own"] * xj + c["feature"] * panel.feature[j] + c["display"] * panel.display[j],
                ev[j],
                1.0,
            ),
            (dip, c["lag1"] * lagged(xj, 1), _shift_ids(ev[j], 1), -1.0),
            (dip, c["lag2"] * lagged(xj, 2), _shift_ids(ev[j], 2), -1.0),
        ]
        for k in panel.siblings[j]:
            coef = c["cross"][panel.series[k][1]]
            factors.append((cann, coef * promo_x(panel.depth[k]), ev[k], -1.0))
        level = log_base[j].copy()
        for target, log_mult, ids, sign in factors:
            before = smear[j] * np.exp(level)
            level = level + log_mult
            units = smear[j] * np.exp(level) - before
            credited[j] += units
            orphan = (ids < 0) & (np.abs(units) > 1e-9)
            if orphan.any():
                raise ValueError(
                    f"series {panel.series[j]}: a model term is active in week "
                    f"{int(np.flatnonzero(orphan)[0])} outside any promotion event"
                )
            np.add.at(target, ids[ids >= 0], sign * units[ids >= 0])
        fitted[j] = smear[j] * np.exp(level)
        own_weeks = ev[j] >= 0
        np.add.at(base_ev, ev[j][own_weeks], baseline[j][own_weeks])
    frame = pd.DataFrame(
        {
            "event_id": events["event_id"].to_numpy(),
            "baseline": base_ev,
            "gross": gross,
            "dip": dip,
            "cannibalisation": cann,
            "net": gross - dip - cann,
        }
    )
    return Decomposition(frame, baseline, fitted, credited)


def decompose_fit(fit: FitResult, events: pd.DataFrame) -> Decomposition:
    """Decompose with each series' own OLS coefficients and smearing factor."""
    return decompose(
        fit.panel,
        events,
        log_base=np.array([f.log_base for f in fit.fits]),
        smear=np.array([f.smear for f in fit.fits]),
        coefs=[f.promo_coefs() for f in fit.fits],
    )
