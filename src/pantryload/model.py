"""Per-series log-linear promotion model with seasonality, lag and sibling terms."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from .config import FOURIER_K, HOLIDAYS, PERIOD, holiday_weeks
from .data import Panel

PROMO_TERMS = ("own", "feature", "display", "lag1", "lag2")


def promo_x(depth: np.ndarray) -> np.ndarray:
    """log(1 - depth): zero when not promoted, negative when promoted."""
    return np.log1p(-depth)


def lagged(x: np.ndarray, lag: int) -> np.ndarray:
    """x shifted ``lag`` weeks later along the last axis, zero-filled."""
    out = np.zeros_like(x)
    if lag < x.shape[-1]:
        out[..., lag:] = x[..., : x.shape[-1] - lag]
    return out


def fourier_terms(n_weeks: int, k: int = FOURIER_K) -> tuple[np.ndarray, list[str]]:
    t = np.arange(n_weeks)
    cols, names = [], []
    for j in range(1, k + 1):
        angle = 2.0 * np.pi * j * t / PERIOD
        cols += [np.sin(angle), np.cos(angle)]
        names += [f"sin{j}", f"cos{j}"]
    return np.column_stack(cols), names


def holiday_terms(n_weeks: int) -> tuple[np.ndarray, list[str]]:
    weeks = holiday_weeks()
    cols = []
    for name in HOLIDAYS:
        col = np.zeros(n_weeks)
        col[weeks[name]] = 1.0
        cols.append(col)
    return np.column_stack(cols), list(HOLIDAYS)


def baseline_design(n_weeks: int, seasonality: bool = True) -> tuple[np.ndarray, list[str]]:
    """Columns that stay on when every promotion term is off."""
    cols = [np.ones(n_weeks), np.arange(n_weeks) / PERIOD]
    names = ["const", "trend"]
    if seasonality:
        f, fn = fourier_terms(n_weeks)
        h, hn = holiday_terms(n_weeks)
        return np.column_stack([*cols, f, h]), names + fn + hn
    return np.column_stack(cols), names


def promo_design(panel: Panel, i: int) -> tuple[np.ndarray, list[str]]:
    """Promotion columns for series ``i``: own, feature, display, lag1, lag2, sibling terms."""
    x = promo_x(panel.depth[i])
    cols = [x, panel.feature[i], panel.display[i], lagged(x, 1), lagged(x, 2)]
    names = list(PROMO_TERMS)
    for j in panel.siblings[i]:
        cols.append(promo_x(panel.depth[j]))
        names.append(f"cross:{panel.series[j][1]}")
    return np.column_stack(cols), names


@dataclass
class SeriesFit:
    series: tuple[str, str]
    names: list[str]
    params: np.ndarray
    bse: np.ndarray
    n_base: int  # leading columns that belong to the baseline design
    smear: float
    log_base: np.ndarray  # fitted log baseline (all promotion terms off), without smearing
    log_fitted: np.ndarray
    resid: np.ndarray

    def coef(self, name: str) -> float:
        return float(self.params[self.names.index(name)])

    def se(self, name: str) -> float:
        return float(self.bse[self.names.index(name)])

    def promo_coefs(self) -> dict:
        cross = {n.split(":", 1)[1]: self.coef(n) for n in self.names if n.startswith("cross:")}
        return {**{t: self.coef(t) for t in PROMO_TERMS}, "cross": cross}


def fit_series(panel: Panel, i: int, seasonality: bool = True) -> SeriesFit:
    base, base_names = baseline_design(panel.n_weeks, seasonality)
    promo, promo_names = promo_design(panel, i)
    design = np.column_stack([base, promo])
    names = base_names + promo_names
    if np.any(panel.units[i] <= 0):
        retailer, sku = panel.series[i]
        raise ValueError(
            f"series {retailer}|{sku} has weeks with zero or negative units; "
            "the log-linear model needs positive sales in every week"
        )
    y = np.log(panel.units[i])
    # a promotion column that never varies (e.g. no feature week) has no identifiable effect
    keep = np.array([c < len(base_names) or np.ptp(design[:, c]) > 0 for c in range(len(names))])
    res = sm.OLS(y, design[:, keep]).fit(cov_type="HC1")
    params = np.zeros(len(names))
    bse = np.full(len(names), np.inf)
    params[keep] = res.params
    bse[keep] = res.bse
    resid = np.asarray(res.resid)
    return SeriesFit(
        series=panel.series[i],
        names=names,
        params=params,
        bse=bse,
        n_base=len(base_names),
        smear=smearing_factor(resid),
        log_base=base @ params[: len(base_names)],
        log_fitted=design @ params,
        resid=resid,
    )


def smearing_factor(resid: np.ndarray) -> float:
    """Duan (1983) smearing factor: mean of exp(residual)."""
    return float(np.mean(np.exp(resid)))


@dataclass
class Pooled:
    estimate: float
    se: float
    lo: float
    hi: float
    n: int


def pool(estimates: np.ndarray, ses: np.ndarray, level: float = 0.95) -> Pooled:
    """Inverse-variance weighted mean with a normal confidence interval."""
    w = 1.0 / np.square(ses)
    est = float(np.sum(w * estimates) / np.sum(w))
    se = float(np.sqrt(1.0 / np.sum(w)))
    z = float(stats.norm.ppf(0.5 + level / 2))
    return Pooled(est, se, est - z * se, est + z * se, len(estimates))


@dataclass
class FitResult:
    panel: Panel
    fits: list[SeriesFit]
    seasonality: bool

    def pooled(self, term: str) -> Pooled:
        """Pooled coefficient for lag1, lag2, own, feature, display or 'cross'."""
        est, ses = [], []
        for f in self.fits:
            names = [
                n for n in f.names if n == term or (term == "cross" and n.startswith("cross:"))
            ]
            for n in names:
                est.append(f.coef(n))
                ses.append(f.se(n))
        return pool(np.array(est), np.array(ses))

    def elasticities(self) -> pd.DataFrame:
        rows = [
            {
                "retailer": f.series[0],
                "sku": f.series[1],
                "own": f.coef("own"),
                "se": f.se("own"),
                "smear": f.smear,
            }
            for f in self.fits
        ]
        return pd.DataFrame(rows)


def fit_panel(panel: Panel, seasonality: bool = True) -> FitResult:
    fits = [fit_series(panel, i, seasonality) for i in range(panel.n_series)]
    return FitResult(panel=panel, fits=fits, seasonality=seasonality)
