import dataclasses

import numpy as np
import pytest

from pantryload import model

from .conftest import tiny_panel


def test_smearing_corrects_the_retransformation_bias():
    rng = np.random.default_rng(7)
    n = 20000
    x = rng.uniform(0, 1, n)
    y = 2.0 + 1.5 * x + rng.normal(0, 0.3, n)
    design = np.column_stack([np.ones(n), x])
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    pred = design @ beta
    actual = np.exp(y).mean()
    plain = np.exp(pred).mean()
    smeared = model.smearing_factor(y - pred) * plain
    assert abs(smeared / actual - 1) < 0.02
    assert 0.036 < actual / plain - 1 < 0.056  # plain exp() is low by about 4.6%


def test_promo_x_and_lagged():
    depth = np.array([0.0, 0.2, 0.0, 0.5])
    x = model.promo_x(depth)
    assert x[0] == 0.0
    assert x[1] == pytest.approx(np.log(0.8))
    assert x[3] == pytest.approx(np.log(0.5))
    assert model.lagged(x, 1).tolist() == [0.0, x[0], x[1], x[2]]
    assert model.lagged(x, 2).tolist() == [0.0, 0.0, x[0], x[1]]
    assert model.lagged(x, 9).tolist() == [0.0] * 4


def test_fourier_terms_use_the_annual_period():
    cols, names = model.fourier_terms(156)
    assert names == ["sin1", "cos1", "sin2", "cos2", "sin3", "cos3"]
    assert cols.shape == (156, 6)
    assert cols[0].tolist() == [0.0, 1.0, 0.0, 1.0, 0.0, 1.0]
    assert cols[13, 0] == pytest.approx(np.sin(2 * np.pi * 13 / 52.18))
    assert cols[13, 5] == pytest.approx(np.cos(2 * np.pi * 3 * 13 / 52.18))


def test_holiday_dummies_are_set_in_their_weeks():
    cols, names = model.holiday_terms(156)
    assert names == ["big_game", "july4", "thanksgiving", "christmas"]
    assert cols[:, 0].nonzero()[0].tolist() == [5, 57, 109]
    assert cols.sum() == 12


def test_baseline_design_drops_seasonality_on_request():
    full, full_names = model.baseline_design(156)
    flat, flat_names = model.baseline_design(156, seasonality=False)
    assert full.shape[1] == 12 and flat.shape[1] == 2
    assert flat_names == ["const", "trend"]
    assert "sin1" in full_names and "christmas" in full_names


def test_pool_is_inverse_variance_weighted():
    p = model.pool(np.array([1.0, 3.0]), np.array([1.0, 1.0]))
    assert p.estimate == pytest.approx(2.0)
    assert p.se == pytest.approx(np.sqrt(0.5))
    assert p.hi - p.lo == pytest.approx(2 * 1.959964 * np.sqrt(0.5), rel=1e-5)
    # a series 3x as precise gets 9x the weight
    q = model.pool(np.array([0.0, 10.0]), np.array([1.0, 3.0]))
    assert q.estimate == pytest.approx(9.0 * 0.0 / 10 + (1.0 * 0 + (1 / 9) * 10) / (1 + 1 / 9))
    assert q.n == 2


def test_promo_design_names_siblings_by_sku():
    panel = tiny_panel()
    _, names = model.promo_design(panel, 0)
    assert names == ["own", "feature", "display", "lag1", "lag2", "cross:A-2"]
    _, names = model.promo_design(panel, 2)
    assert names == ["own", "feature", "display", "lag1", "lag2"]


def test_a_term_that_never_varies_gets_zero_coefficient_and_infinite_se(dataset):
    feature = dataset.panel.feature.copy()
    feature[0] = 0.0
    panel = dataclasses.replace(dataset.panel, feature=feature)
    fit = model.fit_series(panel, 0)
    assert fit.coef("feature") == 0.0
    assert np.isinf(fit.se("feature"))
    assert np.isfinite(fit.coef("own"))
    assert dataset.panel.feature[0].any()  # the shared dataset is untouched


def test_a_zero_sales_week_is_rejected_with_the_series_named(dataset):
    units = dataset.panel.units.copy()
    units[2, 10] = 0.0
    panel = dataclasses.replace(dataset.panel, units=units)
    series = "|".join(panel.series[2])
    with pytest.raises(ValueError, match=f"series {series.replace('|', '[|]')}.*zero or negative"):
        model.fit_series(panel, 2)


def test_fit_records_a_smearing_factor_near_one(analysis):
    for f in analysis.fit.fits:
        assert 1.0 < f.smear < 1.01  # exp(0.06^2 / 2) is 1.0018
        assert f.resid.mean() == pytest.approx(0.0, abs=1e-9)


def test_no_seasonality_fit_has_no_fourier_columns(analysis_no_season):
    names = analysis_no_season.fit.fits[0].names
    assert "sin1" not in names and "thanksgiving" not in names
    assert names[:2] == ["const", "trend"]


def test_fit_baseline_plus_promotion_terms_equal_fitted_log_units(analysis):
    panel = analysis.dataset.panel
    for i, f in enumerate(analysis.fit.fits):
        design, _ = model.promo_design(panel, i)
        promo = design @ f.params[f.n_base :]
        assert np.allclose(f.log_base + promo, f.log_fitted)
