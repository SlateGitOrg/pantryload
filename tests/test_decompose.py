import math

import numpy as np
import pytest

from pantryload.decompose import decompose
from pantryload.events import derive_events

from .conftest import tiny_panel

BETA, LAG1, LAG2, CROSS = -2.0, 0.9, 0.4, 0.5


def _coefs():
    own = {"own": BETA, "feature": 0.0, "display": 0.0, "lag1": LAG1, "lag2": LAG2}
    return [
        {**own, "cross": {"A-2": CROSS}},
        {**own, "cross": {"A-1": CROSS}},
        {**own, "cross": {}},
    ]


def _fixture():
    panel = tiny_panel(weeks=12)
    panel.depth[0, [3, 4]] = 0.2  # one two-week event on A-1; A-2 is its sibling
    events = derive_events(panel)
    log_base = np.full((3, 12), math.log(100.0))
    return panel, events, log_base


def test_hand_computed_components_for_a_two_week_event():
    panel, events, log_base = _fixture()
    d = decompose(panel, events, log_base, np.ones(3), _coefs())
    x = math.log(0.8)
    own = 100 * (math.exp(BETA * x) - 1)  # 56.25 extra units in each promoted week
    # week 4 repeats the own lift, then lag 1 takes a bite out of the lifted level
    lag_wk4 = 100 * math.exp(BETA * x) * (math.exp(LAG1 * x) - 1)
    lag_wk5 = 100 * (math.exp(LAG1 * x) - 1)
    lag2_wk5 = 100 * math.exp(LAG1 * x) * (math.exp(LAG2 * x) - 1)
    lag2_wk6 = 100 * (math.exp(LAG2 * x) - 1)
    cross = 100 * (math.exp(CROSS * x) - 1)  # in the sibling, in each promoted week
    row = d.components.iloc[0]
    assert row["baseline"] == pytest.approx(200.0)
    assert row["gross"] == pytest.approx(2 * own)
    assert row["dip"] == pytest.approx(-(lag_wk4 + lag_wk5 + lag2_wk5 + lag2_wk6))
    assert row["cannibalisation"] == pytest.approx(-2 * cross)
    assert row["net"] == pytest.approx(row["gross"] - row["dip"] - row["cannibalisation"])
    assert row["dip"] > 0 and row["cannibalisation"] > 0


def test_closure_holds_in_every_series_week():
    panel, events, log_base = _fixture()
    d = decompose(panel, events, log_base, np.full(3, 1.02), _coefs())
    assert d.closure_error() < 1e-9
    assert d.fitted_units[0, 3] == pytest.approx(1.02 * 100 * 0.8**BETA)
    # weeks nobody touches stay at the baseline, the other flavour is never affected
    assert d.fitted_units[0, 10] == pytest.approx(d.baseline_units[0, 10])
    assert np.allclose(d.fitted_units[2], d.baseline_units[2])


def test_every_term_is_credited_to_exactly_one_event():
    panel, events, log_base = _fixture()
    panel.depth[1, 9] = 0.3  # a second event, in the sibling
    events = derive_events(panel)
    d = decompose(panel, events, log_base, np.ones(3), _coefs())
    total = d.fitted_units.sum() - d.baseline_units.sum()
    assert d.credited_total() == pytest.approx(total)
    assert len(d.components) == 2


def test_a_term_outside_any_event_is_rejected():
    panel, events, log_base = _fixture()
    panel.feature[1, 7] = 1.0  # a feature flag with no promotion event behind it
    coefs = _coefs()
    coefs[1]["feature"] = 0.2
    with pytest.raises(ValueError, match="outside any promotion event"):
        decompose(panel, events, log_base, np.ones(3), coefs)


def test_fitted_decomposition_closes_on_the_simulated_data(analysis):
    assert analysis.decomp.closure_error() < 1e-6
    assert analysis.decomp.credited_total() == pytest.approx(
        analysis.decomp.fitted_units.sum() - analysis.decomp.baseline_units.sum(), rel=1e-9
    )


def test_components_are_non_negative_magnitudes(analysis):
    c = analysis.decomp.components
    assert (c["gross"] > 0).all() and (c["dip"] > 0).all() and (c["cannibalisation"] >= 0).all()
    assert c["net"].eq(c["gross"] - c["dip"] - c["cannibalisation"]).all()
