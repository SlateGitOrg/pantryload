"""The analysis scored against the simulator's known truth."""

import numpy as np
import pandas as pd
import pytest

from pantryload.score import CROWDED_GAP, deep_no_display, previous_event_gap, score, with_truth


def _true_own(dataset, series):
    own = dataset.truth["params"]["own_elasticity"]
    return np.array([own[f"{r}|{s}"] for r, s in series])


def test_own_elasticity_is_recovered_for_all_18_series(analysis, dataset):
    el = analysis.fit.elasticities()
    err = np.abs(el["own"].to_numpy() - _true_own(dataset, analysis.dataset.panel.series))
    assert len(el) == 18
    assert err.max() < 0.3


def test_pooled_dip_coefficients_are_recovered(analysis):
    assert analysis.fit.pooled("lag1").estimate == pytest.approx(0.9, abs=0.15)
    assert analysis.fit.pooled("lag2").estimate == pytest.approx(0.4, abs=0.15)


def test_pooled_dip_confidence_intervals_are_ordered_and_tight(analysis):
    for term in ("lag1", "lag2"):
        p = analysis.fit.pooled(term)
        assert p.lo < p.estimate < p.hi
        assert p.hi - p.lo < 0.1


def test_cannibalisation_coefficient_is_recovered(analysis):
    p = analysis.fit.pooled("cross")
    assert p.n == 36
    assert p.estimate == pytest.approx(0.5, abs=0.15)


def test_decomposition_closes_in_every_series_week(analysis):
    assert analysis.decomp.closure_error() < 1e-6


def test_net_lift_tracks_the_truth_on_non_overlap_events(analysis, dataset):
    t = with_truth(analysis.table, dataset.truth)
    keep = t[~t["overlap"]]
    assert np.corrcoef(keep["net"], keep["true_net"])[0, 1] >= 0.9
    assert keep["net"].sum() == pytest.approx(keep["true_net"].sum(), rel=0.10)


def test_naive_method_overstates_total_lift(analysis, dataset):
    t = with_truth(analysis.table, dataset.truth)
    keep = t[~t["overlap"]]
    assert keep["naive_lift"].sum() >= 1.4 * keep["true_net"].sum()


def test_naive_baseline_is_too_low_when_the_previous_dip_is_in_the_window(analysis, dataset):
    # gap <= 5 unpromoted weeks: the previous event's week-2 dip is inside the 4-week pre-window
    t = with_truth(analysis.table, dataset.truth)
    gap = previous_event_gap(t, analysis.events)
    crowded = t[(gap <= CROWDED_GAP) & ~t["overlap"]]
    assert len(crowded) >= 10
    shortfall = (crowded["naive_baseline"] / crowded["true_baseline"]).mean() - 1
    assert shortfall <= -0.04


def test_model_gets_few_roi_signs_wrong_and_the_naive_method_many(analysis, dataset):
    s = score(analysis.table, analysis.events, dataset.truth)
    assert s["model_sign_errors"] <= 3
    assert s["naive_sign_errors"] >= 8


def test_deep_r2_family_events_without_display_lose_money(analysis, dataset):
    t = with_truth(analysis.table, dataset.truth)
    deep = t[deep_no_display(t, analysis.events)]
    assert len(deep) >= 4
    assert (deep["true_roi"] < 0).all()
    assert (deep["roi"] < 0).all()
    assert (deep["naive_roi"] > deep["roi"]).all()


def test_omitting_seasonality_inflates_the_elasticity_of_the_peak_scheduling_retailer(
    analysis, analysis_no_season, dataset
):
    series = analysis.dataset.panel.series
    r3 = np.array([r == "R3" for r, _ in series])
    full = analysis.fit.elasticities()["own"].to_numpy()
    bare = analysis_no_season.fit.elasticities()["own"].to_numpy()
    assert np.abs(bare[r3]).mean() >= 1.15 * np.abs(full[r3]).mean()
    assert np.abs(full[r3] - _true_own(dataset, series)[r3]).max() < 0.25


def test_planted_overlap_events_are_marked_and_not_ranked(analysis, dataset):
    from pantryload.roi import rank

    planted = set(dataset.truth["planted_overlap_event_ids"])
    flagged = set(analysis.events.loc[analysis.events["overlap"], "event_id"])
    assert len(planted) == 4
    assert planted <= flagged
    assert not planted & set(rank(analysis.table)["event_id"])


def test_ranking_is_identical_across_runs(analysis, dataset):
    from pantryload.roi import rank

    from .conftest import run_analysis

    again = run_analysis(dataset)
    pd.testing.assert_frame_equal(rank(analysis.table), rank(again.table))
