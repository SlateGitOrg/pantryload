import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from pantryload import config
from pantryload.data import load_dataset
from pantryload.events import derive_events
from pantryload.simulate import peak_weeks, season_curve, simulate


def test_weekly_table_covers_every_series_and_week(sim):
    w = sim.weekly
    assert len(w) == 3 * 6 * 156 == 2808
    assert w.groupby(["retailer", "sku"]).size().eq(156).all()
    assert w["week_start"].min() == "2023-01-02"
    assert date.fromisoformat(w["week_start"].max()) == config.week_start(155)
    assert (w["units"] >= 1).all() and w["units"].dtype.kind == "i"
    assert list(w.columns) == [
        "retailer",
        "sku",
        "week_start",
        "units",
        "shelf_price",
        "tpr_depth",
        "feature",
        "display",
    ]


def test_sku_table_has_two_flavours_of_three_sizes(sim):
    s = sim.skus
    assert len(s) == 6
    assert s.groupby("flavour")["size"].apply(sorted).apply(tuple).nunique() == 1
    assert (s["list_price"] < s["retail_price"]).all() and (s["unit_cost"] < s["list_price"]).all()


def test_shelf_price_is_retail_price_less_the_discount(sim):
    w = sim.weekly.merge(sim.skus, on="sku")
    expected = (w["retail_price"] * (1 - w["tpr_depth"])).round(2)
    assert np.allclose(w["shelf_price"], expected)


def test_same_seed_gives_identical_data_and_other_seeds_differ(sim):
    again = simulate(13)
    pd.testing.assert_frame_equal(sim.weekly, again.weekly)
    assert sim.truth == again.truth
    assert not simulate(14).weekly["units"].equals(sim.weekly["units"])


def test_written_files_round_trip(data_dir, sim):
    names = {p.name for p in data_dir.iterdir()}
    assert names == {"skus.csv", "retailers.csv", "weekly.csv", "fees.csv", "truth.json"}
    ds = load_dataset(data_dir)
    assert ds.panel.units.shape == (18, 156)
    assert json.loads((data_dir / "truth.json").read_text())["seed"] == 13
    assert pd.read_csv(data_dir / "retailers.csv")["retailer"].tolist() == ["R1", "R2", "R3"]


def test_about_170_events_of_one_or_two_weeks(dataset):
    ev = derive_events(dataset.panel)
    assert 150 <= len(ev) <= 200
    assert set(ev["n_weeks"]) == {1, 2}
    depths = np.round(np.unique(ev["depth"]), 2)
    assert depths.min() == 0.10 and depths.max() == 0.45


def test_no_promotion_in_a_holiday_week(dataset):
    holidays = sorted(config.all_holiday_weeks())
    assert not dataset.panel.promoted[:, holidays].any()


def test_spacing_between_events_of_a_series(dataset):
    ev = derive_events(dataset.panel).sort_values("start")
    for _, g in ev.groupby("series"):
        gaps = g["start"].to_numpy()[1:] - g["end"].to_numpy()[:-1] - 1
        assert gaps.min() >= 4


def test_siblings_are_never_promoted_together_except_the_planted_overlaps(dataset, sim):
    panel = dataset.panel
    ev = derive_events(panel)
    clashes = []
    for e in ev.itertuples():
        for j in panel.siblings[e.series]:
            if panel.promoted[j, e.start : e.end + 3].any():
                clashes.append(e.event_id)
                break
    planted = sim.truth["planted_overlap_event_ids"]
    assert sorted(clashes) == sorted(planted)
    assert len(planted) == 4
    assert ev.set_index("event_id").loc[planted, "overlap"].all()
    assert ev["overlap"].sum() == 4


def test_r3_puts_about_70_percent_of_events_in_its_peak_weeks(dataset):
    panel = dataset.panel
    ev = derive_events(panel)
    r3 = ev[ev["retailer"] == "R3"]
    in_peak = [set(range(e.start, e.end + 1)) <= set(peak_weeks(e.sku)) for e in r3.itertuples()]
    assert 0.62 <= np.mean(in_peak) <= 0.78
    other = ev[ev["retailer"] != "R3"]
    other_in_peak = [
        set(range(e.start, e.end + 1)) <= set(peak_weeks(e.sku)) for e in other.itertuples()
    ]
    assert np.mean(other_in_peak) < 0.3


def test_seasonal_curve_stays_within_15_percent_and_has_eight_peak_weeks_a_year():
    for sku in ("SALT-S", "BBQ-F"):
        curve = season_curve(sku)
        assert np.abs(curve).max() == pytest.approx(0.15, abs=1e-3)
        weeks = peak_weeks(sku)
        assert len(weeks) == 24
        peak = set(weeks)
        for year in range(config.N_WEEKS // 52):
            block = range(year * 52, year * 52 + 52)
            in_peak = [curve[w] for w in block if w in peak]
            off_peak = [curve[w] for w in block if w not in peak]
            assert len(in_peak) == 8
            # the eight peak weeks are the eight highest of the year, and all are seasonal highs
            assert min(in_peak) >= max(off_peak)
            assert min(in_peak) > 0.5 * 0.15


def test_feature_and_display_are_about_half_of_promoted_weeks_and_independent_of_depth(dataset):
    p = dataset.panel
    mask = p.promoted
    assert not p.feature[~mask].any() and not p.display[~mask].any()
    for flag in (p.feature, p.display):
        assert 0.4 < flag[mask].mean() < 0.6
        assert abs(np.corrcoef(flag[mask], p.depth[mask])[0, 1]) < 0.2
    assert abs(np.corrcoef(p.feature[mask], p.display[mask])[0, 1]) < 0.1


def test_fee_rows_exist_for_exactly_the_flagged_weeks(dataset):
    p, f = dataset.panel, dataset.fees
    assert len(f) == int(((p.feature + p.display) > 0).sum())
    assert (f["feature_fee"] > 0).sum() == int(p.feature.sum())
    assert (f["display_fee"] > 0).sum() == int(p.display.sum())


def test_true_elasticities_lie_between_minus_3_2_and_minus_2(sim):
    own = np.array(list(sim.truth["params"]["own_elasticity"].values()))
    assert len(own) == 18
    assert own.min() >= -3.2 and own.max() <= -2.0


def test_true_dip_and_cross_parameters(sim):
    p = sim.truth["params"]
    assert (p["lag1"], p["lag2"], p["cross"]) == (0.9, 0.4, 0.5)
    assert (p["feature"], p["display"], p["noise_sd"]) == (0.20, 0.30, 0.06)
    # about 18% and 8% fewer units at a 20% discount
    assert 1 - 0.8 ** p["lag1"] == pytest.approx(0.182, abs=0.002)
    assert 1 - 0.8 ** p["lag2"] == pytest.approx(0.085, abs=0.002)


def test_true_event_components_add_up(sim):
    ev = pd.DataFrame(sim.truth["events"])
    assert np.allclose(ev["net"], ev["gross"] - ev["dip"] - ev["cannibalisation"], atol=1e-4)
    assert (ev["dip"] > 0).all() and (ev["cannibalisation"] > 0).all()
    spend = ev["allowance"] + ev["fees"]
    assert np.allclose(ev["roi"], ev["profit"] / spend, atol=1e-5)


def test_a_quarter_to_a_half_of_events_are_profitable_in_truth(sim):
    ev = pd.DataFrame(sim.truth["events"])
    assert 0.25 <= (ev["roi"] > 0).mean() <= 0.55


def test_r2_family_events_with_deep_discount_and_no_display_lose_money(sim, dataset):
    ev = pd.DataFrame(sim.truth["events"])
    shown = derive_events(dataset.panel).set_index("event_id")["display_weeks"]
    ev["display_weeks"] = ev["event_id"].map(shown)
    deep = ev[
        (ev["retailer"] == "R2")
        & ev["sku"].str.endswith("-F")
        & (ev["depth"] >= 0.35)
        & (ev["display_weeks"] == 0)
    ]
    assert len(deep) >= 4
    assert (deep["roi"] < 0).all()


def test_observed_units_follow_the_true_model_with_small_noise(analysis, sim):
    # the closure-checked fit explains the log units to within the 0.06 noise
    resid = np.concatenate([f.resid for f in analysis.fit.fits])
    assert resid.std() == pytest.approx(0.06, abs=0.012)
