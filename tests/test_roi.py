import numpy as np
import pandas as pd
import pytest

from pantryload import roi
from pantryload.events import derive_events

from .conftest import tiny_panel


def _event_panel():
    p = tiny_panel(weeks=20)
    p.depth[0, [8, 9]] = 0.25
    p.units[0, 4:8] = [100, 110, 90, 100]  # pre-period mean 100
    p.units[0, 8:10] = [200, 180]
    return p


def _fees():
    return pd.DataFrame(
        {
            "retailer": ["R1", "R1"],
            "sku": ["A-1", "A-1"],
            "week_start": ["2023-02-27", "2023-03-06"],  # weeks 8 and 9
            "feature_fee": [100.0, 0.0],
            "display_fee": [0.0, 50.0],
        }
    )


def test_economics_by_hand():
    p = _event_panel()
    ev = derive_events(p)
    out = roi.economics(p, ev, np.array([300.0]), p.units, _fees())
    allowance = 0.7 * 0.25 * 10.0 * (200 + 180)  # funded share x depth x price x units
    fees = 150.0
    profit = 300 * (7.0 - 3.0) - allowance - fees
    assert out["allowance"][0] == pytest.approx(665.0) == pytest.approx(allowance)
    assert out["fees"][0] == pytest.approx(fees)
    assert out["profit"][0] == pytest.approx(profit)
    assert out["roi"][0] == pytest.approx(profit / (allowance + fees))


def test_naive_baseline_is_the_pre_period_mean_per_event_week():
    p = _event_panel()
    ev = derive_events(p)
    assert roi.naive_baseline(p, ev)[0] == pytest.approx(100.0 * 2)
    assert roi.promoted_units(p, ev, p.units)[0] == 380.0


def test_naive_baseline_uses_whatever_history_exists_near_the_start():
    p = tiny_panel(weeks=20)
    p.units[0, :2] = [80, 120]
    p.depth[0, 2] = 0.2
    ev = derive_events(p)
    assert roi.naive_baseline(p, ev)[0] == pytest.approx(100.0)


def test_fee_arrays_place_fees_in_their_week():
    p = _event_panel()
    arr = roi.fee_arrays(p, _fees())
    assert arr[0, 8] == 100.0 and arr[0, 9] == 50.0 and arr.sum() == 150.0


def _table(rows):
    cols = [
        "event_id",
        "overlap",
        "roi",
        "naive_roi",
        "depth",
        "naive_lift",
        "net",
        "naive_profit",
        "profit",
        "allowance",
        "fees",
    ]
    return pd.DataFrame(rows, columns=cols)


def test_rank_sorts_by_roi_then_event_id_and_drops_overlap():
    t = _table(
        [
            ("E003", False, 0.5, 0, 0.2, 1, 1, 0, 0, 1, 0),
            ("E001", False, 0.5, 0, 0.2, 1, 1, 0, 0, 1, 0),
            ("E002", True, 9.0, 0, 0.2, 1, 1, 0, 0, 1, 0),
            ("E004", False, 1.2, 0, 0.2, 1, 1, 0, 0, 1, 0),
        ]
    )
    assert roi.rank(t)["event_id"].tolist() == ["E004", "E001", "E003"]


@pytest.mark.parametrize(
    ("depth", "label"),
    [
        (0.10, "10-19%"),
        (0.15, "10-19%"),
        (0.20, "20-29%"),
        (0.30, "30-39%"),
        (0.40, "40%+"),
        (0.45, "40%+"),
    ],
)
def test_band_label(depth, label):
    assert roi.band_label(depth) == label


def test_band_summary_totals_match_the_events(analysis):
    t = analysis.table
    bands = roi.band_summary(t)
    keep = t[~t["overlap"]]
    assert bands["events"].sum() == len(keep)
    assert bands["net_lift"].sum() == pytest.approx(keep["net"].sum())
    assert bands["model_profitable"].sum() == (keep["profit"] > 0).sum()
    assert bands["band"].tolist() == ["10-19%", "20-29%", "30-39%", "40%+"]


def test_analysis_table_has_model_and_naive_roi(analysis):
    t = analysis.table
    assert len(t) == len(analysis.events)
    assert {"roi", "naive_roi", "gross", "dip", "cannibalisation", "net"} <= set(t.columns)
    spend = t["allowance"] + t["fees"]
    assert np.allclose(t["roi"], t["profit"] / spend)
