import numpy as np

from pantryload.report import build_report, dip_profile


def test_dip_profile_shows_a_lift_then_a_dip(analysis):
    prof = dip_profile(analysis.table, analysis.events, analysis.decomp)
    one = prof[prof["n_weeks"] == 1].set_index("week")["multiplier"]
    assert list(one.index) == list(range(-4, 5))
    assert one[0] > 1.3
    assert one[1] < 1.0 and one[2] < 1.0
    assert abs(one[-4] - 1.0) < 0.1 and abs(one[4] - 1.0) < 0.1


def test_dip_is_deeper_in_week_one_than_week_two(analysis):
    prof = dip_profile(analysis.table, analysis.events, analysis.decomp)
    one = prof[prof["n_weeks"] == 1].set_index("week")["multiplier"]
    assert one[1] < one[2]


def test_report_lists_every_event_and_the_ranking(analysis, dataset):
    md = build_report(analysis.fit, analysis.events, analysis.table, analysis.decomp, dataset.truth)
    for eid in analysis.events["event_id"].head(5):
        assert eid in md
    assert "## Pooled coefficients" in md
    assert "## Scored against the simulator" in md
    assert md.count("| overlap |") == 4


def test_report_without_truth_omits_the_scoring_section(analysis):
    md = build_report(analysis.fit, analysis.events, analysis.table, analysis.decomp, None)
    assert "Scored against" not in md
    assert np.isfinite(analysis.decomp.closure_error())
