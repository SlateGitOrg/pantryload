import numpy as np

from pantryload.events import derive_events, event_index

from .conftest import tiny_panel


def _promote(panel, series, weeks, depth=0.2, feature=0, display=0):
    panel.depth[series, weeks] = depth
    panel.feature[series, weeks] = feature
    panel.display[series, weeks] = display


def test_consecutive_promoted_weeks_form_one_event():
    p = tiny_panel()
    _promote(p, 0, [5, 6], feature=1)
    _promote(p, 0, [20], depth=0.3)
    ev = derive_events(p)
    assert list(ev["start"]) == [5, 20]
    assert list(ev["n_weeks"]) == [2, 1]
    assert list(ev["end"]) == [6, 20]
    assert ev["depth"].tolist() == [0.2, 0.3]
    assert ev["feature_weeks"].tolist() == [2, 0]
    assert ev["start_date"].tolist() == ["2023-02-06", "2023-05-22"]


def test_event_ids_follow_start_week_then_retailer_then_sku():
    p = tiny_panel()
    _promote(p, 2, [3])
    _promote(p, 1, [3])
    _promote(p, 0, [1])
    ev = derive_events(p)
    assert ev["event_id"].tolist() == ["E001", "E002", "E003"]
    assert ev["sku"].tolist() == ["A-1", "A-2", "B-1"]


def test_sibling_promotion_inside_the_post_window_marks_overlap():
    p = tiny_panel()
    _promote(p, 0, [5, 6])  # post window is weeks 7 and 8
    _promote(p, 1, [8])  # sibling promoted in the post window
    ev = derive_events(p).set_index("sku")
    assert bool(ev.loc["A-1", "overlap"])
    # the later sibling's own window (8 to 10) holds no promotion of A-1
    assert not bool(ev.loc["A-2", "overlap"])


def test_sibling_promotion_one_week_after_the_post_window_is_not_overlap():
    p = tiny_panel()
    _promote(p, 0, [5, 6])
    _promote(p, 1, [9])
    assert not derive_events(p)["overlap"].any()


def test_simultaneous_sibling_promotions_overlap_both_ways():
    p = tiny_panel()
    _promote(p, 0, [10])
    _promote(p, 1, [10])
    assert derive_events(p)["overlap"].tolist() == [True, True]


def test_other_flavour_never_marks_overlap():
    p = tiny_panel()
    _promote(p, 0, [10])
    _promote(p, 2, [10])
    assert not derive_events(p)["overlap"].any()


def test_event_at_the_end_of_the_horizon_clips_its_window():
    p = tiny_panel(weeks=12)
    _promote(p, 0, [11])
    ev = derive_events(p)
    assert ev["end"].tolist() == [11]
    assert not ev["overlap"].any()


def test_event_index_maps_weeks_to_event_rows():
    p = tiny_panel()
    _promote(p, 0, [5, 6])
    _promote(p, 1, [9])
    ev = derive_events(p)
    idx = event_index(p, ev)
    assert idx[0, 5] == idx[0, 6] == 0
    assert idx[1, 9] == 1
    assert (idx[2] == -1).all()
    assert np.count_nonzero(idx >= 0) == 3
