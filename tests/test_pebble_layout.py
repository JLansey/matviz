"""Tests for the pebble bar layout (positions only, no drawing)."""

import json
import math
from pathlib import Path

import pytest

from matviz.pebble_layout import (axis_height, bar_height, bar_rows, item_rects, log_ticks,
                                  overhang)

# Recorded from the original browser renderer (pebble-bar.js) with the
# options in the file: every item's left/top/size and each visible height.
REF = json.loads((Path(__file__).parent / "data" / "pebble_js_layout.json").read_text())
FLEET = dict(REF["options"], stacking="geometric")
LAYOUT = {k: v for k, v in FLEET.items() if k != "h_squeeze"}


@pytest.mark.parametrize("n", sorted(REF["bars"], key=int))
def test_height_matches_js(n):
    assert bar_height(int(n), **LAYOUT) == pytest.approx(REF["bars"][n]["height"], abs=0.01)


@pytest.mark.parametrize("n", sorted(REF["bars"], key=int))
def test_item_rects_match_js(n):
    rects = item_rects(int(n), **FLEET)
    expected = REF["bars"][n]["rects"]
    assert len(rects) == len(expected) == int(n)
    for got, want in zip(rects, expected):
        assert got == pytest.approx(want, abs=0.01)


def test_fleet_heights_rounded_up():
    counts = {"unclear": 3269, "box_truck": 459, "fedex": 60, "prime": 33,
              "usps": 31, "bus": 23, "police": 17, "ups": 16, "wb_mason": 13,
              "motorcycle": 13}
    want = {"unclear": 521, "box_truck": 496, "fedex": 359, "prime": 281,
            "usps": 281, "bus": 256, "police": 200, "ups": 200, "wb_mason": 167,
            "motorcycle": 167}
    got = {k: math.ceil(bar_height(n, **LAYOUT)) for k, n in counts.items()}
    assert got == want


def test_rows_cover_every_item_once():
    rows = bar_rows(459, **FLEET)
    idx = [r.first + c for r in rows for c in range(r.cols) if 0 <= r.first + c < 459]
    assert idx == list(range(459))
    # rows are bottom-up and touch (no gutter)
    for lower, upper in zip(rows[:-1], rows[1:-1]):
        assert upper.y + upper.size == pytest.approx(lower.y)
    assert rows[-1].y == pytest.approx(0)


def test_overhang_fleet():
    assert overhang(3269, **FLEET) == pytest.approx(7.17, abs=0.5)
    assert overhang(5, bar_width=100) == 0


def test_empty_bar():
    assert bar_rows(0) == []
    assert bar_height(0) == 0
    assert item_rects(0) == []


def test_log_ticks():
    assert log_ticks(3269) == [5, 10, 20, 50, 100, 200, 500, 1000, 2000]
    assert log_ticks(13) == [5, 10]
    assert log_ticks(1) == []


# ── true log stacking (the default) ─────────────────────────────────

def test_log_every_doubling_is_the_same_height():
    D = math.log(2) / 2 * 150
    lam = D / math.log(2)
    for n in [1, 2, 3, 5, 10, 17, 100, 459, 1000, 3269]:
        assert axis_height(n, bar_width=150, bottom_row=None) == pytest.approx(lam * math.log(n / 0.5))
    steps = [axis_height(2 * n, bar_width=150, bottom_row=None)
             - axis_height(n, bar_width=150, bottom_row=None)
             for n in [1, 5, 10, 50, 200, 1000, 5000]]
    assert steps == pytest.approx([D] * len(steps))


def test_log_options():
    assert axis_height(8, doubling_height=40, baseline=1, bottom_row=None) == pytest.approx(120)
    with pytest.raises(ValueError):
        bar_height(10, item_offset=16)
    with pytest.raises(ValueError):
        bar_height(10, stacking="banana")


def test_log_rows_cover_every_item_once_and_fill_width():
    n = 3269
    rows = bar_rows(n, bar_width=150)
    idx = [r.first + c for r in rows for c in range(r.cols)]
    assert idx == list(range(n))
    for lower, upper in zip(rows[:-1], rows[1:-1]):
        assert upper.y + upper.size == pytest.approx(lower.y)
    # squares shrink upward (the second row of the default 3, 3, 4, ... start
    # spans a whole doubling, so it is slightly larger than the first)
    assert all(u.size < l.size for l, u in zip(rows[1:-1], rows[2:-1]))
    assert rows[-1].y == pytest.approx(0)
    # full rows (all but the last) fill roughly the bar width
    for r in rows[:-1]:
        assert 0.6 < r.cols * r.size / 150 < 1.5


@pytest.mark.parametrize("c", [1, 2, 3])
def test_bottom_row(c):
    rows = bar_rows(500, bar_width=150, bottom_row=c)
    assert rows[0].cols == c
    assert c * rows[0].size == pytest.approx(150)
    steps = [axis_height(2 * n, bar_width=150, bottom_row=c)
             - axis_height(n, bar_width=150, bottom_row=c) for n in [2, 10, 100, 1000]]
    assert steps == pytest.approx([math.log(2) / 2 * 150] * 4)


def test_bottom_row_too_big_for_tiny_bar():
    with pytest.raises(ValueError):
        bar_height(1, bar_width=150, bottom_row=3)


@pytest.mark.parametrize("bottom", [None, 1, 2])
def test_default_rows_grow_by_one_and_fill_width(bottom):
    rows = bar_rows(3269, bar_width=150, bottom_row=bottom)
    cols = [r.cols for r in rows[:-1]]  # last row may be partial
    assert all(b - a == 1 for a, b in zip(cols, cols[1:]))
    assert rows[-2].cols * rows[-2].size == pytest.approx(150, rel=0.002)


def test_default_bottom_row_is_three():
    rows = bar_rows(500, bar_width=150)
    assert [r.cols for r in rows[:5]] == [3, 3, 4, 5, 6]
    assert 3 * rows[0].size == pytest.approx(150)


@pytest.mark.parametrize("n", [18, 20, 21, 133, 3269])
def test_partial_top_row_rounds_bar_up_to_full_row(n):
    """Leftover items sit in a full-size row, and the bar is as tall as if
    that row were complete; the axis stays exact."""
    rows = bar_rows(n, bar_width=150, bottom_row=1)
    assert [r.cols for r in rows[:-1]] == list(range(1, len(rows)))
    full = len(rows) * (len(rows) + 1) // 2  # count that fills the top row
    assert n <= full
    assert rows[-1].y == pytest.approx(0)
    assert axis_height(n, bar_width=150, bottom_row=1) == pytest.approx(
        math.log(2) / 2 * 150 * math.log2(n / math.exp(-2)))
    assert bar_height(n, bar_width=150, bottom_row=1) == pytest.approx(
        axis_height(full, bar_width=150, bottom_row=1))
    assert bar_height(full, bar_width=150, bottom_row=1) == pytest.approx(
        axis_height(full, bar_width=150, bottom_row=1))
