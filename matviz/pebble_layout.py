"""
Pebble bar layout — where every item of a pebble bar goes (no drawing).

A bar is a stack of rows of square items, spread with space-between
justification. Two stackings are available:

``stacking="log"`` (default)
    True logarithmic height: a bar of ``n`` items is exactly
    ``doubling_height * log2(n / baseline)`` tall, so every doubling of the
    count adds the same height, at every size. A row holding items
    ``k+1 .. k+c`` is ``lam * ln((k + c) / max(k, baseline))`` tall
    (``lam = doubling_height / ln 2``), and ``c`` is chosen so the row's
    squares fill about ``bar_width``. ``baseline`` is the count at the bottom
    of the bar (the log axis cannot start at 0). By default it is derived
    from ``bottom_row=3``: the baseline (about 1.55 items) at which the bottom
    row holds exactly three squares spanning ``bar_width``. With the default
    ``doubling_height`` each row above holds one more square than the last.

``stacking="geometric"``
    The original layout: row ``r`` holds ``floor(log_base**r)`` items, each
    ``bar_width / log_base**r`` wide. Heights converge to a ceiling of
    ``bar_width * log_base / (log_base - 1)``, so this is *not* a log scale.
    The first ``item_offset`` slots are invisible padding; rows made only of
    padding are cropped from the bottom of the bar.

All coordinates are CSS pixels. ``x`` is measured from the left edge of the
squeezed bar (``bar_width * h_squeeze`` wide) and ``y`` from the top of the
visible bar, so they can be used directly by renderers and hit tests.
"""

import math
from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class Row:
    """One row of a bar, top-left based, already horizontally squeezed.

    The item in column ``c`` sits at ``x = x0 + c * step``; its index in the
    item list is ``first + c`` (negative indices are padding).
    """

    y: float
    size: float
    cols: int
    first: int
    x0: float
    step: float


def _log_rows(n_items, bar_width, doubling_height, baseline, bottom_row=None,
              exact_top=False):
    """``(cols, height, square)`` rows whose tops sit exactly on a log scale."""
    # default ln2/2 * W: rows then grow by exactly one square each and
    # converge to exactly bar_width wide
    lam = (doubling_height or math.log(2) / 2 * bar_width) / math.log(2)
    if bottom_row:
        # the baseline at which a first row of ``bottom_row`` squares spans
        # exactly ``bar_width``: c * lam * ln(c / b) = W
        baseline = bottom_row * math.exp(-bar_width / (bottom_row * lam))
    if baseline <= 0:
        raise ValueError("baseline must be positive")
    if n_items <= baseline:
        raise ValueError(f"a log bar starts at baseline={baseline:.3g} items, so it "
                         f"cannot show {n_items}; use a smaller bottom_row/baseline")

    def size(k, c):
        return lam * math.log((k + c) / max(k, baseline))

    def misfit(k, c):
        return abs(math.log(c * size(k, c) / bar_width))

    # Every row is the one a full bar would have, so the staircase never
    # breaks. A partial top row is drawn as tall as the full row: the bar
    # reaches the next full-row count, and lines up with its own count on the
    # axis exactly when its top row is full (``exact_top`` gives that axis
    # height instead).
    rows, k = [], 0
    while k < n_items:
        c = 1
        while c * size(k, c) < bar_width:
            c += 1
        if c > 1 and misfit(k, c - 1) < misfit(k, c):
            c -= 1
        cols = min(c, n_items - k)
        rows.append((cols, size(k, cols if exact_top else c), size(k, c)))
        k += cols
    return rows


def _raw_rows(n_slots, bar_width, log_base, stacking="log", doubling_height=None,
              baseline=0.5, bottom_row=None, exact_top=False):
    if stacking == "log":
        return _log_rows(n_slots, bar_width, doubling_height, baseline, bottom_row,
                         exact_top)
    if stacking != "geometric":
        raise ValueError(f"stacking must be 'log' or 'geometric', not {stacking!r}")
    rows, remaining, r = [], n_slots, 0
    while remaining > 0:
        ideal = log_base ** r
        cols = min(math.floor(ideal), remaining)
        rows.append((cols, bar_width / ideal, bar_width / ideal))
        remaining -= cols
        r += 1
    return rows


def _check(stacking, item_offset):
    if stacking == "log" and item_offset:
        raise ValueError("item_offset only applies to stacking='geometric'; "
                         "with log stacking use baseline / doubling_height")


def bar_rows(n_items, *, bar_width=120, log_base=math.sqrt(2), item_offset=0,
             gutter=0, h_squeeze=1.0, stacking="log", doubling_height=None,
             baseline=0.5, bottom_row=3) -> List[Row]:
    """Rows holding at least one real item, from the bottom up.

    ``stacking``, ``doubling_height`` (px per doubling, default
    ``ln(2)/2 * bar_width`` ≈ 0.347 W) and ``baseline`` (count at the bar's bottom) are
    described in the module docstring. ``bottom_row`` (default 3: squares in
    the bottom row) overrides ``baseline`` with the one that makes that row
    exactly ``bar_width`` wide; pass ``bottom_row=None`` to set ``baseline``
    yourself; ``log_base`` and ``item_offset`` only
    apply to ``stacking="geometric"``.
    """
    if n_items <= 0:
        return []
    _check(stacking, item_offset)
    raw = _raw_rows(item_offset + n_items, bar_width, log_base, stacking,
                    doubling_height, baseline, bottom_row)
    full_height = sum(height + gutter for _, height, _ in raw) - gutter
    inset = bar_width * (1 - h_squeeze) / 2
    rows, slot, y_from_bottom = [], 0, 0.0
    for cols, height, size in raw:
        y = full_height - y_from_bottom - height
        if slot + cols > item_offset:
            if cols == 1:
                base_x0, base_step = (bar_width - size) / 2, 0.0
            else:
                base_x0, base_step = 0.0, (bar_width - size) / (cols - 1)
            centre = bar_width / 2 + (base_x0 + size / 2 - bar_width / 2) * h_squeeze
            rows.append(Row(y=y, size=size, cols=cols, first=slot - item_offset,
                            x0=centre - size / 2 - inset, step=base_step * h_squeeze))
        slot += cols
        y_from_bottom += height + gutter
    return rows


def bar_height(n_items, *, bar_width=120, log_base=math.sqrt(2), item_offset=0,
               gutter=0, stacking="log", doubling_height=None, baseline=0.5,
               bottom_row=3, _exact_top=False) -> float:
    """Visible height of a bar: full height minus the cropped padding rows.

    With ``stacking="log"`` a partial top row counts as full, so the bar is
    as tall as the next count that fills its top row; use ``axis_height`` for
    where a count sits on the axis.
    """
    if n_items <= 0:
        return 0.0
    _check(stacking, item_offset)
    raw = _raw_rows(item_offset + n_items, bar_width, log_base, stacking,
                    doubling_height, baseline, bottom_row, _exact_top)
    full_height = sum(height + gutter for _, height, _ in raw) - gutter
    crop, pad = 0.0, item_offset
    for cols, height, _ in raw:
        if pad < cols:
            break
        crop += height + gutter
        pad -= cols
    return max(0.0, full_height - crop)


def axis_height(n_items, **layout) -> float:
    """Height of the count ``n_items`` on the y-axis.

    With ``stacking="log"``, no gutter and no ``item_offset`` this is exactly
    ``doubling_height * log2(n_items / baseline)``. It equals ``bar_height``
    whenever the bar's top row is full.
    """
    return bar_height(n_items, **layout, _exact_top=True)


def item_rects(n_items, **layout):
    """``(x, y, size)`` of every real item, in item order."""
    rects = []
    for row in bar_rows(n_items, **layout):
        for c in range(row.cols):
            if 0 <= row.first + c < n_items:
                rects.append((row.x0 + c * row.step, row.y, row.size))
    return rects


def overhang(n_items, *, bar_width=120, h_squeeze=1.0, **layout) -> float:
    """Largest distance an edge item extends past either side of the bar."""
    rects = item_rects(n_items, bar_width=bar_width, h_squeeze=h_squeeze, **layout)
    if not rects:
        return 0.0
    width = bar_width * h_squeeze
    return max(0.0, -min(x for x, _, _ in rects),
               max(x + s for x, _, s in rects) - width)


def log_ticks(max_count, min_count=3):
    """1-2-5 tick values from ``min_count`` up to about ``max_count``."""
    ticks, mag = [], 1
    while True:
        for m in (1, 2, 5):
            v = m * mag
            if v > max_count * 1.1:
                return ticks
            if v >= min_count:
                ticks.append(v)
        mag *= 10
