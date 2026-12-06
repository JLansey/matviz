"""Pebble chart of 18,791 mushroom photographs grouped by dominant color.

Uses the mushroom atlas data and cutouts from Z-Minor-projects/mushroom (read
only), the same color bins as its site, laid out with matviz's default true
log stacking. Writes examples/mushroom_pebble_chart.html; the docs screenshot
docs/source/images/pebble_bar_mushrooms.jpg is a capture of that page.

    .venv/bin/python examples/mushroom_pebble_chart.py
"""
import collections
import json
import re
from pathlib import Path

from matviz import pebble_bar_chart

HERE = Path(__file__).resolve().parent
MUSHROOM = HERE.parents[1] / "Z-Minor-projects" / "mushroom"
CHART_DIR = MUSHROOM / "color_analysis" / "pebble_chart"
OUT = HERE / "mushroom_pebble_chart.html"

BINS = [("black", "#33362f"), ("gray", "#92998e"), ("white", "#e9e8df"),
        ("cream", "#eee1b6"), ("beige", "#c8b08a"), ("brown", "#876343"),
        ("red", "#ba524a"), ("orange", "#da9949"), ("yellow", "#dac95e"),
        ("olive", "#929449"), ("green", "#6c9d71"), ("cyan", "#79abaa"),
        ("blue", "#718eb0"), ("purple", "#9a82b0"), ("pink", "#ce95a4")]

source = (MUSHROOM / "color_analysis" / "phylogeny_color" / "index.html").read_text()
rows = json.loads(re.search(r"const DATA=(.*);\nconst \$", source).group(1))["rows"]

by_color = collections.defaultdict(list)
for r in rows:
    color = "cream" if r["color"] == "pale neutral" else r["color"]
    by_color[color].append({
        "id": r["record_id"],
        "label": f"{r['name']} · {r['color']}",
        "link": r.get("source") or "",
        "src": str((CHART_DIR / r["cutout"]).resolve()),
    })

categories = [dict(name=c, label=c.title(), color=h, items=by_color[c])
              for c, h in BINS if by_color[c]]

pebble_bar_chart(
    categories, OUT,
    title="A palette of mushrooms",
    subtitle=f"{len(rows):,} photographs, one bar per dominant cap color",
    bar_width=150, h_squeeze=0.7, bar_gap=0, sort_desc=False,
    show_count=True, seed=42, outline_radius=0.65,
    extra_css="body { max-width: none; }",  # all 15 bars side by side
)
print(f"Wrote {OUT} ({len(rows):,} items, {len(categories)} bars)")
