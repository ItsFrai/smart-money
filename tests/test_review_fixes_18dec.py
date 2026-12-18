"""18 Dec: calm one-line "Data is late" note, one-line disclaimer, 5-box scales (pure builders run in Node)."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

HTML = (Path(__file__).resolve().parent.parent / "web_ui.html").read_text(encoding="utf-8")
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")


def _node(expr: str):
    a = HTML.index("function nyNowParts()")
    b = HTML.index("function renderStaleBanner(")
    pre = 'const escHtml = s => String(s);'
    out = subprocess.run(["node", "-e", f"{pre}\n{HTML[a:b]}\nconsole.log(JSON.stringify({expr}))"],
                         capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def _kind(as_of, iso, hhmm):
    h, m = hhmm.split(":")
    return _node(f"staleBannerInfo({json.dumps(as_of)}, [], {{iso: {json.dumps(iso)}, minutes: {int(h) * 60 + int(m)}}})")


def test_one_session_behind_is_a_grey_note_the_same_evening_and_until_10am():
    # Wed 17 Dec data missing, 7 PM ET on Thu 18 Dec: close is in, build has not run yet.
    assert _kind("2026-12-17", "2026-12-18", "19:00")["kind"] == "note"
    assert _kind("2026-12-17", "2026-12-19", "09:59")["kind"] == "note"   # early next morning
    assert _kind("2026-12-17", "2026-12-18", "16:29")["kind"] == "none"   # close not final yet: nothing is late


def test_red_after_10am_or_when_two_sessions_behind():
    assert _kind("2026-12-17", "2026-12-19", "10:01")["kind"] == "late"
    assert _kind("2026-12-16", "2026-12-18", "19:00")["kind"] == "late"   # two behind
    assert _kind("", "2026-12-18", "19:00")["kind"] == "unknown"
    assert _kind("2026-12-18", "2026-12-18", "19:00")["kind"] == "none"


def test_banner_text_is_one_short_line_and_grey_note_is_calm():
    note = _node("staleBannerHtml({kind: 'note', behind: 1}, '2026-12-17')")
    late = _node("staleBannerHtml({kind: 'late', behind: 1}, '2026-12-17')")
    assert "being added" in note and "Dec 17" in note and "<br" not in note
    assert "Data is late." in late and "Dec 17" in late and "<br" not in late
    assert len(re.sub(r"<[^>]+>", "", late)) < 60
    css = HTML[HTML.index(".stale-banner { margin"):]
    assert "white-space: nowrap" in css.split("}")[0]
    assert ".stale-banner.is-note" in HTML


def test_disclaimer_is_one_line_and_keeps_its_words():
    banner = HTML[HTML.index('id="discBanner"'): HTML.index('id="btnDiscOk"')]
    assert "<br" not in banner and "Research, not advice." in banner
    assert ".disc-banner-txt { white-space: nowrap" in HTML


def test_fear_card_uses_five_box_scales_on_tokens_only():
    h = _market({"sentiment": {"now": {"score": 19, "label": "Extreme Fear", "vix": 23.8}}, "breadth": {"above_50d_pct": 26.0}})
    assert h.count('class="mk-seg"') == 3 and h.count("<i") == 15 and h.count('<i class="on"') == 3
    assert "#" not in "".join(re.findall(r'style="[^"]*"', h)) and "rgb" not in h
    # score 19 -> first box (extreme fear = red); VIX 23.8 -> third box; breadth 26% -> second box
    boxes = [re.findall(r"<i( class=\"on\")?", seg) for seg in re.findall(r'<span class="mk-seg".*?</span>', h)]
    assert [b.index(' class="on"') for b in boxes] == [0, 2, 1]


def _market(p):
    a = HTML.index("const MK_IDX")
    b = HTML.index("function renderMarketStrip(")
    pre = "\n".join(re.search(pat, HTML, re.M).group(0) for pat in (r"^const isNum = .*$",))
    pre += "\nconst escHtml = s => String(s); const zoneLabel = z => z; const ZONE_TEXT = {};"
    out = subprocess.run(["node", "-e", pre + "\n" + HTML[a:b] + f"\nconsole.log(JSON.stringify(marketStripHtml({json.dumps(p)})))"],
                         capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def test_volatile_only_is_a_choice_in_the_sort_dropdown_not_a_pill():
    sel = HTML[HTML.index('id="sortSel"'): HTML.index("</select>", HTML.index('id="sortSel"'))]
    assert '<option value="volatile">Volatile only</option>' in sel
    assert 'data-f="VOL"' not in HTML
    assert "sortKey === 'volatile' && u.vol_lbl !== 'v'" in HTML
    assert "sortKey === 'discount' || sortKey === 'volatile'" in HTML


def test_got_it_can_hide_the_disclaimer_banner():
    # 18 Dec bug: a later `.disc-banner { display: flex }` made the banner permanent. Only `.open` may set display.
    rules = re.findall(r"(?m)^\.disc-banner\s*\{[^}]*\}", HTML)
    assert "display: none" in rules[0]                       # hidden by default
    assert all("display" not in r for r in rules[1:])        # later restyles never set display
    assert ".disc-banner.open { display: flex; }" in HTML
