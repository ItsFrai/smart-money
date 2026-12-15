"""In-page watchlist zone alerts: the pure change finder and the banner/dot wiring, run in Node."""
import json, os, re, shutil, subprocess
import pytest

UI = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web_ui.html")
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")


def _js(body: str) -> str:
    html = open(UI, encoding="utf-8").read()
    parts = [re.search(p, html, re.M).group(0) for p in (r"^const escHtml = .*$",)]
    z0 = html.index("const ZONE_LABEL = {")
    parts.append(html[z0 : html.index("const zoneShort", z0)])
    parts.append(re.search(r"^const ZONE_DEPTH = .*$", html, re.M).group(0))
    parts.append(re.search(r"^function zoneDepth.*$", html, re.M).group(0))
    a = html.index("const WL_ZONES_KEY")
    parts.append(html[a : html.index("/* ==================== TAB SWITCHING", a)])
    parts.append(body)
    return "\n".join(parts)


def _run(body: str, payload: dict):
    r = subprocess.run(["node", "-e", _js(body)], input=json.dumps(payload), capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def _changes(prev, cur):
    return _run('const i=JSON.parse(require("fs").readFileSync(0,"utf8"));console.log(JSON.stringify(watchlistZoneChanges(i.prev,i.cur)))',
                {"prev": prev, "cur": cur})


def test_first_visit_gives_nothing():
    assert _changes(None, {"INTU": "4X DCA"}) == []


def test_move_into_deep_discount_alerts():
    assert _changes({"INTU": "2X DCA"}, {"INTU": "4X DCA"}) == [{"ticker": "INTU", "zone": "4X DCA"}]


def test_deeper_move_inside_discount_zones_alerts():
    assert _changes({"A": "3X DCA"}, {"A": "4X DCA"}) == [{"ticker": "A", "zone": "4X DCA"}]


def test_upward_or_unchanged_or_shallow_moves_are_ignored():
    assert _changes({"A": "4X DCA", "B": "3X DCA", "C": "1X DCA"}, {"A": "3X DCA", "B": "3X DCA", "C": "2X DCA"}) == []


def test_new_and_removed_tickers_are_ignored():
    assert _changes({"OLD": "1X DCA"}, {"NEW": "4X DCA"}) == []


def test_banner_dot_and_storage_end_to_end():
    body = r'''
const i = JSON.parse(require("fs").readFileSync(0, "utf8"));
const store = { sm_wl_zones: JSON.stringify(i.stored) };
global.localStorage = { getItem: k => (k in store ? store[k] : null), setItem: (k, v) => { store[k] = v; } };
const box = { hidden: true, innerHTML: '', };
const pill = { classList: { toggle: (c, on) => { pill.on = on; } } };
const btn = { addEventListener: (_, f) => { btn.f = f; } };
global.document = { getElementById: id => id === 'wlAlert' ? box : btn, querySelector: () => pill };
global.watchlistTickers = ['INTU', 'ZZZ'];
global.UNIVERSE_BY_TK = new Map([['INTU', { dca_zone: '4X DCA' }], ['ZZZ', { dca_zone: '1X DCA' }]]);
checkWatchlistAlerts();
const shown = !box.hidden, text = box.innerHTML, dot = pill.on, saved = JSON.parse(store.sm_wl_zones);
btn.f(); 
console.log(JSON.stringify({ shown, text, dot, saved, hiddenAfter: box.hidden }));
'''
    out = _run(body, {"stored": {"INTU": "2X DCA", "ZZZ": "1X DCA"}})
    assert out["shown"] and out["dot"] and out["hiddenAfter"]
    assert "INTU" in out["text"] and "Deep discount" in out["text"] and "4X" not in out["text"]
    assert out["saved"] == {"INTU": "4X DCA", "ZZZ": "1X DCA"}
