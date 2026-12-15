"""Design A tokens in web_ui.html: every zone has a colour, text pairs meet WCAG AA in light and dark, no old neon or mono font."""
import re
from pathlib import Path

HTML = (Path(__file__).resolve().parent.parent / "web_ui.html").read_text(encoding="utf-8")


def _block(selector):
    i = HTML.index(selector + " {")
    return HTML[i : HTML.index("\n}", i)]


def _tokens(selector):
    return dict(re.findall(r"(--[\w-]+):\s*(#[0-9A-Fa-f]{6})", _block(selector)))


def _lum(h):
    c = [int(h[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    c = [x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in c]
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


def ratio(a, b):
    la, lb = sorted((_lum(a), _lum(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


LIGHT, DARK = _tokens(":root"), _tokens('[data-theme="dark"]')
ZONES = ["deep", "disc", "mild", "fair", "above", "far"]


def test_every_zone_has_fill_tint_text_colours_in_both_themes():
    for t in (LIGHT, DARK):
        for z in ZONES:
            for p in ("--z-", "--zt-", "--on-"):
                assert p + z in t, (p, z)
            assert f"--z-{z}-tint" in t
    keys = re.search(r"const ZONE_KEYS = \[(.*?)\];", HTML).group(1)
    assert keys.count("'") == 12  # six internal zone keys


def test_text_pairs_are_at_least_4_5_to_1_in_both_themes():
    for name, t in (("light", LIGHT), ("dark", DARK)):
        pairs = [("--ink", "--paper"), ("--ink", "--card"), ("--ink-2", "--paper"), ("--ink-2", "--card"),
                 ("--link", "--card"), ("--link", "--link-tint"), ("--warn-text", "--warn-tint"), ("--warn-text", "--card"),
                 ("--on-ink", "--ink")]
        pairs += [(f"--on-{z}", f"--z-{z}") for z in ZONES]
        pairs += [(f"--zt-{z}", "--card") for z in ZONES]
        pairs += [(f"--zt-{z}", "--paper") for z in ZONES]
        for fg, bg in pairs:
            assert ratio(t[fg], t[bg]) >= 4.5, (name, fg, bg, round(ratio(t[fg], t[bg]), 2))


def test_zone_fills_are_distinct_in_lightness_not_just_hue():
    for t in (LIGHT, DARK):
        lums = [round(_lum(t[f"--z-{z}"]), 3) for z in ZONES]
        assert len(set(lums)) == 6


def test_no_neon_old_colours_or_mono_font_left():
    for bad in ("#00FF66", "#FF2E4C", "#00D4FF", "JetBrains", "'Inter'"):
        assert bad.lower() not in HTML.lower(), bad
    assert "Schibsted+Grotesk" in HTML


def test_dark_theme_follows_the_system_and_can_be_switched():
    assert "prefers-color-scheme: dark" in HTML and "sm_theme" in HTML
    assert 'id="btnTheme"' in HTML


def test_no_visible_font_size_under_13px():
    for m in re.finditer(r"font-size:\s*(\d+(?:\.\d+)?)px", HTML):
        assert float(m.group(1)) >= 13, m.group(0)


def test_accessibility_polish_rules_present():
    assert ":focus-visible { outline: 3px solid var(--link)" in HTML
    assert "prefers-reduced-motion: reduce" in HTML
    assert ".seg-btn { min-height: 44px; }" in HTML


def test_candle_and_overlay_colours_are_visible_on_the_chart_background():
    for name, t in (("light", LIGHT), ("dark", DARK)):
        for k in ("--up", "--down", "--ov-fib", "--ov-shelf"):
            assert ratio(t[k], t["--card"]) >= 3.0, (name, k, round(ratio(t[k], t["--card"]), 2))
        assert t["--up"] != t["--down"] and t["--down"] != t["--warn"]
