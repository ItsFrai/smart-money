import html

from tests.test_browser_smoke import _play, site  # noqa: F401 (fixture)


def test_my_rule_needs_all_four_parts_opens_all_sizes_and_says_if_the_market_part_is_met(site, tmp_path):
    got = _play(site, tmp_path, """
      at(1500, () => {
        const ok = { dca_zone: '4X DCA', dd52: -40, vol_lbl: 'v', biz: 'grow' };
        out([matchesRule(ok), ...[{ dca_zone: '3X DCA' }, { dd52: -39.9 }, { dd52: null }, { vol_lbl: 'n' }, { biz: 'exp' }]
          .map(x => matchesRule({ ...ok, ...x }))]);
        UNIVERSE.forEach((u, i) => Object.assign(u, ok, { mcap_b: 1 }, i ? {} : { biz: 'loss' }));
        $('ruleBtn').hidden = false;
        $('ruleBtn').click(); out([filteredStocks.length, UNIVERSE.length - 1, $('sizeSel').value, !$('ruleNote').hidden]);
        $('ruleBtn').click(); out([myRule, $('sizeSel').value, !!$('ruleNote').hidden]);
        out([ruleNoteHtml(-5), ruleNoteHtml(-4.9), ruleNoteHtml(undefined)]);
      });""")
    parts, on, off, notes = got
    notes = [html.unescape(n) for n in notes]
    assert parts == [True, False, False, False, False, False]
    assert on[0] == on[1] > 0 and on[2:] == ["ALL", True]
    assert off == [False, "L", True]
    assert "5.0% off" in notes[0] and "<strong>met</strong>" in notes[0]
    assert "<strong>not met</strong>" in notes[1] and "S&P" not in notes[2]
