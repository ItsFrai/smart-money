"""Tickers reach the page as HTML, so they must be filtered at the source and escaped in the UI."""

import os
import re
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import expand_universe  # noqa: E402


class TickerFilterTests(unittest.TestCase):
    def test_index_symbols(self):
        for sym in ("AAPL", "BRK-B", "GOOGL", "A"):
            self.assertTrue(expand_universe._is_index_sym(sym), sym)
        for raw in ("<img src=x onerror=alert(1)>", "AAPL\"", "TOOLONGX", "", "A B"):
            self.assertFalse(expand_universe._is_index_sym(expand_universe._clean_sym(raw)), raw)

    def test_custom_symbols_allow_crypto_pairs(self):
        self.assertTrue(expand_universe._CUSTOM_SYM_RE.match("BTC-USD"))
        self.assertIsNone(expand_universe._CUSTOM_SYM_RE.match("<SCRIPT>"))


class UiEscapingTests(unittest.TestCase):
    def test_tickers_are_escaped_in_markup(self):
        with open(os.path.join(ROOT, "web_ui.html"), encoding="utf-8") as f:
            html = f.read()
        raw = [
            (n, line.strip())
            for n, line in enumerate(html.splitlines(), 1)
            if re.search(r"\$\{(s|u|d|m)\.ticker\}", line) and ("<" in line or "data-" in line)
        ]
        self.assertEqual(raw, [], "wrap tickers in escHtml() when building HTML strings")


if __name__ == "__main__":
    unittest.main()
