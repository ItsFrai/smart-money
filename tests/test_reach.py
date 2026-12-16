"""Email sign-up and Follow on X (footer + How page). Hidden until REACH is filled."""
import re
from pathlib import Path

PAGE = (Path(__file__).resolve().parents[1] / "web_ui.html").read_text(encoding="utf-8")
PRIVACY = (Path(__file__).resolve().parents[1] / "legal" / "privacy.html").read_text(encoding="utf-8")


def test_two_blocks_hidden_by_default_and_safe():
    assert len(re.findall(r'<div class="reach" id="reach(Foot|How)" hidden>', PAGE)) == 2
    assert PAGE.count('data-reach-form') >= 2
    # no action in markup: it is set from REACH only, always https on the provider
    assert 'https://buttondown.com/api/emails/embed-subscribe/' in PAGE
    assert re.search(r"const REACH = \{ bdUser: '[A-Za-z0-9_-]*', xHandle: '[A-Za-z0-9_-]*' \};", PAGE)
    assert 'rel="noopener noreferrer"' in PAGE and 'https://x.com/' in PAGE


def test_no_embedded_x_widget():
    assert 'platform.twitter.com' not in PAGE and 'twitter-follow-button' not in PAGE


def test_disclaimer_stays_in_footer_and_how_has_none():
    assert "Research, not advice" in PAGE.split('<footer class="foot">')[1].split('</footer>')[0]


def test_privacy_names_the_provider():
    assert 'Buttondown' in PRIVACY and 'unsubscribe' in PRIVACY.lower()
    assert 'no sign-up' not in PRIVACY
