"""The shared site lives at stocksonsale.pages.dev and must not show the owner's GitHub account."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_nothing_published_names_the_github_account():
    for f in ("web_ui.html", "share_pages.py", "legal/legal.html", "legal/404.html"):
        assert "itsfrai" not in (ROOT / f).read_text(encoding="utf-8").lower(), f
    assert 'k != "repo_url"' in (ROOT / "build_static_site.py").read_text(encoding="utf-8")


def test_one_legal_link_and_both_policies_behind_it():
    page = (ROOT / "web_ui.html").read_text(encoding="utf-8")
    assert '<a href="legal.html">Legal</a>' in page and "terms.html" not in page and "privacy.html" not in page
    legal = (ROOT / "legal" / "legal.html").read_text(encoding="utf-8")
    assert all(f'id="{i}"' in legal for i in ("disclaimer", "terms", "privacy"))


def test_both_deploy_modes_publish_the_same_extra_files():
    wf = (ROOT / ".github" / "workflows" / "update_site.yml").read_text(encoding="utf-8")
    assert "cp legal/legal.html legal/404.html legal/share.png legal/icon.png docs/" in wf
    assert "wrangler pages deploy site --project-name=stocksonsale" in wf


def test_page_source_does_not_name_the_owner_or_the_old_brand():
    # Comments too: anyone can read the source.
    for f in ("web_ui.html", "legal/legal.html", "legal/404.html"):
        text = (ROOT / f).read_text(encoding="utf-8").lower()
        assert "fraidoon" not in text and "smartmoney" not in text, f
