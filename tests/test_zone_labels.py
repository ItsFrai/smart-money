"""Zone display names live in ZONE_LABEL/ZONE_SHORT; internal keys are never shown."""
import re
from pathlib import Path

HTML = (Path(__file__).resolve().parent.parent / "web_ui.html").read_text()
KEYS = ["4X DCA", "3X DCA", "2X DCA", "1X DCA", "Light Trim", "Strong Trim"]
LABELS = ["Deep discount", "Discount", "Mild discount", "Fair price", "Above usual", "Far above usual"]
SHORT = ["Deep", "Disc", "Mild", "Fair", "High", "V.High"]


def _map(name):
    m = re.search(r"const %s\s*=\s*\{(.*?)\};" % name, HTML, re.S)
    assert m, name
    return dict(re.findall(r"'([^']+)'\s*:\s*'([^']+)'", m.group(1)))


def test_label_maps_cover_all_keys():
    assert _map("ZONE_LABEL") == {**dict(zip(KEYS, LABELS)), "NEW": "Too new to judge"}  # NEW is not a zone
    assert _map("ZONE_SHORT") == {**dict(zip(KEYS, SHORT)), "NEW": "New"}


def test_no_old_zone_names_in_visible_text():
    body = re.sub(r"'(?:4X|3X|2X|1X) DCA'|'Light Trim'|'Strong Trim'", "''", HTML)
    body = re.sub(r"/\*.*?\*/", "", body, flags=re.S)
    body = re.sub(r"^\s*//.*$", "", body, flags=re.M)
    for k in KEYS:
        assert k not in body, k


