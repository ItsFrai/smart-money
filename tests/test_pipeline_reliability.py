"""Pipeline reliability: stale-only gate result, live freshness check, workflow wiring, cron worker."""

import json
import os
import shutil
import subprocess
import sys
import textwrap
from datetime import datetime, timezone

import pytest
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import quality_gate  # noqa: E402
import site_freshness  # noqa: E402
from quality_gate import EXIT_FAILED, EXIT_STALE_ONLY, check_bootstrap, is_stale_only  # noqa: E402
from tests.test_quality_gate import _good_bootstrap  # noqa: E402

SUN = datetime(2026, 12, 13, 20, 0, tzinfo=timezone.utc)  # Fri 11 Dec is the last completed session


def _wf(name):
    with open(os.path.join(ROOT, ".github", "workflows", name), encoding="utf-8") as f:
        return yaml.safe_load(f)


# --- gate result split --------------------------------------------------------------------
def test_stale_only_is_recognised():
    boot = _good_bootstrap()
    boot["macro"]["as_of"] = boot["pulse"]["as_of"] = "2026-12-10"
    reasons, _ = check_bootstrap(json.dumps(boot), 1000, now=SUN)
    assert reasons and is_stale_only(reasons)


def test_stale_plus_another_failure_is_not_stale_only():
    boot = _good_bootstrap()
    boot["macro"]["as_of"] = boot["pulse"]["as_of"] = "2026-12-10"
    boot["directory"] = boot["directory"][:100]  # coverage broken too
    reasons, _ = check_bootstrap(json.dumps(boot), 1000, now=SUN)
    assert any("stale" in r for r in reasons) and not is_stale_only(reasons)


def test_bad_coverage_alone_is_not_stale_only():
    boot = _good_bootstrap()
    boot["directory"] = boot["directory"][:100]
    reasons, _ = check_bootstrap(json.dumps(boot), 1000, now=SUN)
    assert reasons and not is_stale_only(reasons)


def test_open_session_is_refused_as_waiting():
    # Wed 16 Dec 2026, 3:50 PM ET: the session is still open, so the last completed one is 15 Dec.
    now = datetime(2026, 12, 16, 20, 50, tzinfo=timezone.utc)
    boot = _good_bootstrap()
    boot["macro"]["as_of"] = boot["pulse"]["as_of"] = "2026-12-16"
    reasons, _ = check_bootstrap(json.dumps(boot), 1000, now=now)
    assert any(r.startswith(quality_gate.UNFINISHED_PREFIX) for r in reasons)
    assert is_stale_only(reasons)


def test_closed_session_passes_and_off_hours_are_fine():
    boot = _good_bootstrap()
    boot["macro"]["as_of"] = boot["pulse"]["as_of"] = "2026-12-16"
    after_close = datetime(2026, 12, 16, 22, 40, tzinfo=timezone.utc)  # 5:40 PM ET
    assert check_bootstrap(json.dumps(boot), 1000, now=after_close)[0] == []
    boot["macro"]["as_of"] = boot["pulse"]["as_of"] = "2026-12-11"
    assert check_bootstrap(json.dumps(boot), 1000, now=SUN)[0] == []  # weekend, Friday is final


def test_unfinished_plus_real_failure_stays_red():
    now = datetime(2026, 12, 16, 20, 50, tzinfo=timezone.utc)
    boot = _good_bootstrap()
    boot["macro"]["as_of"] = boot["pulse"]["as_of"] = "2026-12-16"
    boot["directory"] = boot["directory"][:100]
    reasons, _ = check_bootstrap(json.dumps(boot), 1000, now=now)
    assert reasons and not is_stale_only(reasons)


def test_main_exit_codes(tmp_path, monkeypatch):
    monkeypatch.setattr(quality_gate, "_load_cache_inputs", lambda d: (None, None, None))
    monkeypatch.setenv("GATE_NOW", SUN.isoformat())
    good = _good_bootstrap()
    p = tmp_path / "b.json"
    p.write_text(json.dumps(good))
    assert quality_gate.main(str(p)) == 0
    good["macro"]["as_of"] = good["pulse"]["as_of"] = "2026-12-10"
    p.write_text(json.dumps(good))
    assert quality_gate.main(str(p)) == EXIT_STALE_ONLY == 3
    good["directory"] = good["directory"][:100]
    p.write_text(json.dumps(good))
    assert quality_gate.main(str(p)) == EXIT_FAILED == 1


def test_strict_gate_default_stays_zero():
    wf = open(os.path.join(ROOT, ".github", "workflows", "update_site.yml"), encoding="utf-8").read()
    assert "GATE_MAX_STALE_SESSIONS: ${{ vars.GATE_MAX_STALE_SESSIONS || '0' }}" in wf


# --- live freshness check ------------------------------------------------------------------
def test_freshness_judge():
    assert site_freshness.judge({"macro": {"as_of": "2026-12-11"}}, SUN)[0] == site_freshness.EXIT_FRESH
    assert site_freshness.judge({"macro": {"as_of": "2026-12-10"}}, SUN)[0] == site_freshness.EXIT_STALE
    assert site_freshness.judge({"macro": {}}, SUN)[0] == site_freshness.EXIT_ERROR


def test_freshness_main_reads_a_file(tmp_path):
    p = tmp_path / "b.json"
    p.write_text(json.dumps({"macro": {"as_of": "2000-01-03"}}))
    assert site_freshness.main(str(p)) == site_freshness.EXIT_STALE
    assert site_freshness.main(str(tmp_path / "missing.json")) == site_freshness.EXIT_ERROR


def test_never_go_backwards(tmp_path):
    old = {"macro": {"as_of": "2026-12-10"}}
    new = {"macro": {"as_of": "2026-12-11"}}
    assert site_freshness.older_than_live(old, new)
    assert not site_freshness.older_than_live(new, old)
    assert not site_freshness.older_than_live(new, new)
    assert site_freshness.older_than_live({"macro": {}}, new)
    local, live = tmp_path / "local.json", tmp_path / "live.json"
    local.write_text(json.dumps(old))
    live.write_text(json.dumps(new))
    assert site_freshness.check_not_older(str(local), str(live)) == site_freshness.EXIT_OLDER
    local.write_text(json.dumps(new))
    assert site_freshness.check_not_older(str(local), str(live)) == 0
    # live site unreadable: do not block
    assert site_freshness.check_not_older(str(local), str(tmp_path / "gone.json")) == 0


# --- workflow wiring -----------------------------------------------------------------------
def test_update_site_waiting_does_not_commit_or_deploy():
    wf = _wf("update_site.yml")
    jobs = wf["jobs"]
    build = jobs["build"]
    assert "waiting" in build["outputs"]
    gate = [s for s in build["steps"] if "quality_gate.py" in s.get("run", "")][0]
    assert gate["id"] == "gate"
    assert "3" in gate["run"]
    for j in ("commit-data", "deploy"):
        assert "waiting" in jobs[j]["if"], j
    # nothing after the gate may run when we are only waiting
    names = [s.get("name", "") for s in build["steps"]]
    after = build["steps"][names.index(gate["name"]) + 1 :]
    assert after and all("waiting" in s.get("if", "") for s in after)


def test_update_site_release_asset_backup():
    wf = _wf("update_site.yml")
    assert "publish-site-data" in wf["jobs"]
    job = wf["jobs"]["publish-site-data"]
    assert job["permissions"] == {"contents": "write"}
    text = open(os.path.join(ROOT, ".github", "workflows", "update_site.yml"), encoding="utf-8").read()
    assert "site-data-latest" in text and "gh release download" in text


def test_update_site_skips_when_already_fresh():
    wf = _wf("update_site.yml")
    assert "check-fresh" in wf["jobs"]
    assert wf["jobs"]["build"]["needs"] == "check-fresh"
    assert "fresh" in wf["jobs"]["build"]["if"]


def test_every_third_party_action_stays_pinned():
    for name in ("update_site.yml", "site_watch.yml"):
        text = open(os.path.join(ROOT, ".github", "workflows", name), encoding="utf-8").read()
        for line in text.splitlines():
            if "uses:" in line and "@" in line:
                assert len(line.split("@")[1].split()[0]) == 40, line


def test_site_watch_workflow():
    wf = _wf("site_watch.yml")
    assert wf["jobs"]["watch"]["permissions"] == {"contents": "read", "issues": "write"}


# --- outside scheduler (Cloudflare Worker) ---------------------------------------------------
@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node")
def test_cron_worker_dispatches_workflow(tmp_path):
    script = textwrap.dedent(
        """
        const w = require(process.argv[2]);
        const calls = [];
        global.fetch = async (url, opts) => { calls.push({url, opts}); return {ok: true, status: 204, text: async () => ""}; };
        (async () => {
          await w.scheduled({}, {GITHUB_TOKEN: "tok"}, {waitUntil: (p) => p});
          console.log(JSON.stringify(calls));
        })();
        """
    )
    f = tmp_path / "run.js"
    f.write_text(script)
    out = subprocess.run(["node", str(f), os.path.join(ROOT, "ops", "cron-worker.js")], capture_output=True, text=True, check=True)
    calls = json.loads(out.stdout)
    assert len(calls) == 1
    assert calls[0]["url"] == "https://api.github.com/repos/ItsFrai/smart-money/actions/workflows/update_site.yml/dispatches"
    assert calls[0]["opts"]["method"] == "POST"
    assert calls[0]["opts"]["headers"]["Authorization"] == "Bearer tok"
    body = json.loads(calls[0]["opts"]["body"])
    assert body["ref"] == "main" and body["inputs"] == {"only_if_stale": "true"}
