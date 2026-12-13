"""Request guards on the local server (web_app.py)."""

import http.client
import json
import os
import sys
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import web_app  # noqa: E402


class _StubState:
    """Just enough of AppState for the POST routes, with the real watchlist code."""

    load_watchlist = web_app.AppState.load_watchlist
    save_watchlist = web_app.AppState.save_watchlist

    def __init__(self):
        self.lock = threading.Lock()
        self.loaded_at = "test"
        self.cloud_mode = False
        self.refresh_state = {"running": False}
        self.refresh_calls = []

    def trigger_refresh(self, force_valuations=False, bypass_cooldown=False):
        self.refresh_calls.append(force_valuations)
        return {"running": True}


class _ServerCase(unittest.TestCase):
    local_only = True

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self._old_path = web_app.WATCHLIST_PATH
        web_app.WATCHLIST_PATH = os.path.join(self.tmp.name, "watchlist.json")
        self.state = _StubState()
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), web_app.make_handler(self.state, local_only=self.local_only))
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        web_app.WATCHLIST_PATH = self._old_path
        self.tmp.cleanup()

    def request(self, method, path, body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        hdrs = {"Host": f"127.0.0.1:{self.port}"}
        hdrs.update(headers or {})
        data = body.encode() if isinstance(body, str) else body
        conn.request(method, path, body=data, headers=hdrs)
        resp = conn.getresponse()
        payload = resp.read().decode()
        conn.close()
        return resp.status, payload

    def post_json(self, path, obj, **extra):
        headers = {"Content-Type": "application/json"}
        headers.update(extra)
        return self.request("POST", path, json.dumps(obj), headers)


class LocalServerTests(_ServerCase):
    def test_same_origin_json_post_saves_valid_tickers_only(self):
        status, body = self.post_json(
            "/api/watchlist",
            {"tickers": ["aapl", "<img src=x onerror=alert(1)>", "BTC-USD", "BRK.B"]},
            Origin=f"http://127.0.0.1:{self.port}",
        )
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["tickers"], ["AAPL", "BTC-USD", "BRK.B"])

    def test_text_plain_post_is_refused(self):
        # A plain HTML form or no-cors fetch from another site can only send this kind.
        status, _ = self.request("POST", "/api/watchlist", '{"tickers":["X"]}', {"Content-Type": "text/plain"})
        self.assertEqual(status, 415)
        self.assertFalse(os.path.exists(web_app.WATCHLIST_PATH))

    def test_cross_origin_post_is_refused(self):
        status, _ = self.post_json("/api/refresh", {"force_valuations": True}, Origin="https://evil.example")
        self.assertEqual(status, 403)
        self.assertEqual(self.state.refresh_calls, [])

    def test_oversized_body_is_refused(self):
        status, _ = self.request(
            "POST", "/api/watchlist", "x",
            {"Content-Type": "application/json", "Content-Length": str(web_app.MAX_BODY_BYTES + 1)},
        )
        self.assertEqual(status, 413)

    def test_foreign_host_header_is_refused(self):
        # DNS rebinding: a page on evil.example resolves to 127.0.0.1 but keeps its Host header.
        status, _ = self.request("GET", "/healthz", headers={"Host": "evil.example:8765"})
        self.assertEqual(status, 403)

    def test_local_refresh_may_force(self):
        status, _ = self.post_json("/api/refresh", {"force_valuations": True})
        self.assertEqual(status, 200)
        self.assertEqual(self.state.refresh_calls, [True])

    def test_unknown_path_is_404_not_a_file(self):
        for path in ("/../../etc/passwd", "/web_app.py", "/data/watchlist.json"):
            with self.subTest(path=path):
                status, _ = self.request("GET", path)
                self.assertEqual(status, 404)


class NetworkServerTests(_ServerCase):
    local_only = False

    def test_watchlist_writes_are_refused(self):
        status, _ = self.post_json("/api/watchlist", {"tickers": ["AAPL"]})
        self.assertEqual(status, 403)
        self.assertFalse(os.path.exists(web_app.WATCHLIST_PATH))

    def test_refresh_cannot_force_full_scrape(self):
        status, _ = self.post_json("/api/refresh", {"force_valuations": True})
        self.assertEqual(status, 200)
        self.assertEqual(self.state.refresh_calls, [False])


class HostHelperTests(unittest.TestCase):
    def test_loopback_detection(self):
        for host in ("127.0.0.1", "localhost", "::1", "[::1]", "127.0.0.2"):
            self.assertTrue(web_app.is_loopback_host(host), host)
        for host in ("0.0.0.0", "192.168.1.5", "example.com", ""):
            self.assertFalse(web_app.is_loopback_host(host), host)


if __name__ == "__main__":
    unittest.main()
