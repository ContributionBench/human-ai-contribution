"""Exercise the local calculator over real loopback sockets with a fake scorer."""

import io
import json
import socket
import threading
import unittest
from contextlib import redirect_stderr, redirect_stdout
from http.client import HTTPConnection
from unittest.mock import patch

from contributionbench import server
from contributionbench.pair import influence

_PAGE = "<!doctype html><title>Local test</title><p>测试</p>"
_PAYLOAD = {"prompt": "Write the answer", "output": "First.\nSecond."}


def _scores(prompt, units):
    return [3 if prompt else 4] * len(units)


class ServerTests(unittest.TestCase):
    def setUp(self):
        self.httpd = server._make_server(_PAGE, _scores)
        worker = threading.Thread(target=self.httpd.serve_forever, args=(0.01,))
        worker.start()
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(worker.join)
        self.addCleanup(self.httpd.shutdown)

    def request(self, method, path, body=None, headers=None):
        client = HTTPConnection(*self.httpd.server_address, timeout=4)
        try:
            client.request(method, path, body=body, headers=headers or {})
            response = client.getresponse()
            self.assertIsNone(response.getheader("Access-Control-Allow-Origin"))
            self.assertEqual(response.getheader("Cache-Control"), "no-store")
            return response.status, response.headers, response.read()
        finally:
            client.close()

    def post(self, body, *, path="/score", **changes):
        headers = {"Origin": self.httpd.origin, "Content-Type": "application/json"}
        headers.update(changes)
        headers = {k: v for k, v in headers.items() if v is not None}
        if not isinstance(body, bytes):
            body = json.dumps(body).encode()
        status, response, payload = self.request("POST", path, body, headers)
        self.assertEqual(response.get_content_type(), "application/json")
        result = json.loads(payload)
        if status != 200:
            self.assertEqual(set(result), {"error"})
            self.assertTrue(result["error"])
        return status, result

    def test_page_is_local_and_private(self):
        host, port = self.httpd.server_address
        self.assertEqual(host, "127.0.0.1")
        self.assertGreater(port, 0)
        self.assertEqual(self.httpd.url, f"http://127.0.0.1:{port}/")
        status, headers, body = self.request("GET", "/")
        self.assertEqual(status, 200)
        self.assertEqual(body.decode(), _PAGE)
        self.assertEqual(headers.get_content_type(), "text/html")
        self.assertIn("connect-src 'self'", headers["Content-Security-Policy"])
        self.assertIn("frame-ancestors 'none'", headers["Content-Security-Policy"])
        self.assertEqual(headers["Cross-Origin-Resource-Policy"], "same-origin")
        self.assertEqual(self.request("GET", "/score")[0], 404)
        self.assertEqual(self.post(_PAYLOAD, path="/")[0], 404)

    def test_preserves_text_and_uses_optional_baseline(self):
        for baseline in ("", "Use a different instruction"):
            data = {"prompt": " 任务 ", "output": "Hello.\r\n世界！  "}
            if baseline:
                data["baseline"] = baseline
            status, reply = self.post(
                json.dumps(data, ensure_ascii=False).encode(),
                **{"Content-Type": "application/json; charset=UTF-8"},
            )
            self.assertEqual(status, 200)
            self.assertEqual(reply, influence(**data, scorer=_scores))
            self.assertEqual(reply["score"], 0.0 if baseline else 0.25)

    def test_blocks_foreign_origins_and_non_json_before_scoring(self):
        with patch.object(server, "influence") as score:
            for headers in (
                {"Origin": None},
                {"Origin": "null"},
                {"Origin": "http://127.0.0.1:1"},
                {"Host": "localhost"},
                {"Sec-Fetch-Site": "cross-site"},
            ):
                with self.subTest(headers=headers):
                    self.assertEqual(self.post(_PAYLOAD, **headers)[0], 403)
            self.assertEqual(
                self.request("GET", "/", headers={"Host": "localhost"})[0], 403
            )
            self.assertEqual(
                self.post(_PAYLOAD, **{"Content-Type": "text/plain"})[0], 415
            )
            self.assertEqual(self.post(_PAYLOAD, **{"Content-Type": None})[0], 415)
            self.assertGreaterEqual(self.request("OPTIONS", "/score")[0], 400)
            score.assert_not_called()

    def test_invalid_input_is_rejected(self):
        for body in (
            b"\xff",
            b"{",
            b'{"prompt":"a","output":"b","prompt":"c"}',
            [],
            {},
            {"prompt": "abc"},
            {**_PAYLOAD, "output": 1},
            {**_PAYLOAD, "extra": "unexpected"},
            {**_PAYLOAD, "baseline": None},
            {**_PAYLOAD, "output": "\ud800"},
            {**_PAYLOAD, "prompt": "  "},
        ):
            with self.subTest(body=body):
                self.assertEqual(self.post(body)[0], 400)
        self.assertEqual(self.post(_PAYLOAD, **{"Content-Length": "-1"})[0], 400)
        self.assertEqual(self.post(b"", **{"Content-Length": "9000000"})[0], 413)

    def test_unicode_limits_include_escaped_surrogate_pairs(self):
        text = "\U0001f30e" * 20_000
        data = dict.fromkeys(("prompt", "output", "baseline"), text)
        status, reply = self.post(data)
        self.assertEqual(status, 200)
        self.assertEqual(reply["passages"][0]["text"], text)
        self.assertEqual(self.post({**_PAYLOAD, "output": "a" * 20_001})[0], 413)

    def test_errors_and_request_paths_are_not_logged(self):
        output, errors = io.StringIO(), io.StringIO()
        with redirect_stdout(output), redirect_stderr(errors):
            self.request("GET", "/?private-value")
            with patch.object(
                server, "influence", side_effect=RuntimeError("private-value")
            ):
                status, reply = self.post({**_PAYLOAD, "prompt": "private-value"})
            self.assertEqual(status, 500)
            self.assertNotIn("private-value", reply["error"])
        self.assertEqual(output.getvalue() + errors.getvalue(), "")
        self.assertEqual(self.post(_PAYLOAD)[0], 200)

    def test_idle_socket_cannot_hold_the_server(self):
        with (
            patch.object(server._Handler, "timeout", 0.1),
            socket.create_connection(self.httpd.server_address, timeout=2) as idle,
        ):
            self.assertEqual(idle.recv(1), b"")
        self.assertEqual(self.post(_PAYLOAD)[0], 200)


class LaunchTests(unittest.TestCase):
    def test_startup_prints_url_and_browser_is_optional(self):
        self.check_launch(True)
        self.check_launch(False)

    def check_launch(self, launch):
        opened = threading.Event()
        output = io.StringIO()

        def stop():
            if launch:
                self.assertTrue(opened.wait(2))
            raise KeyboardInterrupt

        with (
            patch.object(server._Server, "serve_forever", side_effect=stop),
            patch.object(
                server.webbrowser, "open", side_effect=lambda url: opened.set()
            ) as browser,
            redirect_stdout(output),
        ):
            server.serve(_PAGE, _scores, **({} if launch else {"open_browser": False}))
        url = output.getvalue().splitlines()[0]
        self.assertRegex(url, r"^http://127\.0\.0\.1:\d+/$")
        if launch:
            browser.assert_called_once_with(url)
        else:
            browser.assert_not_called()


if __name__ == "__main__":
    unittest.main()
