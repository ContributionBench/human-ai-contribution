"""Loopback-only browser interface for one in-memory model."""

from __future__ import annotations

import json
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer

from .cases import parse_json
from .gguf import GGUFScorer, _InputError
from .pair import MAX_CHARS, influence

# A JSON-escaped supplementary character can require two six-byte escapes.
_MAX_BODY = 3 * MAX_CHARS * 12 + 1024
_CSP = (
    "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
    "connect-src 'self'; img-src data: blob:; frame-ancestors 'none'; "
    "base-uri 'none'; form-action 'none'"
)


class _Server(HTTPServer):
    """Process one request at a time, keeping the scorer on a single thread."""

    allow_reuse_address = False

    def handle_error(self, request, client_address):
        # A disconnected browser must not produce a traceback with request data.
        pass


class _Handler(BaseHTTPRequestHandler):
    # Close speculative browser connections and incomplete requests after idle time.
    timeout = 2

    def log_message(self, format, *args):
        # Even a path or a malformed request line can contain private text.
        pass

    def _send(self, status, media_type, body):
        self.close_connection = True
        self.send_response_only(status)
        self.send_header("Content-Type", media_type + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Content-Security-Policy", _CSP)
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _error(self, status, message):
        body = json.dumps({"error": message}).encode("utf-8")
        self._send(status, "application/json", body)

    def send_error(self, code, message=None, explain=None):
        # Suppress the standard HTML response that echoes malformed input.
        self._error(code, self.responses.get(code, ("Request failed",))[0])

    def _allowed(self):
        origin = self.headers.get_all("Origin", [])
        return (
            self.headers.get_all("Host", []) == [self.server.authority]
            and (
                origin == [self.server.origin] or (self.command == "GET" and not origin)
            )
            and self.headers.get("Sec-Fetch-Site", "none") in {"none", "same-origin"}
        )

    def do_GET(self):
        if not self._allowed():
            return self._error(403, "Open the local address shown in the terminal.")
        if self.path != "/":
            return self._error(404, "Unknown page.")
        self._send(200, "text/html", self.server.page)

    def do_POST(self):
        if not self._allowed():
            return self._error(403, "Use the calculator's own page.")
        if self.path != "/score":
            return self._error(404, "Unknown endpoint.")
        if (
            len(self.headers.get_all("Content-Type", [])) != 1
            or self.headers.get_content_type() != "application/json"
            or "Content-Encoding" in self.headers
        ):
            return self._error(415, "Send uncompressed JSON in UTF-8.")

        lengths = self.headers.get_all("Content-Length", [])
        if (
            "Transfer-Encoding" in self.headers
            or len(lengths) != 1
            or not lengths[0].isascii()
            or not lengths[0].isdigit()
        ):
            return self._error(400, "Provide one valid Content-Length header.")
        if len(lengths[0]) > 9 or int(lengths[0]) > _MAX_BODY:
            return self._error(413, "Request too large.")
        size = int(lengths[0])
        try:
            body = self.rfile.read(size)
        except TimeoutError:
            return self._error(408, "The request timed out.")
        if len(body) != size:
            return self._error(400, "Incomplete request.")
        try:
            data = parse_json(body.decode("utf-8"))
        except (ValueError, RecursionError):
            return self._error(400, "Expected valid UTF-8 JSON.")
        if (
            not isinstance(data, dict)
            or not {"prompt", "output"} <= data.keys()
            or data.keys() - {"prompt", "output", "baseline"}
            or any(not isinstance(text, str) for text in data.values())
        ):
            return self._error(
                400, "Send prompt, output and optional baseline as text."
            )
        if any(len(text) > MAX_CHARS for text in data.values()):
            return self._error(413, f"Limit each input to {MAX_CHARS:,} characters.")
        try:
            result = influence(
                data["prompt"],
                data["output"],
                self.server.scorer,
                baseline=data.get("baseline", ""),
            )
        except ValueError as error:
            # A custom evaluator may put private data in any exception type.
            # Only our own known text-free diagnostics can reach the page.
            if type(self.server.scorer) is GGUFScorer and isinstance(error, _InputError):
                return self._error(400, str(error))
            return self._error(
                400, "Check the input text, comparison prompt and model settings."
            )
        except Exception:  # noqa: BLE001 - a custom scorer may raise with private input
            return self._error(500, "The local model could not score these inputs.")
        try:
            response = json.dumps(result, allow_nan=False).encode("utf-8")
        except (TypeError, ValueError, OverflowError, RecursionError):
            return self._error(500, "The model returned an invalid score.")
        self._send(200, "application/json", response)


def _make_server(html: str, scorer) -> _Server:
    page = html.encode("utf-8")
    server = _Server(("127.0.0.1", 0), _Handler)
    server.authority = f"127.0.0.1:{server.server_port}"
    server.origin = "http://" + server.authority
    server.url = server.origin + "/"
    server.page = page
    server.scorer = scorer
    return server


def _open(url):
    try:
        webbrowser.open(url)
    except (webbrowser.Error, OSError):
        pass  # The printed address is available if no browser can launch.


def serve(html: str, scorer, *, open_browser=True):
    """Serve until Ctrl+C. The caller owns the model and its cleanup."""
    with _make_server(html, scorer) as server:
        print(server.url, flush=True)
        print("Press Ctrl+C to stop the calculator.", flush=True)
        if open_browser:
            # Some launchers block until the browser closes.
            threading.Thread(target=_open, args=(server.url,), daemon=True).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
