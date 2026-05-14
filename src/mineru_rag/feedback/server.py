"""Minimal HTTP server that hosts the trace editor.

Workflow:
    1. CLI calls `serve_editor(trace, payload_dir)`.
    2. Server binds to a free localhost port, prints the URL, opens browser.
    3. Operator edits the draft in the browser.
    4. Operator clicks Save → POSTs payload back.
    5. Server processes the save (diff + extract + persist), responds, shuts down.

Only one trace at a time is served — this is a single-user dev tool, not a
multi-tenant service. We use the stdlib HTTP server to avoid pulling in a
heavy framework.
"""

from __future__ import annotations

import json
import socket
import threading
import time
import webbrowser
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Callable


_STATIC_DIR = Path(__file__).parent / "static"
_EDITOR_HTML = (_STATIC_DIR / "editor.html").read_text(encoding="utf-8")


@dataclass
class EditServerResult:
    """What the editor flow ultimately returns to the caller."""

    saved: bool
    payload: dict[str, Any] | None  # raw POST body from the operator
    error: str | None = None


def _free_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def serve_editor(
    trace_id: str,
    task: str,
    claims: list[dict[str, Any]],
    evidence: list[dict[str, Any]],
    on_save: Callable[[dict[str, Any]], str],
    open_browser: bool = True,
    timeout_seconds: int = 1800,
) -> EditServerResult:
    """Run the editor UI in a browser and block until the operator saves.

    Args:
        trace_id, task, claims, evidence: payload for the UI.
        on_save: callback that receives the operator's save payload and
            returns a short status message to show in the browser.
        open_browser: pop a browser tab automatically.
        timeout_seconds: server self-terminates after this if the operator
            walks away without saving.

    Returns:
        EditServerResult — `saved=True` if the operator clicked save,
        `saved=False` if they closed the tab / timed out.
    """
    payload_json = json.dumps({"task": task, "claims": claims, "evidence": evidence})
    html = (
        _EDITOR_HTML
        .replace("__TRACE_ID__", _escape_for_html(trace_id))
        .replace("__TASK__", _escape_for_html(task))
        .replace("__PAYLOAD__", payload_json)
    )

    result_holder: dict[str, Any] = {
        "saved": False,
        "payload": None,
        "error": None,
        "message": "",
    }

    class _Handler(BaseHTTPRequestHandler):
        # Silence default access logs
        def log_message(self, *args, **kwargs):
            pass

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                body = html.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self):
            if self.path != "/save":
                self.send_response(404)
                self.end_headers()
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8")
            try:
                data = json.loads(raw)
            except Exception as e:
                self._send_json(400, {"error": f"invalid json: {e}"})
                return

            try:
                message = on_save(data)
                result_holder["saved"] = True
                result_holder["payload"] = data
                result_holder["message"] = message
                self._send_json(200, {"message": message})
            except Exception as e:
                result_holder["error"] = str(e)
                self._send_json(500, {"error": str(e)})

            # Schedule shutdown after the response flushes.
            threading.Thread(
                target=lambda: (time.sleep(0.3), httpd.shutdown()),
                daemon=True,
            ).start()

        def _send_json(self, status: int, obj: dict[str, Any]) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    port = _free_port()
    httpd = HTTPServer(("127.0.0.1", port), _Handler)

    url = f"http://127.0.0.1:{port}/"
    print(f"[edit] Editor running at {url}")
    print(f"[edit] (Save in the browser to continue; closing the tab cancels.)")

    if open_browser:
        threading.Thread(target=lambda: webbrowser.open(url), daemon=True).start()

    # Auto-shutdown after timeout
    def _timeout_kill():
        time.sleep(timeout_seconds)
        try:
            httpd.shutdown()
        except Exception:
            pass

    threading.Thread(target=_timeout_kill, daemon=True).start()

    try:
        httpd.serve_forever()
    finally:
        httpd.server_close()

    return EditServerResult(
        saved=bool(result_holder["saved"]),
        payload=result_holder["payload"],
        error=result_holder["error"],
    )


def _escape_for_html(s: str) -> str:
    return (
        s.replace("&", "&amp;")
         .replace("<", "&lt;")
         .replace(">", "&gt;")
         .replace('"', "&quot;")
         .replace("'", "&#39;")
    )