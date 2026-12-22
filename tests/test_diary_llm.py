"""Tests for the diary's local model client and its date phrases."""

import json
import sys
import threading
from datetime import datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "examples"))

from diary.llm import LocalModel, ModelUnavailable  # noqa: E402
from diary.periods import find_period  # noqa: E402

NOW = datetime(2026, 12, 22, 15, 0)  # a Tuesday


@pytest.mark.parametrize(
    "question, since, until",
    [
        ("what did I do today?", (2026, 12, 22), (2026, 12, 23)),
        ("how was yesterday", (2026, 12, 21), (2026, 12, 22)),
        ("this week", (2026, 12, 21), (2026, 12, 28)),
        ("last week", (2026, 12, 14), (2026, 12, 21)),
        ("What was I worried about last month?", (2026, 11, 1), (2026, 12, 1)),
        ("this month", (2026, 12, 1), (2027, 1, 1)),
        ("last year", (2025, 1, 1), (2026, 1, 1)),
        ("the past 7 days", (2026, 12, 15), (2026, 12, 23)),
        ("how did I feel in March?", (2026, 3, 1), (2026, 4, 1)),
        ("in december 2025", (2025, 12, 1), (2026, 1, 1)),
        ("since november", (2026, 11, 1), (2026, 12, 23)),
    ],
)
def test_periods(question, since, until):
    assert find_period(question, NOW) == (datetime(*since), datetime(*until))


@pytest.mark.parametrize("question", ["how is the dog?", "I may go", "march on"])
def test_no_period(question):
    assert find_period(question, NOW) == (None, None)


def test_january_looks_back_to_december():
    assert find_period("last month", datetime(2027, 1, 5))[0] == datetime(2026, 12, 1)
    assert find_period("in december", datetime(2027, 1, 5))[0] == datetime(2026, 12, 1)


@pytest.fixture
def ollama():
    """A stand-in Ollama server that records what it receives."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            server.seen.append((self.path, body))
            status, reply = server.replies[self.path]
            self.send_response(status)
            for name, value in server.headers.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(json.dumps(reply).encode())

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    server.seen, server.headers = [], {}
    server.replies = {"/api/show": (200, {}), "/api/chat": (200, {"message": {"content": " hello "}})}
    server.url = f"http://127.0.0.1:{server.server_port}"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


def test_reply(ollama):
    assert LocalModel("m", ollama.url).reply("be kind", "hi") == "hello"
    path, body = ollama.seen[-1]
    assert path == "/api/chat"
    assert [m["content"] for m in body["messages"]] == ["be kind", "hi"]


@pytest.mark.parametrize("url", ["http://example.com", "https://localhost.example.com", "http://10.0.0.5:11434"])
def test_other_computers_are_refused(url):
    with pytest.raises(ValueError):
        LocalModel(url=url)


@pytest.mark.parametrize("model, info", [("gpt:cloud", {}), ("big:120b-cloud", {}), ("m", {"remote_host": "x"})])
def test_cloud_models_never_see_the_text(ollama, model, info):
    ollama.replies["/api/show"] = (200, info)
    with pytest.raises(ModelUnavailable, match="cloud"):
        LocalModel(model, ollama.url).reply("s", "my secret")
    assert "my secret" not in str(ollama.seen)


def test_redirects_are_not_followed(ollama):
    ollama.replies["/api/show"] = (307, {})
    ollama.headers["Location"] = "http://example.com/"
    with pytest.raises(ModelUnavailable):
        LocalModel("m", ollama.url).reply("s", "p")


def test_missing_model_and_missing_server(ollama):
    ollama.replies["/api/show"] = (404, {})
    with pytest.raises(ModelUnavailable, match="ollama pull m"):
        LocalModel("m", ollama.url).reply("s", "p")
    with pytest.raises(ModelUnavailable, match="could not reach"):
        LocalModel("m", "http://127.0.0.1:1").reply("s", "p")
