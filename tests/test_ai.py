"""The optional Ollama explainer, against a stand-in Ollama server."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from farmbot import ai


@pytest.fixture
def ollama():
    """A tiny server that answers like Ollama; ``state`` sets what it has
    and keeps what it was asked."""
    state = {"models": ["qwen3:4b", "gemma3:4b"], "asked": [], "answer": "<think>hmm</think>The Next button "
             "picture didn't match: retake it on Pictures."}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body):
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self._send(200, {"models": [{"name": n} for n in state["models"]]})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state["asked"].append(body)
            if body["model"] == "missing":
                self._send(404, {"error": "model \"missing\" not found, try pulling it first"})
            else:
                self._send(200, {"message": {"role": "assistant", "content": state["answer"]}})

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    state["url"] = f"127.0.0.1:{server.server_port}"  # (no http://: added)
    yield state
    server.shutdown()


def test_models_are_listed(ollama):
    assert ai.models(ollama["url"]) == ["gemma3:4b", "qwen3:4b"]


def test_the_answer_without_the_models_thinking(ollama):
    answer = ai.explain(ollama["url"], "", "ERROR Next button not found")
    assert answer == "The Next button picture didn't match: retake it on Pictures."
    [asked] = [a for a in ollama["asked"] if "messages" in a]  # (not the look at what the model can do)
    assert asked["model"] == "gemma3:4b" and asked["stream"] is False  # none picked: the first it has
    assert asked["options"]["temperature"] == 0.2
    assert asked["messages"][0]["role"] == "system" and "ERROR Next button not found" in asked["messages"][1]["content"]


def test_ollamas_own_error_is_passed_on(ollama):
    with pytest.raises(ai.AIError, match="try pulling it first"):
        ai.explain(ollama["url"], "missing", "log")


def test_no_model_downloaded(ollama):
    ollama["models"] = []
    with pytest.raises(ai.AIError, match="ollama pull"):
        ai.explain(ollama["url"], "", "log")


def test_ollama_not_running():
    with pytest.raises(ai.AIError, match="isn't answering"):
        ai.models("http://127.0.0.1:9")  # (nothing listens there)


def test_off_by_default_and_farming_never_uses_it():
    import inspect

    import farmbot.bot
    from farmbot.config import Config

    assert Config().ai.enabled is False and Config().ai.suggest_every == 0
    source = inspect.getsource(farmbot.bot)
    # (only suggestions, asked off the bot's thread by farmbot/aiadvice.py: never the model itself)
    assert "import ai\n" not in source and " ai.chat" not in source and "aicommand" not in source


def test_a_thinking_model_is_spared_its_thoughts(monkeypatch):
    from farmbot import ai

    sent = []

    def call(base, path, body, timeout):
        if path == "/api/show":
            return {"capabilities": ["completion", "thinking"] if body["model"] == "qwen3" else ["completion"]}
        sent.append(body)
        return {"message": {"content": '{"ok": true}'}}

    monkeypatch.setattr(ai, "_call", call)
    monkeypatch.setattr(ai, "_THINKERS", {})
    assert ai.chat("http://x", "qwen3", [{"role": "user", "content": "hi"}], 5, json_answer=True) == '{"ok": true}'
    assert sent[-1]["messages"][-1] == {"role": "assistant", "content": ai.NO_THOUGHTS}
    assert sent[-1]["format"] == "json" and sent[-1]["think"] is False
    ai.chat("http://x", "gemma3", [{"role": "user", "content": "hi"}], 5)
    assert sent[-1]["messages"][-1]["role"] == "user" and "format" not in sent[-1]


def _serve_once(reply: bytes) -> str:
    """A server that answers anything with ``reply``, as it is (not always HTTP)."""
    import socket

    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)

    def answer():
        with listener:
            conn, _ = listener.accept()
            with conn:
                conn.recv(65536)
                conn.sendall(reply)
    threading.Thread(target=answer, daemon=True).start()
    return f"127.0.0.1:{listener.getsockname()[1]}"


@pytest.mark.parametrize("reply", [
    b"SSH-2.0-OpenSSH_9.6\r\n",  # not HTTP at all
    b"HTTP/1.0 200 OK\r\nContent-Type: application/json\r\n\r\n[1, 2]",  # JSON, not an object
    b"HTTP/1.0 500 Oops\r\nContent-Type: application/json\r\n\r\n[\"x\"]",  # an error, not Ollama's
], ids=["not-http", "json-list", "error-list"])
def test_an_address_that_isnt_ollama_says_so(reply):
    with pytest.raises(ai.AIError, match="answer like Ollama|Ollama said: Oops"):
        ai.models(_serve_once(reply))


def test_only_web_addresses_are_asked():
    from farmbot import ai

    assert ai._url("localhost:11434", "/api/tags") == "http://localhost:11434/api/tags"
    with pytest.raises(ai.AIError, match="http"):
        ai._url("file:///C:/Windows/win.ini", "/api/tags")
