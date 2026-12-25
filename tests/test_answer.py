"""The answer: which text the model sees, who writes the dates, and every way to bring a model."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from freshness import answer, llm
from freshness.data import FOREVER, Passage

TODAY = "2026-12-25"
OLD = Passage("wage@2024", "wage", "Wage law", "1) The hourly rate is £11.44.", "2024-04-01", "2025-04-01")
NEW = Passage("wage@2025", "wage", "Wage law", "1) The hourly rate is £12.21.", "2025-04-01", FOREVER)
QUESTION = "What is the hourly rate?"


@pytest.fixture
def server(monkeypatch, tmp_path):
    """A fake provider that speaks both APIs and remembers what it was sent."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            path = self.path.partition("?")[0]
            key = self.headers["x-api-key"] or self.headers["Authorization"].removeprefix("Bearer ")
            fake.seen.append((path, key, body))
            text = fake.output if isinstance(fake.output, str) else json.dumps(fake.output)
            message = {"role": "assistant", "content": text}
            reply = {
                "/v1/chat/completions": {
                    "id": "x",
                    "object": "chat.completion",
                    "created": 0,
                    "model": "m",
                    "choices": [{"index": 0, "finish_reason": fake.stop or "stop", "message": message}],
                },
                "/v1/messages": {
                    "id": "msg",
                    "type": "message",
                    "role": "assistant",
                    "model": "m",
                    "content": [{"type": "text", "text": text}],
                    "stop_reason": fake.stop or "end_turn",
                    "stop_sequence": None,
                    "usage": {"input_tokens": 10, "output_tokens": 5},
                },
            }[path]
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(reply).encode())

        def log_message(self, *_):
            pass

    fake = HTTPServer(("127.0.0.1", 0), Handler)
    fake.seen, fake.stop, fake.output = [], None, {"passage": 2, "answer": "It is £12.21."}
    fake.url = f"http://127.0.0.1:{fake.server_port}"
    threading.Thread(target=fake.serve_forever, daemon=True).start()
    monkeypatch.chdir(tmp_path)  # no .env here
    for name in ("LLM_PROVIDER", "LLM_MODEL", "OPENAI_BASE_URL", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    monkeypatch.setenv("OLLAMA_BASE_URL", fake.url + "/v1")
    yield fake
    fake.shutdown()
    fake.server_close()


@pytest.mark.parametrize(
    ("file", "path", "key", "model"),
    [
        ("", "/v1/chat/completions", "ollama", "qwen3.5:4b"),
        (
            "LLM_PROVIDER=openai\nLLM_MODEL=mine\nOPENAI_BASE_URL={url}/v1\nOPENAI_API_KEY=secret",
            "/v1/chat/completions",
            "secret",
            "mine",
        ),
        (
            "LLM_PROVIDER=anthropic\nANTHROPIC_API_KEY=secret\nANTHROPIC_BASE_URL={url}",
            "/v1/messages",
            "secret",
            "claude-opus-5-6",
        ),
    ],
)
def test_every_way_to_bring_a_model(server, monkeypatch, tmp_path, file, path, key, model):
    for line in file.splitlines():  # set and delete, so that monkeypatch also takes away what .env adds
        monkeypatch.setenv(line.partition("=")[0], "")
        monkeypatch.delenv(line.partition("=")[0])
    (tmp_path / ".env").write_text(file.replace("{url}", server.url))
    reply = answer.read(llm.connect(), QUESTION, [OLD, NEW], TODAY)
    assert (reply.text, reply.source) == ("It is £12.21.", NEW)
    ((seen_path, seen_key, body),) = server.seen
    assert (seen_path, seen_key, body["model"]) == (path, key, model)


def test_wrong_settings_are_explained(server, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openal")
    with pytest.raises(llm.LLMError, match="expected one of ollama, openai, anthropic"):
        llm.connect()
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    with pytest.raises(llm.LLMError, match="LLM_MODEL"):
        llm.connect()


@pytest.mark.parametrize(("output", "stop"), [("It is £12.21.", None), ({"passage": 1}, "length")])
def test_an_unusable_reply_is_an_error(server, output, stop):
    server.output, server.stop = output, stop
    with pytest.raises(llm.LLMError):
        answer.read(llm.connect(), QUESTION, [OLD, NEW], TODAY)


@pytest.mark.parametrize("number", [0, 3, -1])
def test_a_passage_that_was_not_shown_is_no_source(server, number):
    server.output = {"passage": number, "answer": "The documents do not answer the question."}
    assert answer.read(llm.connect(), QUESTION, [OLD, NEW], TODAY).source is None


def test_without_passages_no_model_is_asked():
    assert answer.read(None, QUESTION, [], TODAY).source is None


def test_the_prompt_says_when_a_passage_was_valid_only_if_asked():
    system, user = answer.prompt(QUESTION, [OLD, NEW], TODAY, dates=True)
    assert "valid from 1 April 2024 until 1 April 2025" in user and answer.DATES in system
    system, user = answer.prompt(QUESTION, [OLD, NEW], TODAY, dates=False)
    assert "valid from" not in user and answer.DATES not in system
    assert "£11.44" in user and "Today is 25 December 2026" in user


def test_history_names_the_change_before_and_after():
    assert answer.history(QUESTION, NEW, [NEW, OLD]) == [
        "Changed on 1 April 2025. Before: 1) The hourly rate is £11.44."
    ]
    assert answer.history(QUESTION, OLD, [NEW, OLD]) == [
        "Changed again on 1 April 2025. Since then: 1) The hourly rate is £12.21."
    ]


def test_a_long_passage_is_cut_around_the_clause_that_fits():
    text = " ".join(f"{i}) Filler number {i} about nothing." for i in range(1, 60))
    text = text.replace("Filler number 30", "The hourly rate is £9 and filler number 30")
    cut = answer.excerpt(text, QUESTION, 300)
    assert "hourly rate is £9" in cut and len(cut) < 310 and cut.startswith("… ") and cut.endswith(" …")
    assert answer.excerpt("Short.", QUESTION, 300) == "Short."


@pytest.mark.parametrize(
    ("said", "fact", "right"),
    [
        ("It is £8.", "£8.00", True),
        ("The rate is 13.8 percent.", "13.8 per cent", True),
        ("You have 3 months.", "three months", True),
        ("You have 3 weeks.", "three months", False),
        ("£1,000,000", "£1 million", True),
        ("It is £12.71 per hour.", "£12.21", False),
        ("It must be given by the beginning of the employment.", "beginning of the employment", True),
        ("After 48 hours.", "48 hours", True),
    ],
)
def test_a_fact_counts_in_any_spelling(said, fact, right):
    assert answer.states(said, fact) is right
