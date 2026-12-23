from __future__ import annotations

import json
import threading
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("fastapi")

from afterimage.server import app as app_module
from afterimage.server.jobs import JobRegistry


def test_stream_owns_gpu_until_producer_finishes_without_a_consumer(monkeypatch):
    entered = threading.Event()
    release = threading.Event()
    registry = JobRegistry()
    monkeypatch.setattr(app_module, "registry", registry)
    monkeypatch.setattr(app_module, "_stats_usage", lambda *_args: {"afterimage": {}})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    class Engine:
        stats = SimpleNamespace(reset=lambda: None)

        def generate_greedy(self, ids, **kwargs):
            entered.set()
            assert release.wait(5)
            kwargs["on_token"](7)
            return ids

    tokenizer = SimpleNamespace(decode=lambda _tokens, **_kwargs: "token")
    monkeypatch.setattr(
        app_module, "_prepare_generation",
        lambda _req: (Engine(), tokenizer, torch.tensor([[1]]), set(), None, 0),
    )
    request = app_module.ChatCompletionRequest(
        model="test", messages=[app_module.ChatMessage(role="user", content="hello")], stream=True
    )
    response = app_module.chat_completions(request)
    assert response.media_type == "text/event-stream"
    assert entered.wait(5)
    lane = registry._lane_lock("gpu")
    assert not lane.acquire(blocking=False)
    release.set()
    assert lane.acquire(timeout=5)
    lane.release()


def test_failed_preparation_releases_gpu_lane(monkeypatch):
    registry = JobRegistry()
    monkeypatch.setattr(app_module, "registry", registry)

    def fail(_req):
        raise RuntimeError("model failed to load")

    monkeypatch.setattr(app_module, "_prepare_generation", fail)
    request = app_module.ChatCompletionRequest(
        model="test", messages=[app_module.ChatMessage(role="user", content="hello")]
    )
    with pytest.raises(RuntimeError, match="failed to load"):
        app_module.chat_completions(request)
    lane = registry._lane_lock("gpu")
    assert lane.acquire(blocking=False)
    lane.release()


@pytest.mark.parametrize("native_stream", [True, False])
@pytest.mark.parametrize("incomplete_tail", [True, False])
def test_streaming_chat_matches_full_decode_and_reports_wall_time(
        monkeypatch, native_stream, incomplete_tail):
    from fastapi.testclient import TestClient
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    from afterimage.runtime.streaming_engine import StreamStats

    text = "\u00e9\U0001f4a1"
    pre = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    byte_tokens = pre.pre_tokenize_str(text)[0][0]
    vocab = {token: index for index, token in enumerate(dict.fromkeys(byte_tokens))}
    backend = Tokenizer(models.WordLevel(vocab))
    backend.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, clean_up_tokenization_spaces=False)
    if not native_stream:
        tokenizer = SimpleNamespace(decode=tokenizer.decode)
    output_ids = [vocab[t] for t in (byte_tokens[:-1] if incomplete_tail else byte_tokens)]
    expected = tokenizer.decode(output_ids, skip_special_tokens=True)

    class Engine:
        stats = StreamStats()

        def generate_greedy(self, ids, *, max_new_tokens, stop_token_ids, on_token=None):
            self.stats.io_seconds = self.stats.draft_seconds = 123.0
            for token in output_ids:
                if on_token:
                    on_token(token)
            return torch.cat((ids, torch.tensor([output_ids])), dim=1)

    cache = app_module._EngineCache()
    cache._sm = Engine()
    monkeypatch.setattr(app_module, "_engine_cache", cache)
    monkeypatch.setattr(app_module, "registry", JobRegistry())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(app_module, "_prepare_generation",
                        lambda _req: (cache._sm, tokenizer, torch.tensor([[0]]), set(), None, 0))
    client = TestClient(app_module.app)
    payload = {"model": "test", "messages": [{"role": "user", "content": "hello"}],
               "max_tokens": len(output_ids)}
    full = client.post("/v1/chat/completions", json=payload).json()
    streamed = client.post("/v1/chat/completions", json={**payload, "stream": True})
    events = [json.loads(line[6:]) for line in streamed.text.splitlines() if line.startswith("data: {")]
    choices = [choice for event in events for choice in event.get("choices", [])]
    assert "".join(choice["delta"].get("content", "") for choice in choices) == expected
    assert full["choices"][0]["message"]["content"] == expected
    assert choices[-1]["finish_reason"] == full["choices"][0]["finish_reason"] == "length"
    usage = next(event["usage"] for event in events if "usage" in event)
    stats = usage["afterimage"]
    assert usage["completion_tokens"] == len(output_ids)
    assert 0 <= stats["generation_wall_seconds"] <= stats["request_wall_seconds"] < stats["io_seconds"]
    assert stats["draft_seconds"] == 123.0
    assert stats["seconds_per_token"] == stats["request_wall_seconds"] / len(output_ids)
    cache._sm.stats.reset()
    assert client.get("/api/stats").json() == stats
