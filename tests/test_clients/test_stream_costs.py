"""A streamed call is priced as the same reply unstreamed.

Each reply is read three ways, by the sync and the async client: whole, as a
stream the caller reads (``stream=True``), and as a stream unillm reads whole
and reassembles (``stream_transport``). The provider is replaced at LiteLLM's
HTTP handler, so each reply passes through LiteLLM's own parsing, and nothing
leaves the process.
"""

from __future__ import annotations

import contextlib
from json import loads
from typing import Iterator
from unittest.mock import patch

import httpx
import pytest
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from pydantic import SecretStr

import unillm
from unillm.clients import uni_llm
from unillm.settings import SETTINGS

from . import anthropic_stream, openrouter_stream
from .fake_transport import PLACEHOLDER_KEY

# Claude Opus 4.8: $5/M input, $0.50/M cache reads, $6.25/M five-minute and
# $10/M one-hour cache writes, $25/M output.
CLAUDE_COST = 50 * 5e-6 + 2000 * 5e-7 + 300 * 6.25e-6 + 700 * 1e-5 + 20 * 2.5e-5

OPENROUTER_WHOLE = {
    "id": "gen-whole",
    "object": "chat.completion",
    "created": 0,
    "model": openrouter_stream.MODEL,
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": openrouter_stream.CONTENT},
            "finish_reason": "stop",
        },
    ],
    "usage": openrouter_stream.USAGE,
}

# The endpoint, its reply whole and streamed, and what the reply costs.
REPLIES = {
    "claude": (
        "claude-4.8-opus@anthropic",
        anthropic_stream.WHOLE,
        anthropic_stream.sse(anthropic_stream.CUMULATIVE),
        CLAUDE_COST,
    ),
    "claude-output-only-delta": (
        "claude-4.8-opus@anthropic",
        anthropic_stream.WHOLE,
        anthropic_stream.sse(anthropic_stream.OUTPUT_ONLY),
        CLAUDE_COST,
    ),
    # OpenRouter's charged cost, which its stream reports on its last event.
    "openrouter": (
        "openai/gpt-5.6-sol@openrouter",
        OPENROUTER_WHOLE,
        openrouter_stream.sse(openrouter_stream.EVENTS),
        openrouter_stream.COST,
    ),
}
MODES = {
    "whole": {},
    "stream": {"stream": True},
    "stream_transport": {"stream_transport": True},
}


@contextlib.contextmanager
def provider(whole: dict, streamed: bytes) -> Iterator[None]:
    """Answer a streamed request with *streamed* and any other with *whole*."""

    def answer(url: str, data: str | None, json: dict | None) -> httpx.Response:
        body = loads(data) if data is not None else json
        request = httpx.Request("POST", url)
        if body.get("stream"):
            return httpx.Response(
                200,
                content=streamed,
                headers={"content-type": "text/event-stream"},
                request=request,
            )
        return httpx.Response(200, json=whole, request=request)

    def sync_post(self, url, data=None, json=None, **_):  # noqa: A002
        return answer(url, data, json)

    async def post(self, url, data=None, json=None, **_):  # noqa: A002
        return answer(url, data, json)

    with (
        patch.object(SETTINGS, "ANTHROPIC_API_KEY", SecretStr(PLACEHOLDER_KEY)),
        patch.object(SETTINGS, "OPENROUTER_API_KEY", SecretStr(PLACEHOLDER_KEY)),
        patch.object(HTTPHandler, "post", sync_post),
        patch.object(AsyncHTTPHandler, "post", post),
    ):
        yield


@pytest.fixture(autouse=True)
def _no_gateway(monkeypatch):
    monkeypatch.delenv("UNILLM_LLM_GATEWAY_URL", raising=False)
    monkeypatch.delenv("UNILLM_LLM_GATEWAY_KEY", raising=False)
    monkeypatch.delenv(uni_llm.STREAM_IDLE_ENV, raising=False)


@pytest.fixture
def llm_events():
    captured: list = []
    unillm.set_llm_event_hook(captured.append)
    yield captured
    unillm.set_llm_event_hook(None)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("reply", REPLIES.values(), ids=REPLIES)
def test_the_sync_client_prices_a_reply_however_it_is_read(mode, reply, llm_events):
    endpoint, whole, streamed, cost = reply
    client = unillm.Unify(endpoint, cache=False, **MODES[mode])
    with provider(whole, streamed):
        result = client.generate(user_message="What is the weather in Paris?")
        if mode == "stream":
            list(result)

    assert [event.provider_cost for event in llm_events] == [
        pytest.approx(cost, rel=1e-12),
    ]


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("reply", REPLIES.values(), ids=REPLIES)
async def test_the_async_client_prices_a_reply_however_it_is_read(
    mode,
    reply,
    llm_events,
):
    endpoint, whole, streamed, cost = reply
    client = unillm.AsyncUnify(endpoint, cache=False, **MODES[mode])
    with provider(whole, streamed):
        result = await client.generate(user_message="What is the weather in Paris?")
        if mode == "stream":
            async for _ in result:
                pass

    assert [event.provider_cost for event in llm_events] == [
        pytest.approx(cost, rel=1e-12),
    ]
