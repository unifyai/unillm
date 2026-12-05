"""A synthetic Anthropic Messages reply, whole and as server-sent events.

Written by hand after Anthropic's documented message and streaming formats,
not captured from a real call.

The reply reads part of its prompt from cache and writes another part, some
of it with the five-minute TTL and the rest with the one-hour TTL.
``message_start`` carries the whole usage, the split of the writes by TTL
included. ``message_delta`` carries cumulative counts without that split:
the input and cache counts with the output (``CUMULATIVE``), or the output
alone (``OUTPUT_ONLY``), both of which Anthropic's documentation shows.

It holds no credential and no key-shaped string.
"""

import json

MODEL = "claude-opus-4-8"
TEXT = "Sunny."
USAGE = {
    "input_tokens": 50,
    "cache_read_input_tokens": 2000,
    "cache_creation_input_tokens": 1000,
    "cache_creation": {
        "ephemeral_5m_input_tokens": 300,
        "ephemeral_1h_input_tokens": 700,
    },
    "output_tokens": 20,
}

WHOLE = {
    "id": "msg_stream",
    "type": "message",
    "role": "assistant",
    "model": MODEL,
    "content": [{"type": "text", "text": TEXT}],
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": USAGE,
}

CUMULATIVE = {key: value for key, value in USAGE.items() if key != "cache_creation"}
OUTPUT_ONLY = {"output_tokens": USAGE["output_tokens"]}


def sse(delta_usage: dict) -> bytes:
    """The reply as the bytes of an event stream whose ``message_delta``
    carries *delta_usage*."""
    start = {
        **WHOLE,
        "content": [],
        "stop_reason": None,
        "usage": {**USAGE, "output_tokens": 1},
    }
    events = [
        ("message_start", {"type": "message_start", "message": start}),
        (
            "content_block_start",
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "text", "text": ""},
            },
        ),
        (
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": TEXT},
            },
        ),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        (
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                "usage": delta_usage,
            },
        ),
        ("message_stop", {"type": "message_stop"}),
    ]
    return "".join(
        f"event: {name}\ndata: {json.dumps(data)}\n\n" for name, data in events
    ).encode()
