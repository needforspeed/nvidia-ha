"""Tests for NVIDIA NIM conversation helpers."""

from unittest.mock import MagicMock

import probatio
from homeassistant.helpers import llm
from openai.types.chat import ChatCompletionChunk
from openai.types.chat.chat_completion_chunk import (
    Choice,
    ChoiceDelta,
    ChoiceDeltaToolCall,
    ChoiceDeltaToolCallFunction,
    CompletionUsage,
)

from custom_components.nvidia_nim.conversation import _format_tool, _transform_stream


def _chunk(
    delta: ChoiceDelta | None = None,
    usage: CompletionUsage | None = None,
) -> ChatCompletionChunk:
    """Build a chat completions chunk."""
    return ChatCompletionChunk(
        id="chunk-1",
        choices=[Choice(index=0, delta=delta if delta is not None else ChoiceDelta())],
        created=1767000000,
        model="test-model",
        object="chat.completion.chunk",
        usage=usage,
    )


async def test_transform_stream_text() -> None:
    """Text deltas are passed through as content deltas."""
    chat_log = MagicMock()

    async def stream():
        yield _chunk(ChoiceDelta(content="Hello"))
        yield _chunk(ChoiceDelta(content=" world"))

    deltas = [delta async for delta in _transform_stream(chat_log, stream())]
    assert deltas == [{"content": "Hello"}, {"content": " world"}]
    chat_log.async_trace.assert_not_called()


async def test_transform_stream_reasoning_content() -> None:
    """Non-standard reasoning_content deltas map to thinking_content."""
    chat_log = MagicMock()
    delta = ChoiceDelta(content="Answer")
    # reasoning_content is an extension some NIM models emit; the openai
    # SDK does not type it, so set it out-of-band like the API would.
    object.__setattr__(delta, "reasoning_content", "chain of thought")

    async def stream():
        yield _chunk(delta)

    deltas = [item async for item in _transform_stream(chat_log, stream())]
    assert deltas == [
        {"thinking_content": "chain of thought"},
        {"content": "Answer"},
    ]


async def test_transform_stream_accumulates_tool_calls() -> None:
    """Fragmented tool call arguments are accumulated into one ToolInput."""
    chat_log = MagicMock()

    async def stream():
        yield _chunk(ChoiceDelta(content="Let me check."))
        yield _chunk(
            ChoiceDelta(
                tool_calls=[
                    ChoiceDeltaToolCall(
                        index=0,
                        id="call-1",
                        type="function",
                        function=ChoiceDeltaToolCallFunction(
                            name="HassTurnOn", arguments='{"area":'
                        ),
                    )
                ]
            )
        )
        yield _chunk(
            ChoiceDelta(
                tool_calls=[
                    ChoiceDeltaToolCall(
                        index=0,
                        function=ChoiceDeltaToolCallFunction(arguments='"kitchen"}'),
                    )
                ]
            )
        )

    deltas = [delta async for delta in _transform_stream(chat_log, stream())]
    tool_deltas = [delta for delta in deltas if "tool_calls" in delta]
    assert len(tool_deltas) == 1
    tool_call = tool_deltas[0]["tool_calls"][0]
    assert tool_call.id == "call-1"
    assert tool_call.tool_name == "HassTurnOn"
    assert tool_call.tool_args == {"area": "kitchen"}


async def test_transform_stream_invalid_tool_args() -> None:
    """Invalid JSON arguments degrade to empty args instead of crashing."""
    chat_log = MagicMock()

    async def stream():
        yield _chunk(
            ChoiceDelta(
                tool_calls=[
                    ChoiceDeltaToolCall(
                        index=0,
                        id="call-1",
                        type="function",
                        function=ChoiceDeltaToolCallFunction(
                            name="HassTurnOn", arguments="{not json"
                        ),
                    )
                ]
            )
        )

    deltas = [delta async for delta in _transform_stream(chat_log, stream())]
    tool_call = deltas[0]["tool_calls"][0]
    assert tool_call.tool_name == "HassTurnOn"
    assert tool_call.tool_args == {}


async def test_transform_stream_reports_usage() -> None:
    """Usage chunks (empty choices) are reported via chat_log.async_trace."""
    chat_log = MagicMock()

    async def stream():
        yield _chunk(
            usage=CompletionUsage(
                prompt_tokens=11, completion_tokens=7, total_tokens=18
            )
        )

    deltas = [delta async for delta in _transform_stream(chat_log, stream())]
    assert deltas == []
    chat_log.async_trace.assert_called_once_with(
        {"stats": {"input_tokens": 11, "output_tokens": 7}}
    )


class _FakeTool(llm.Tool):
    """Minimal LLM tool for formatting tests."""

    name = "test_tool"
    description = "Does a thing"
    parameters = probatio.Schema({probatio.Optional("area"): str})

    async def async_call(self, hass, tool_input, llm_context):
        """Return a trivial result."""
        return {}


def test_format_tool() -> None:
    """Tools are formatted as OpenAI function specs."""
    spec = _format_tool(_FakeTool(), None)
    assert spec["type"] == "function"
    assert spec["function"]["name"] == "test_tool"
    assert spec["function"]["description"] == "Does a thing"
    assert spec["function"]["parameters"]["type"] == "object"
