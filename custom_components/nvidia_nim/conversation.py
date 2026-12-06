"""Conversation platform for the NVIDIA NIM integration.

Mirrors the ChatLog-based conversation entity pattern used by Home
Assistant's built-in conversation agents (as of 2026.12), but speaks
the OpenAI Chat Completions API exposed by NVIDIA NIM instead of the
OpenAI Responses API.
"""

from collections.abc import AsyncGenerator, AsyncIterator
import base64
import json
from pathlib import Path
from typing import Any, Literal, override

import openai
import probatio
from openai.types.chat import ChatCompletionChunk

from homeassistant.components import conversation
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import CONF_LLM_HASS_API, CONF_PROMPT, MATCH_ALL
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import device_registry as dr, llm
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

from . import NVIDIAConfigEntry
from .const import (
    CONF_CHAT_MODEL,
    CONF_MAX_TOKENS,
    CONF_TEMPERATURE,
    CONF_TIMEOUT,
    CONF_TOP_P,
    DEFAULT_CHAT_MODEL,
    DEFAULT_MAX_TOKENS,
    DEFAULT_TEMPERATURE,
    DEFAULT_TIMEOUT,
    DEFAULT_TOP_P,
    DOMAIN,
    LOGGER,
    MAX_TOOL_ITERATIONS,
)

PARALLEL_UPDATES = 0


def _format_tool(
    tool: llm.Tool, custom_serializer: Any
) -> dict[str, Any]:
    """Format an LLM tool for the OpenAI chat completions API."""
    unsupported_keys = {"oneOf", "anyOf", "allOf", "not"}
    schema: dict[str, Any] = probatio.to_openapi(
        tool.parameters,
        custom_serializer=custom_serializer,
        openapi_version="3.1.0",
    )
    if unsupported_keys.intersection(schema):
        schema = {k: v for k, v in schema.items() if k not in unsupported_keys}
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description or "",
            "parameters": schema,
        },
    }


def _read_file_base64(path: Path) -> str:
    """Read a file and return its content as base64."""
    return base64.b64encode(path.read_bytes()).decode("utf-8")


async def _async_convert_chat_log(
    hass: HomeAssistant, chat_log: conversation.ChatLog
) -> list[dict[str, Any]]:
    """Convert chat log content to OpenAI chat completions messages."""
    messages: list[dict[str, Any]] = []

    for content in chat_log.content:
        if isinstance(content, conversation.ToolResultContent):
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": content.tool_call_id,
                    "content": await hass.async_add_executor_job(
                        _json_dumps_default,
                        {"data": content.result.data, "error": content.result.error},
                    ),
                }
            )
            continue

        if isinstance(content, conversation.AssistantContent):
            message: dict[str, Any] = {"role": "assistant", "content": content.content}
            if content.tool_calls:
                message["tool_calls"] = [
                    {
                        "id": tool_call.id,
                        "type": "function",
                        "function": {
                            "name": tool_call.tool_name,
                            "arguments": await hass.async_add_executor_job(
                                _json_dumps_default, tool_call.tool_args
                            ),
                        },
                    }
                    for tool_call in content.tool_calls
                ]
            messages.append(message)
            continue

        if isinstance(content, conversation.UserContent):
            if not content.attachments:
                messages.append(
                    {"role": "user", "content": content.content or ""}
                )
                continue
            # Vision models: images are attached as data URLs.
            parts: list[dict[str, Any]] = [
                {"type": "text", "text": content.content or ""}
            ]
            for attachment in content.attachments:
                mime_type = attachment.mime_type or ""
                if not mime_type.startswith("image/"):
                    raise HomeAssistantError(
                        "NVIDIA NIM only supports image attachments"
                    )
                encoded = await hass.async_add_executor_job(
                    _read_file_base64, attachment.path
                )
                parts.append(
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{mime_type};base64,{encoded}"
                        },
                    }
                )
            messages.append({"role": "user", "content": parts})
            continue

        # SystemContent and anything else
        messages.append({"role": "system", "content": content.content or ""})

    return messages


def _json_dumps_default(data: Any) -> str:
    """Serialize data to JSON, falling back to str for unknown types."""
    return json.dumps(data, default=str)


async def _transform_stream(
    chat_log: conversation.ChatLog,
    stream: AsyncIterator[ChatCompletionChunk],
) -> AsyncGenerator[conversation.AssistantContentDeltaDict]:
    """Transform a chat completions delta stream into HA chat log deltas.

    Tool call fragments are accumulated locally and only yielded once
    complete, since the chat log executes tool calls as soon as they
    arrive in a delta.
    """
    tool_calls: dict[int, dict[str, Any]] = {}

    async for chunk in stream:
        if usage := getattr(chunk, "usage", None):
            chat_log.async_trace(
                {
                    "stats": {
                        "input_tokens": getattr(usage, "prompt_tokens", 0),
                        "output_tokens": getattr(usage, "completion_tokens", 0),
                    }
                }
            )
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta
        if reasoning_content := getattr(delta, "reasoning_content", None):
            yield {"thinking_content": reasoning_content}
        if delta.content:
            yield {"content": delta.content}
        for delta_tool_call in delta.tool_calls or []:
            tool_call = tool_calls.setdefault(
                delta_tool_call.index,
                {"id": None, "name": None, "arguments": ""},
            )
            if delta_tool_call.id:
                tool_call["id"] = delta_tool_call.id
            if delta_tool_call.function:
                if delta_tool_call.function.name:
                    tool_call["name"] = delta_tool_call.function.name
                if delta_tool_call.function.arguments:
                    tool_call["arguments"] += delta_tool_call.function.arguments

    for index in sorted(tool_calls):
        tool_call = tool_calls[index]
        if not tool_call["id"] or not tool_call["name"]:
            LOGGER.warning("Ignoring incomplete tool call: %s", tool_call)
            continue
        try:
            tool_args = _json_loads(tool_call["arguments"] or "{}")
        except ValueError:
            LOGGER.warning(
                "Model produced invalid JSON arguments for tool %s: %s",
                tool_call["name"],
                tool_call["arguments"],
            )
            tool_args = {}
        if not isinstance(tool_args, dict):
            tool_args = {"value": tool_args}
        yield {
            "tool_calls": [
                llm.ToolInput(
                    id=tool_call["id"],
                    tool_name=tool_call["name"],
                    tool_args=tool_args,
                )
            ]
        }


def _json_loads(data: str) -> Any:
    """Parse JSON."""
    return json.loads(data)


class NVIDIAConversationEntity(
    conversation.ConversationEntity, conversation.AbstractConversationAgent
):
    """NVIDIA NIM conversation agent."""

    _attr_has_entity_name = True
    _attr_name = None
    _attr_supports_streaming = True

    def __init__(self, entry: NVIDIAConfigEntry) -> None:
        """Initialize the agent."""
        self.entry = entry
        self._attr_unique_id = entry.entry_id
        self._attr_device_info = dr.DeviceInfo(
            identifiers={(DOMAIN, entry.entry_id)},
            name=entry.title,
            manufacturer="NVIDIA",
            model=entry.options.get(CONF_CHAT_MODEL, DEFAULT_CHAT_MODEL),
            entry_type=dr.DeviceEntryType.SERVICE,
        )
        if entry.options.get(CONF_LLM_HASS_API):
            self._attr_supported_features = (
                conversation.ConversationEntityFeature.CONTROL
            )

    @property
    @override
    def supported_languages(self) -> list[str] | Literal["*"]:
        """Return the supported languages."""
        return MATCH_ALL

    @override
    async def async_added_to_hass(self) -> None:
        """When entity is added to Home Assistant."""
        await super().async_added_to_hass()
        conversation.async_set_agent(self.hass, self.entry, self)

    @override
    async def async_will_remove_from_hass(self) -> None:
        """When entity will be removed from Home Assistant."""
        conversation.async_unset_agent(self.hass, self.entry)
        await super().async_will_remove_from_hass()

    @override
    async def _async_handle_message(
        self,
        user_input: conversation.ConversationInput,
        chat_log: conversation.ChatLog,
    ) -> conversation.ConversationResult:
        """Process the user input and call the API."""
        options = self.entry.options

        try:
            await chat_log.async_provide_llm_data(
                user_input.as_llm_context(DOMAIN),
                options.get(CONF_LLM_HASS_API),
                options.get(CONF_PROMPT, llm.DEFAULT_INSTRUCTIONS_PROMPT),
                user_input.extra_system_prompt,
            )
        except conversation.ConverseError as err:
            return err.as_conversation_result()

        await self._async_handle_chat_log(chat_log)

        return conversation.async_get_result_from_chat_log(user_input, chat_log)

    async def _async_handle_chat_log(
        self, chat_log: conversation.ChatLog
    ) -> None:
        """Generate an answer for the chat log."""
        client = self.entry.runtime_data
        options = self.entry.options

        # To prevent infinite loops, we limit the number of iterations
        for _iteration in range(MAX_TOOL_ITERATIONS):
            messages = await _async_convert_chat_log(self.hass, chat_log)
            model_args: dict[str, Any] = {
                "model": options.get(CONF_CHAT_MODEL, DEFAULT_CHAT_MODEL),
                "messages": messages,
                "max_tokens": options.get(CONF_MAX_TOKENS, DEFAULT_MAX_TOKENS),
                "temperature": options.get(CONF_TEMPERATURE, DEFAULT_TEMPERATURE),
                "top_p": options.get(CONF_TOP_P, DEFAULT_TOP_P),
                "timeout": options.get(CONF_TIMEOUT, DEFAULT_TIMEOUT),
                "stream": True,
            }
            if chat_log.llm_api:
                model_args["tools"] = [
                    _format_tool(tool, chat_log.llm_api.custom_serializer)
                    for tool in chat_log.llm_api.tools
                ]
                model_args["tool_choice"] = "auto"

            try:
                stream = await client.chat.completions.create(**model_args)
                async for _ in chat_log.async_add_delta_content_stream(
                    self.entity_id, _transform_stream(chat_log, stream)
                ):
                    pass
            except openai.RateLimitError as err:
                LOGGER.error("Rate limited by NVIDIA NIM: %s", err)
                raise HomeAssistantError(
                    "Rate limited by NVIDIA NIM, try again shortly"
                ) from err
            except openai.AuthenticationError as err:
                LOGGER.error("Invalid NVIDIA NIM API key: %s", err)
                raise HomeAssistantError("Invalid NVIDIA NIM API key") from err
            except openai.OpenAIError as err:
                LOGGER.error("Error talking to NVIDIA NIM: %s", err)
                raise HomeAssistantError("Error talking to NVIDIA NIM") from err

            if not chat_log.unresponded_tool_results:
                break


async def async_setup_entry(
    hass: HomeAssistant,
    entry: NVIDIAConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Set up the NVIDIA NIM conversation entity."""
    async_add_entities([NVIDIAConversationEntity(entry)])
