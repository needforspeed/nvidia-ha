"""Tests for the NVIDIA NIM config flow."""

from homeassistant.config_entries import SOURCE_USER
from homeassistant.const import CONF_API_KEY
from homeassistant.data_entry_flow import FlowResultType
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.nvidia_nim.config_flow import _chat_model_ids
from custom_components.nvidia_nim.const import (
    CONF_BASE_URL,
    DEFAULT_BASE_URL,
    DEFAULT_OPTIONS,
    DOMAIN,
)


class _FakeModel:
    """Minimal stand-in for an openai Model object."""

    def __init__(self, model_id: str) -> None:
        self.id = model_id


class _FakeModelList:
    """Minimal stand-in for an openai SyncPage[Model]."""

    def __init__(self, ids: list[str]) -> None:
        self.data = [_FakeModel(model_id) for model_id in ids]


def test_chat_model_ids_filters_non_chat() -> None:
    """Non-chat models (embeddings, speech, vision encoders) are excluded."""
    models = _FakeModelList(
        [
            "nvidia/nemotron-3.5-lightning-30b-a3b",
            "meta/llama-3.3-70b-instruct",
            "nvidia/nemotron-3.5-embed-1b",
            "nvidia/parakeet-tdt-0.6b",
            "nvidia/nvclip",
            "mistralai/mistral-large-4-1t-a52b",
        ]
    )
    assert _chat_model_ids(models) == [
        "meta/llama-3.3-70b-instruct",
        "mistralai/mistral-large-4-1t-a52b",
        "nvidia/nemotron-3.5-lightning-30b-a3b",
    ]


def test_chat_model_ids_deduplicates_and_sorts() -> None:
    models = _FakeModelList(["b-model", "a-model", "b-model"])
    assert _chat_model_ids(models) == ["a-model", "b-model"]


def test_chat_model_ids_falls_back_to_all() -> None:
    """If filtering would empty the list, return everything."""
    models = _FakeModelList(["some-tts-model", "some-embed-model"])
    assert _chat_model_ids(models) == ["some-embed-model", "some-tts-model"]


async def test_user_form_shows(hass, enable_custom_integrations) -> None:
    """The first step of the config flow is the API key form."""
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": SOURCE_USER}
    )
    await hass.async_block_till_done()
    assert result["type"] == FlowResultType.FORM
    assert result["step_id"] == "user"


async def test_entry_setup_creates_conversation_entity(
    hass, enable_custom_integrations
) -> None:
    """Setting up a config entry creates the conversation entity."""
    entry = MockConfigEntry(
        domain=DOMAIN,
        title="NVIDIA NIM",
        data={
            CONF_API_KEY: "nvapi-test",
            CONF_BASE_URL: DEFAULT_BASE_URL,
        },
        options=DEFAULT_OPTIONS,
    )
    entry.add_to_hass(hass)

    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()

    entity_ids = hass.states.async_entity_ids("conversation")
    assert any("nvidia_nim" in entity_id for entity_id in entity_ids)


async def test_options_form_shows(hass, enable_custom_integrations) -> None:
    """The options flow renders its single form."""
    entry = MockConfigEntry(
        domain=DOMAIN,
        title="NVIDIA NIM",
        data={
            CONF_API_KEY: "nvapi-test",
            CONF_BASE_URL: DEFAULT_BASE_URL,
        },
        options=DEFAULT_OPTIONS,
    )
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()

    result = await hass.config_entries.options.async_init(entry.entry_id)
    await hass.async_block_till_done()
    assert result["type"] == FlowResultType.FORM
    assert result["step_id"] == "init"
