"""Config flow for NVIDIA NIM Conversation."""

import re
from typing import Any, override

import openai
import probatio
from homeassistant.config_entries import ConfigFlow, ConfigFlowResult
from homeassistant.const import CONF_API_KEY
from homeassistant.core import HomeAssistant, callback
from homeassistant.helpers.httpx_client import get_async_client
from homeassistant.helpers.selector import (
    SelectSelector,
    SelectSelectorConfig,
    SelectSelectorMode,
    TextSelector,
    TextSelectorConfig,
)

from .const import (
    CONF_BASE_URL,
    CONF_CHAT_MODEL,
    DEFAULT_BASE_URL,
    DEFAULT_CHAT_MODEL,
    DEFAULT_NAME,
    DEFAULT_OPTIONS,
    DOMAIN,
    LOGGER,
)
from .options_flow import NVIDIAOptionsFlow

# Models whose ids suggest they are not chat completion models
# (embeddings, rerankers, speech, OCR, safety guards, ...).
_NON_CHAT_MODEL_PATTERN = re.compile(
    r"embed|rerank|ranking|asr|tts|speech|transcri|whisper|parakeet|magpie|"
    r"chatterbox|riva|ocr|guard|moderation|safety|nemoretriever|diffusion|"
    r"image|video|pose|lipsync|body|clip",
    re.IGNORECASE,
)

STEP_USER_DATA_SCHEMA = probatio.Schema(
    {
        probatio.Required(probatio.Secret(CONF_API_KEY)): str,
        probatio.Optional(CONF_BASE_URL, default=DEFAULT_BASE_URL): str,
    }
)


async def _async_validate_input(hass: HomeAssistant, data: dict[str, Any]) -> None:
    """Validate the user input allows us to connect.

    Data has the keys from STEP_USER_DATA_SCHEMA with values provided
    by the user.
    """
    client = openai.AsyncOpenAI(
        api_key=data[CONF_API_KEY],
        base_url=data.get(CONF_BASE_URL, DEFAULT_BASE_URL),
        http_client=get_async_client(hass),  # type: ignore[arg-type]
    )
    await client.models.list(timeout=10.0)


def _chat_model_ids(models: Any) -> list[str]:
    """Return model ids from a models list, excluding obvious non-chat models."""
    all_ids = sorted({model.id for model in models.data})
    chat_ids = [
        model_id for model_id in all_ids if not _NON_CHAT_MODEL_PATTERN.search(model_id)
    ]
    return chat_ids or all_ids


async def _async_validate_model(
    hass: HomeAssistant, data: dict[str, Any], model: str
) -> str | None:
    """Validate the API key and model with a minimal completion.

    The models list endpoint does not authenticate requests, so this is
    the check that actually catches invalid keys or unknown models.

    Returns an error key for strings.json, or None when validation
    passed (or failed only transiently, which should not block setup).
    """
    client = openai.AsyncOpenAI(
        api_key=data[CONF_API_KEY],
        base_url=data.get(CONF_BASE_URL, DEFAULT_BASE_URL),
        # See note in __init__.py re: httpx2 vs the older dev harness.
        http_client=get_async_client(hass),  # type: ignore[arg-type]
    )
    try:
        await client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "Hi"}],
            max_tokens=1,
            timeout=15.0,
        )
    except openai.AuthenticationError:
        return "invalid_auth"
    except openai.NotFoundError, openai.BadRequestError:
        return "invalid_model"
    except openai.OpenAIError as err:
        LOGGER.warning("Transient error validating model %s: %s", model, err)
    return None


class NVIDIAConfigFlow(ConfigFlow, domain=DOMAIN):
    """Handle a config flow for NVIDIA NIM."""

    VERSION = 1

    def __init__(self) -> None:
        """Initialize the flow."""
        self._data: dict[str, Any] = {}

    @staticmethod
    @callback
    def async_get_options_flow(config_entry: Any) -> NVIDIAOptionsFlow:
        """Get the options flow for this handler."""
        return NVIDIAOptionsFlow()

    @override
    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Handle the API key step."""
        errors: dict[str, str] = {}

        if user_input is not None:
            try:
                await _async_validate_input(self.hass, user_input)
            except openai.APIConnectionError:
                errors["base"] = "cannot_connect"
            except openai.AuthenticationError:
                errors["base"] = "invalid_auth"
            except openai.OpenAIError:
                errors["base"] = "cannot_connect"
            except Exception:  # pylint: disable=broad-except
                LOGGER.exception("Unexpected exception setting up NVIDIA NIM")
                errors["base"] = "unknown"
            else:
                self._data = dict(user_input)
                return await self.async_step_model()

        return self.async_show_form(
            step_id="user",
            data_schema=self.add_suggested_values_to_schema(
                STEP_USER_DATA_SCHEMA, user_input
            ),
            errors=errors,
            description_placeholders={
                "api_key_url": "https://build.nvidia.com/settings"
            },
        )

    async def async_step_model(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Handle the model selection step."""
        errors: dict[str, str] = {}
        model_ids: list[str] | None = None

        client = openai.AsyncOpenAI(
            api_key=self._data[CONF_API_KEY],
            base_url=self._data.get(CONF_BASE_URL, DEFAULT_BASE_URL),
            http_client=get_async_client(self.hass),  # type: ignore[arg-type]
        )
        try:
            model_ids = _chat_model_ids(await client.models.list(timeout=10.0))
        except openai.OpenAIError as err:
            # Fall back to a free text field if the catalog cannot be listed
            LOGGER.warning("Could not list NVIDIA NIM models: %s", err)
            model_ids = None

        if user_input is not None and user_input.get(CONF_CHAT_MODEL):
            error = await _async_validate_model(
                self.hass, self._data, user_input[CONF_CHAT_MODEL]
            )
            if error:
                errors["base"] = error
            else:
                return self.async_create_entry(
                    title=DEFAULT_NAME,
                    data=self._data,
                    options={
                        **DEFAULT_OPTIONS,
                        CONF_CHAT_MODEL: user_input[CONF_CHAT_MODEL],
                    },
                )

        if model_ids is not None:
            schema = probatio.Schema(
                {
                    probatio.Required(
                        CONF_CHAT_MODEL, default=DEFAULT_CHAT_MODEL
                    ): SelectSelector(
                        SelectSelectorConfig(
                            options=model_ids,
                            mode=SelectSelectorMode.DROPDOWN,
                            custom_value=True,
                        )
                    ),
                }
            )
        else:
            schema = probatio.Schema(
                {
                    probatio.Required(
                        CONF_CHAT_MODEL, default=DEFAULT_CHAT_MODEL
                    ): TextSelector(TextSelectorConfig()),
                }
            )

        return self.async_show_form(
            step_id="model",
            data_schema=schema,
            errors=errors,
            description_placeholders={"url": "https://build.nvidia.com/models"},
        )
