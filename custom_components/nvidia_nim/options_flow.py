"""Options flow for NVIDIA NIM Conversation."""

from typing import Any, override

import probatio

from homeassistant.config_entries import ConfigFlowResult, OptionsFlow
from homeassistant.const import CONF_LLM_HASS_API, CONF_PROMPT
from homeassistant.helpers import llm
from homeassistant.helpers.selector import (
    NumberSelector,
    NumberSelectorConfig,
    NumberSelectorMode,
    SelectOptionDict,
    SelectSelector,
    SelectSelectorConfig,
    SelectSelectorMode,
    TemplateSelector,
    TextSelector,
)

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
)


class NVIDIAOptionsFlow(OptionsFlow):
    """Handle options flow for NVIDIA NIM."""

    @override
    async def async_step_init(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Manage the options."""
        entry = self.config_entry
        errors: dict[str, str] = {}

        hass_apis: list[SelectOptionDict] = [
            SelectOptionDict(label=api.name, value=api.id)
            for api in llm.async_get_apis(self.hass)
        ]

        if user_input is not None:
            if user_input.get(CONF_LLM_HASS_API) is None:
                user_input.pop(CONF_LLM_HASS_API, None)
            if not user_input.get(CONF_CHAT_MODEL):
                errors[CONF_CHAT_MODEL] = "model_required"
            else:
                return self.async_create_entry(data=user_input)

        schema = probatio.Schema(
            {
                probatio.Required(
                    CONF_CHAT_MODEL,
                    default=entry.options.get(CONF_CHAT_MODEL, DEFAULT_CHAT_MODEL),
                ): TextSelector(),
                probatio.Optional(
                    CONF_PROMPT,
                    description={
                        "suggested_value": entry.options.get(
                            CONF_PROMPT, llm.DEFAULT_INSTRUCTIONS_PROMPT
                        )
                    },
                ): TemplateSelector(),
                probatio.Optional(
                    CONF_LLM_HASS_API,
                    description={
                        "suggested_value": entry.options.get(CONF_LLM_HASS_API)
                    },
                ): SelectSelector(
                    SelectSelectorConfig(
                        options=hass_apis,
                        multiple=True,
                        mode=SelectSelectorMode.LIST,
                    )
                ),
                probatio.Optional(
                    CONF_MAX_TOKENS,
                    default=entry.options.get(CONF_MAX_TOKENS, DEFAULT_MAX_TOKENS),
                ): NumberSelector(
                    NumberSelectorConfig(
                        min=1, max=32768, step=1, mode=NumberSelectorMode.BOX
                    )
                ),
                probatio.Optional(
                    CONF_TEMPERATURE,
                    default=entry.options.get(CONF_TEMPERATURE, DEFAULT_TEMPERATURE),
                ): NumberSelector(NumberSelectorConfig(min=0, max=2, step=0.05)),
                probatio.Optional(
                    CONF_TOP_P,
                    default=entry.options.get(CONF_TOP_P, DEFAULT_TOP_P),
                ): NumberSelector(NumberSelectorConfig(min=0, max=1, step=0.05)),
                probatio.Optional(
                    CONF_TIMEOUT,
                    default=entry.options.get(CONF_TIMEOUT, DEFAULT_TIMEOUT),
                ): NumberSelector(
                    NumberSelectorConfig(
                        min=5, max=300, step=5, mode=NumberSelectorMode.BOX
                    )
                ),
            }
        )

        return self.async_show_form(
            step_id="init",
            data_schema=schema,
            errors=errors,
        )
