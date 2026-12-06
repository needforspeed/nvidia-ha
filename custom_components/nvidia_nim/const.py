"""Constants for the NVIDIA NIM Conversation integration."""

import logging

from homeassistant.const import CONF_LLM_HASS_API, CONF_PROMPT
from homeassistant.helpers import llm

DOMAIN = "nvidia_nim"
LOGGER = logging.getLogger(__package__)

CONF_BASE_URL = "base_url"
CONF_CHAT_MODEL = "chat_model"
CONF_MAX_TOKENS = "max_tokens"
CONF_TEMPERATURE = "temperature"
CONF_TIMEOUT = "timeout"
CONF_TOP_P = "top_p"

DEFAULT_NAME = "NVIDIA NIM"
DEFAULT_BASE_URL = "https://integrate.api.nvidia.com/v1"
# Verified present in the build.nvidia.com catalog as of 2026-12;
# fast MoE with agentic/tool-calling training.
DEFAULT_CHAT_MODEL = "nvidia/nemotron-3.5-lightning-30b-a3b"
DEFAULT_MAX_TOKENS = 1024
DEFAULT_TEMPERATURE = 0.3
DEFAULT_TIMEOUT = 30
DEFAULT_TOP_P = 1.0

# Max number of back and forth with the LLM to generate a response.
# Kept lower than core's OpenAI integration to be kind to free tier
# rate limits (40 requests/minute on build.nvidia.com).
MAX_TOOL_ITERATIONS = 5

DEFAULT_OPTIONS = {
    CONF_LLM_HASS_API: [llm.LLM_API_ASSIST],
    CONF_PROMPT: llm.DEFAULT_INSTRUCTIONS_PROMPT,
    CONF_CHAT_MODEL: DEFAULT_CHAT_MODEL,
    CONF_MAX_TOKENS: DEFAULT_MAX_TOKENS,
    CONF_TEMPERATURE: DEFAULT_TEMPERATURE,
    CONF_TOP_P: DEFAULT_TOP_P,
    CONF_TIMEOUT: DEFAULT_TIMEOUT,
}
