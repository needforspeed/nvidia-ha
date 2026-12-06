"""The NVIDIA NIM Conversation integration."""

import openai
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import CONF_API_KEY, Platform
from homeassistant.core import HomeAssistant
from homeassistant.helpers.httpx_client import get_async_client

from .const import CONF_BASE_URL, DEFAULT_BASE_URL

PLATFORMS = [Platform.CONVERSATION]

type NVIDIAConfigEntry = ConfigEntry[openai.AsyncOpenAI]


async def async_setup_entry(hass: HomeAssistant, entry: NVIDIAConfigEntry) -> bool:
    """Set up NVIDIA NIM from a config entry."""
    client = openai.AsyncOpenAI(
        api_key=entry.data[CONF_API_KEY],
        base_url=entry.data.get(CONF_BASE_URL, DEFAULT_BASE_URL),
        # HA 2026.12's helper returns an httpx2 client (matching openai
        # 3.26); the type ignore covers the older dev harness (HA 2026.10.4,
        # still on httpx v1). Remove once the dev env tracks 2026.12.
        http_client=get_async_client(hass),  # type: ignore[arg-type]
    )
    entry.runtime_data = client

    await hass.config_entries.async_forward_entry_setups(entry, PLATFORMS)
    entry.async_on_unload(entry.add_update_listener(_async_update_listener))
    return True


async def _async_update_listener(hass: HomeAssistant, entry: NVIDIAConfigEntry) -> None:
    """Reload the config entry when it is updated."""
    await hass.config_entries.async_reload(entry.entry_id)


async def async_unload_entry(hass: HomeAssistant, entry: NVIDIAConfigEntry) -> bool:
    """Unload a config entry."""
    return await hass.config_entries.async_unload_platforms(entry, PLATFORMS)
