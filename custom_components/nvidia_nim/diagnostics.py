"""Diagnostics support for NVIDIA NIM."""

from typing import Any

from openai import __title__, __version__

from homeassistant.const import CONF_PROMPT
from homeassistant.core import HomeAssistant

from . import NVIDIAConfigEntry

TO_OMIT = {CONF_PROMPT}


async def async_get_config_entry_diagnostics(
    hass: HomeAssistant, entry: NVIDIAConfigEntry
) -> dict[str, Any]:
    """Return diagnostics for a config entry.

    The API key (stored in entry.data) is never included.
    """
    return {
        "client": f"{__title__}=={__version__}",
        "entry_version": f"{entry.version}.{entry.minor_version}",
        "state": entry.state.value,
        "base_url": entry.data.get("base_url"),
        "options": {
            key: value
            for key, value in entry.options.items()
            if key not in TO_OMIT
        },
    }
