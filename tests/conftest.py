"""Shared fixtures for the NVIDIA NIM tests."""

import pytest
from homeassistant.setup import async_setup_component


@pytest.fixture(autouse=True)
async def _setup_homeassistant_component(hass):
    """Set up the built-in ``homeassistant`` component.

    The conversation component's default agent expects the exposed
    entities helper, which the built-in ``homeassistant`` component
    initializes. The bare test fixture does not set it up.
    """
    assert await async_setup_component(hass, "homeassistant", {})
    await hass.async_block_till_done()
    yield
