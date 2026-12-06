"""Example configuration for validating your NVIDIA NIM setup.

Copy this file to ``config.py`` (same directory), fill in your values,
then run::

    python3 validate_config.py

``config.py`` is git-ignored, so your API key never gets committed.

Note: this file is only used by the standalone validator. The Home
Assistant integration itself is configured through the UI and does not
need it — paste the same API key into the integration's setup dialog.
"""

# Required: your NVIDIA API key from https://build.nvidia.com/settings
# (starts with "nvapi-").
NVIDIA_API_KEY = "nvapi-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"

# Optional: NVIDIA's hosted catalog by default. For a self-hosted NIM,
# point this at your own instance, e.g. "http://gpu-box:8000/v1".
BASE_URL = "https://integrate.api.nvidia.com/v1"

# Optional: model used for the test completion. The validator also lists
# the chat models available to your key if this one is not found.
MODEL = "nvidia/nemotron-3.5-lightning-30b-a3b"

# Optional: request timeout in seconds.
TIMEOUT = 30
