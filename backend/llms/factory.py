"""
Single place that decides WHICH provider to use, based on config.
Adding a new provider later means: one new file implementing generate(),
plus one new entry in this dict. Nothing else in the app changes.
"""

import config

from .claude import ClaudeProvider
from .gemini import GeminiProvider
from .ollama import OllamaProvider
from .openai import OpenAIProvider

_PROVIDERS = {
    "ollama": OllamaProvider,
    "openai": OpenAIProvider,
    "claude": ClaudeProvider,
    "gemini": GeminiProvider,
}


def get_llm_provider():
    provider_cls = _PROVIDERS.get(config.LLM_PROVIDER)
    if provider_cls is None:
        raise ValueError(
            f"Unsupported LLM_PROVIDER '{config.LLM_PROVIDER}'. "
            f"Choose from: {list(_PROVIDERS.keys())}"
        )
    return provider_cls()
