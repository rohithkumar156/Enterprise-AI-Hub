import config
import requests

from .base import LLMProvider


class OllamaProvider(LLMProvider):
    def generate(self, prompt: str) -> str:
        response = requests.post(
            f"{config.OLLAMA_URL}/api/generate",
            json={"model": config.OLLAMA_MODEL, "prompt": prompt, "stream": False},
            timeout=120,
        )
        response.raise_for_status()
        return response.json()["response"].strip()
