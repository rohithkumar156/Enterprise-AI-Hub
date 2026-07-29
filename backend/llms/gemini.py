import config
import requests

from .base import LLMProvider


class GeminiProvider(LLMProvider):
    def generate(self, prompt: str) -> str:
        if not config.GEMINI_API_KEY:
            raise RuntimeError(
                "GEMINI_API_KEY is not set. Add it to your .env file to use this provider."
            )
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{config.GEMINI_MODEL}:generateContent?key={config.GEMINI_API_KEY}"
        )
        response = requests.post(
            url, json={"contents": [{"parts": [{"text": prompt}]}]}, timeout=120
        )
        response.raise_for_status()
        data = response.json()
        return data["candidates"][0]["content"]["parts"][0]["text"].strip()
