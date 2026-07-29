"""
The contract every LLM provider must implement. llm.py (prompt building,
answer modes, summarization) only ever calls generate() -- it has no
idea whether that's Ollama, Claude, OpenAI, or Gemini underneath.
"""

from abc import ABC, abstractmethod


class LLMProvider(ABC):

    @abstractmethod
    def generate(self, prompt: str) -> str:
        """Sends the prompt to the model, returns the generated text."""
        raise NotImplementedError
