
from abc import ABC, abstractmethod


class LLMProvider(ABC):
    """Interface for language model providers."""

    @abstractmethod
    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        """Generate a response from system and user prompts."""
        raise NotImplementedError
