
from app.generation.base import LLMProvider


class MockLLMProvider(LLMProvider):
    """Deterministic LLM provider for local development and testing."""

    def __init__(
        self,
        response: str | None = None,
    ) -> None:
        self.response = response
        self.last_system_prompt: str | None = None
        self.last_user_prompt: str | None = None

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        self.last_system_prompt = system_prompt
        self.last_user_prompt = user_prompt

        if self.response is not None:
            return self.response

        if "[S1]" in user_prompt:
            return (
                "Based on the available documentation, "
                "review the relevant procedures. [S1]"
            )

        return "The available context does not contain enough information."
