
import os

from openai import OpenAI

from app.generation.base import LLMProvider


class OpenAILLMProvider(LLMProvider):
    """Generate responses using the OpenAI Chat Completions API."""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        api_key: str | None = None,
    ) -> None:
        resolved_api_key = api_key or os.getenv("OPENAI_API_KEY")

        if not resolved_api_key:
            raise ValueError("OPENAI_API_KEY is required")

        self.model = model
        self.client = OpenAI(api_key=resolved_api_key)

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
        )

        content = response.choices[0].message.content

        if not content or not content.strip():
            raise ValueError("LLM returned an empty response")

        return content.strip()
