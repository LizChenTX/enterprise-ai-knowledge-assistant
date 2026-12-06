
from app.generation.base import LLMProvider
from app.generation.context_builder import ContextBuilder
from app.generation.models import GenerationResponse
from app.generation.prompt_builder import PromptBuilder
from app.retrieval.retriever import Retriever


class AnswerGenerator:
    """Coordinate retrieval, context construction, and answer generation."""

    NO_CONTEXT_ANSWER = (
        "I could not find relevant information in the knowledge base "
        "to answer this question."
    )

    def __init__(
        self,
        retriever: Retriever,
        llm_provider: LLMProvider,
        context_builder: ContextBuilder | None = None,
        prompt_builder: PromptBuilder | None = None,
    ) -> None:
        self.retriever = retriever
        self.llm_provider = llm_provider
        self.context_builder = context_builder or ContextBuilder()
        self.prompt_builder = prompt_builder or PromptBuilder()

    def generate(
        self,
        query: str,
        top_k: int = 5,
    ) -> GenerationResponse:
        if not query.strip():
            raise ValueError("query must not be empty")

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        results = self.retriever.retrieve(
            query=query,
            top_k=top_k,
        )

        if not results:
            return GenerationResponse(
                answer=self.NO_CONTEXT_ANSWER,
                citations=[],
                retrieved_count=0,
            )

        context = self.context_builder.build(results)

        if not context.citations:
            return GenerationResponse(
                answer=self.NO_CONTEXT_ANSWER,
                citations=[],
                retrieved_count=len(results),
            )

        system_prompt, user_prompt = self.prompt_builder.build(
            query=query,
            context=context,
        )

        answer = self.llm_provider.generate(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )

        if not answer or not answer.strip():
            raise ValueError("LLM returned an empty response")

        return GenerationResponse(
            answer=answer.strip(),
            citations=context.citations,
            retrieved_count=len(results),
        )
