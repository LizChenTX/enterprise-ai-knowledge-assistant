
from app.generation.base import LLMProvider
from app.generation.citation_validator import CitationValidator
from app.generation.context_builder import ContextBuilder
from app.generation.models import GenerationResponse
from app.generation.prompt_builder import PromptBuilder
from app.retrieval.retriever import Retriever


class AnswerGenerator:
    """End-to-end Retrieval-Augmented Generation pipeline."""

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
        citation_validator: CitationValidator | None = None,
    ) -> None:

        self.retriever = retriever
        self.llm_provider = llm_provider

        self.context_builder = (
            context_builder or ContextBuilder()
        )

        self.prompt_builder = (
            prompt_builder or PromptBuilder()
        )

        # Important: instantiate the class, not the module.
        self.citation_validator = (
            citation_validator or CitationValidator()
        )

    def generate(
        self,
        query: str,
        top_k: int = 5,
    ) -> GenerationResponse:

        # 1. Validate input.
        if not query.strip():
            raise ValueError("query must not be empty")

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        # 2. Retrieve relevant chunks.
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

        # 3. Build bounded context.
        context = self.context_builder.build(results)

        if not context.citations:
            return GenerationResponse(
                answer=self.NO_CONTEXT_ANSWER,
                citations=[],
                retrieved_count=len(results),
            )

        # 4. Build prompts.
        system_prompt, user_prompt = self.prompt_builder.build(
            query=query,
            context=context,
        )

        # 5. Generate answer.
        answer = self.llm_provider.generate(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )

        if not answer or not answer.strip():
            raise ValueError("LLM returned an empty response")

        answer = answer.strip()

        # 6. Validate citations.
        validated_citations = self.citation_validator.validate(
            answer=answer,
            available_citations=context.citations,
        )

        # 7. Return final response.
        return GenerationResponse(
            answer=answer,
            citations=validated_citations,
            retrieved_count=len(results),
        )
