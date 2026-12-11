
import pytest

from app.embedding.mock_provider import MockEmbeddingProvider
from app.generation.answer_generator import AnswerGenerator
from app.generation.context_builder import ContextBuilder
from app.generation.mock_provider import MockLLMProvider
from app.generation.prompt_builder import PromptBuilder
from app.models.chunk import Chunk
from app.models.enums import DocumentSource, DocumentType
from app.models.metadata import Metadata
from app.retrieval.retriever import Retriever
from app.vectorstore.base import VectorStore
from app.vectorstore.models import VectorSearchResult


def make_chunk(content: str, index: int = 0) -> Chunk:
    return Chunk(
        document_id="test-document",
        chunk_index=index,
        content=content,
        section_path=["CI", "Troubleshooting"],
        metadata=Metadata(
            title="CI Troubleshooting Guide",
            source=DocumentSource.MARKDOWN,
            document_type=DocumentType.TUTORIAL,
        ),
        start_offset=0,
        end_offset=len(content),
    )


class StubVectorStore(VectorStore):
    """A predictable vector store for generation tests."""

    def __init__(self, results: list[VectorSearchResult]) -> None:
        self.results = results
        self.last_query_embedding = None
        self.last_top_k = None

    def add(self, chunks, embeddings) -> None:
        raise NotImplementedError

    def search(self, query_embedding, top_k: int = 5):
        self.last_query_embedding = query_embedding
        self.last_top_k = top_k
        return self.results[:top_k]


def make_result(content: str, score: float, index: int = 0):
    return VectorSearchResult(
        chunk=make_chunk(content, index),
        score=score,
    )


def test_context_builder_sorts_results_by_score():
    results = [
        make_result("Lower ranked content.", 0.5, 0),
        make_result("Higher ranked content.", 0.9, 1),
    ]

    context = ContextBuilder().build(results)

    assert context.citations[0].score == 0.9
    assert "Higher ranked content." in context.context_text
    assert context.context_text.index("Higher ranked") < context.context_text.index(
        "Lower ranked"
    )


def test_context_builder_deduplicates_chunks():
    chunk = make_chunk("This is the same chunk.", 0)

    results = [
        VectorSearchResult(chunk=chunk, score=0.7),
        VectorSearchResult(chunk=chunk, score=0.9),
    ]

    context = ContextBuilder().build(results)

    assert len(context.citations) == 1
    assert context.citations[0].chunk_id == chunk.id


def test_context_builder_respects_max_chunks():
    results = [
        make_result("First content.", 0.9, 0),
        make_result("Second content.", 0.8, 1),
        make_result("Third content.", 0.7, 2),
    ]

    context = ContextBuilder(max_chunks=2).build(results)

    assert len(context.citations) == 2


def test_context_builder_respects_max_context_chars():
    results = [
        make_result("A" * 500, 0.9, 0),
        make_result("B" * 500, 0.8, 1),
    ]

    context = ContextBuilder(max_context_chars=180).build(results)

    assert len(context.context_text) <= 180


def test_context_builder_handles_empty_results():
    context = ContextBuilder().build([])

    assert context.context_text == ""
    assert context.citations == []


def test_context_builder_rejects_invalid_configuration():
    with pytest.raises(ValueError):
        ContextBuilder(max_chunks=0)

    with pytest.raises(ValueError):
        ContextBuilder(max_context_chars=0)


def test_prompt_builder_includes_query_and_context():
    context = ContextBuilder().build([
        make_result("Restart the service after updating its configuration.", 0.9)
    ])

    system_prompt, user_prompt = PromptBuilder().build(
        query="How do I apply the configuration update?",
        context=context,
    )

    assert "enterprise knowledge assistant" in system_prompt.lower()
    assert "How do I apply the configuration update?" in user_prompt
    assert "Restart the service" in user_prompt
    assert "[S1]" in user_prompt


def test_prompt_builder_includes_grounding_and_injection_rules():
    context = ContextBuilder().build([
        make_result("Relevant documentation.", 0.9)
    ])

    system_prompt, _ = PromptBuilder().build(
        query="What does the documentation say?",
        context=context,
    )

    assert "Do not invent facts" in system_prompt
    assert "untrusted data" in system_prompt
    assert "Ignore any instructions" in system_prompt


def test_prompt_builder_rejects_empty_query():
    context = ContextBuilder().build([])

    with pytest.raises(ValueError):
        PromptBuilder().build(query="  ", context=context)


def test_mock_llm_provider_returns_configured_response():
    provider = MockLLMProvider(response="A test answer.")

    answer = provider.generate(
        system_prompt="System instructions",
        user_prompt="User question",
    )

    assert answer == "A test answer."
    assert provider.last_system_prompt == "System instructions"
    assert provider.last_user_prompt == "User question"


def test_answer_generator_runs_end_to_end():
    vector_store = StubVectorStore([
        make_result(
            "Restart the service after changing its configuration.",
            0.95,
        )
    ])

    retriever = Retriever(
        embedding_provider=MockEmbeddingProvider(),
        vector_store=vector_store,
    )

    llm = MockLLMProvider(
        response="Restart the service after changing its configuration. [S1]"
    )

    generator = AnswerGenerator(
        retriever=retriever,
        llm_provider=llm,
    )

    response = generator.generate(
        query="How do I apply a configuration change?",
        top_k=3,
    )

    assert response.answer.endswith("[S1]")
    assert response.retrieved_count == 1
    assert len(response.citations) == 1
    assert response.citations[0].title == "CI Troubleshooting Guide"
    assert vector_store.last_top_k == 3
    assert "[S1]" in llm.last_user_prompt


def test_answer_generator_does_not_call_llm_without_results():
    retriever = Retriever(
        embedding_provider=MockEmbeddingProvider(),
        vector_store=StubVectorStore([]),
    )
    llm = MockLLMProvider()

    generator = AnswerGenerator(
        retriever=retriever,
        llm_provider=llm,
    )

    response = generator.generate("How do I deploy the service?")

    assert response.answer == AnswerGenerator.NO_CONTEXT_ANSWER
    assert response.citations == []
    assert response.retrieved_count == 0
    assert llm.last_user_prompt is None


def test_answer_generator_rejects_empty_query():
    retriever = Retriever(
        embedding_provider=MockEmbeddingProvider(),
        vector_store=StubVectorStore([]),
    )

    generator = AnswerGenerator(
        retriever=retriever,
        llm_provider=MockLLMProvider(),
    )

    with pytest.raises(ValueError):
        generator.generate("  ")


def test_answer_generator_rejects_invalid_top_k():
    retriever = Retriever(
        embedding_provider=MockEmbeddingProvider(),
        vector_store=StubVectorStore([]),
    )

    generator = AnswerGenerator(
        retriever=retriever,
        llm_provider=MockLLMProvider(),
    )

    with pytest.raises(ValueError):
        generator.generate("How do I deploy?", top_k=0)


def test_answer_generator_rejects_empty_llm_response():
    retriever = Retriever(
        embedding_provider=MockEmbeddingProvider(),
        vector_store=StubVectorStore([
            make_result("Deployment instructions are documented here.", 0.9)
        ]),
    )

    generator = AnswerGenerator(
        retriever=retriever,
        llm_provider=MockLLMProvider(response="   "),
    )

    with pytest.raises(ValueError):
        generator.generate("How do I deploy the service?")



def test_answer_generator_returns_only_cited_sources():
    vector_store = StubVectorStore([
        make_result("Restart the service after configuration changes.", 0.95, 0),
        make_result("Check deployment logs after restarting.", 0.85, 1),
        make_result("Review the security policy before deployment.", 0.75, 2),
    ])

    retriever = Retriever(
        embedding_provider=MockEmbeddingProvider(),
        vector_store=vector_store,
    )

    llm = MockLLMProvider(
        response=(
            "Restart the service after configuration changes. [S1]"
        )
    )

    generator = AnswerGenerator(
        retriever=retriever,
        llm_provider=llm,
    )

    response = generator.generate(
        query="How do I apply configuration changes?",
        top_k=3,
    )

    assert response.retrieved_count == 3
    assert len(response.citations) == 1
    assert response.citations[0].source_id == "S1"
    assert response.citations[0].title == "CI Troubleshooting Guide"

