
from app.generation.models import ContextPackage, SourceCitation
from app.vectorstore.models import VectorSearchResult


class ContextBuilder:
    """Build a bounded context from retrieved chunks."""

    def __init__(
        self,
        max_chunks: int = 5,
        max_context_chars: int = 12000,
    ) -> None:
        if max_chunks <= 0:
            raise ValueError("max_chunks must be positive")

        if max_context_chars <= 0:
            raise ValueError("max_context_chars must be positive")

        self.max_chunks = max_chunks
        self.max_context_chars = max_context_chars

    def build(
        self,
        results: list[VectorSearchResult],
    ) -> ContextPackage:
        unique_results = {}
        for result in sorted(
            results,
            key=lambda item: item.score,
            reverse=True,
        ):
            chunk_id = result.chunk.id
            if chunk_id not in unique_results:
                unique_results[chunk_id] = result

        context_parts: list[str] = []
        citations: list[SourceCitation] = []
        remaining_chars = self.max_context_chars

        for result in unique_results.values():
            if len(citations) >= self.max_chunks or remaining_chars <= 0:
                break

            chunk = result.chunk
            source_number = len(citations) + 1
            title = chunk.metadata.title
            section = " > ".join(chunk.section_path) or "General"

            header = (
                f"[S{source_number}] {title}\n"
                f"Section: {section}\n"
                "Content:\n"
            )

            content_budget = remaining_chars - len(header)
            if content_budget <= 0:
                break

            content = chunk.content[:content_budget]
            context_part = header + content

            context_parts.append(context_part)
            remaining_chars -= len(context_part)

            citations.append(
                SourceCitation(
                    document_id=chunk.document_id,
                    chunk_id=chunk.id,
                    title=title,
                    section_path=chunk.section_path,
                    score=result.score,
                )
            )

        return ContextPackage(
            context_text="\n\n".join(context_parts),
            citations=citations,
        )
