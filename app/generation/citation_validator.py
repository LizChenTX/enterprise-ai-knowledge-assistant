
import re

from app.generation.models import SourceCitation


class CitationValidator:
    """Validate source identifiers referenced in an LLM answer."""

    CITATION_PATTERN = re.compile(r"\[S(\d+)\]")

    def validate(
        self,
        answer: str,
        available_citations: list[SourceCitation],
    ) -> list[SourceCitation]:
        available = {
            citation.source_id: citation
            for citation in available_citations
        }

        cited_ids = set(self.CITATION_PATTERN.findall(answer))

        return [
            citation
            for citation in available_citations
            if citation.source_id in {
                f"S{source_id}" for source_id in cited_ids
            }
        ]
