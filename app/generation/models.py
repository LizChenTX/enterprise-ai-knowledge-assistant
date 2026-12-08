
from pydantic import BaseModel, Field


class SourceCitation(BaseModel):
    """A source used to construct the answer."""
    source_id: str
    document_id: str
    chunk_id: str
    title: str
    section_path: list[str] = Field(default_factory=list)
    score: float


class ContextPackage(BaseModel):
    """Retrieved context and its source references."""

    context_text: str
    citations: list[SourceCitation] = Field(default_factory=list)


class GenerationResponse(BaseModel):
    """Final answer returned by the RAG pipeline."""

    answer: str
    citations: list[SourceCitation] = Field(default_factory=list)
    retrieved_count: int = 0
