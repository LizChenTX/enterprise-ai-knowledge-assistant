
from app.generation.citation_validator import CitationValidator
from app.generation.models import SourceCitation


def make_citation(source_id: str) -> SourceCitation:
    return SourceCitation(
        source_id=source_id,
        document_id="doc-1",
        chunk_id=f"chunk-{source_id}",
        title=f"Document {source_id}",
        section_path=["General"],
        score=0.9,
    )


def test_returns_only_cited_sources():
    citations = [
        make_citation("S1"),
        make_citation("S2"),
        make_citation("S3"),
    ]

    result = CitationValidator().validate(
        "Follow the procedure in [S1] and [S2].",
        citations,
    )

    assert [item.source_id for item in result] == ["S1", "S2"]


def test_ignores_unknown_source_ids():
    citations = [
        make_citation("S1"),
        make_citation("S2"),
    ]

    result = CitationValidator().validate(
        "See [S1] and [S99].",
        citations,
    )

    assert [item.source_id for item in result] == ["S1"]


def test_returns_empty_when_answer_has_no_citations():
    citations = [
        make_citation("S1"),
        make_citation("S2"),
    ]

    result = CitationValidator().validate(
        "The available documentation describes the procedure.",
        citations,
    )

    assert result == []


def test_handles_repeated_citations():
    citations = [
        make_citation("S1"),
        make_citation("S2"),
    ]

    result = CitationValidator().validate(
        "[S1] is relevant. See [S1] again.",
        citations,
    )

    assert [item.source_id for item in result] == ["S1"]
