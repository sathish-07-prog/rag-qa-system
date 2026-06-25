"""
Tests for RAG pipeline utilities.
Run: pytest tests/
"""

import os
import pytest
from unittest.mock import patch, MagicMock
from langchain.schema import Document

# ── Fixtures ──────────────────────────────────
@pytest.fixture
def sample_documents():
    return [
        Document(page_content="Python is a high-level programming language.", metadata={"source": "doc1.txt"}),
        Document(page_content="LangChain is a framework for building LLM applications.", metadata={"source": "doc2.txt"}),
        Document(page_content="FAISS is a library for efficient similarity search.", metadata={"source": "doc3.txt"}),
    ]


# ── Tests ─────────────────────────────────────
def test_split_documents_basic(sample_documents):
    from src.rag_pipeline import split_documents
    chunks = split_documents(sample_documents, chunk_size=50, chunk_overlap=5)
    assert len(chunks) >= len(sample_documents)
    for chunk in chunks:
        assert len(chunk.page_content) <= 50 + 20  # allow slight overflow at word boundary


def test_split_documents_empty():
    from src.rag_pipeline import split_documents
    chunks = split_documents([], chunk_size=500, chunk_overlap=50)
    assert chunks == []


def test_split_preserves_metadata(sample_documents):
    from src.rag_pipeline import split_documents
    chunks = split_documents(sample_documents, chunk_size=500, chunk_overlap=0)
    sources = {c.metadata.get("source") for c in chunks}
    assert "doc1.txt" in sources
    assert "doc2.txt" in sources


@patch("src.rag_pipeline.FAISS")
@patch("src.rag_pipeline.OpenAIEmbeddings")
def test_build_vectorstore_called(mock_embeddings, mock_faiss, sample_documents, tmp_path):
    from src.rag_pipeline import build_vectorstore

    mock_faiss.from_documents.return_value = MagicMock()
    os.environ["OPENAI_API_KEY"] = "test-key"

    index_path = str(tmp_path / "test_index")
    build_vectorstore(sample_documents, index_path)

    mock_faiss.from_documents.assert_called_once()


def test_ask_returns_expected_keys():
    """Test that the ask() function returns the correct response structure."""
    mock_chain = MagicMock()
    mock_chain.invoke.return_value = {
        "result": "Python is a programming language.",
        "source_documents": [
            MagicMock(metadata={"source": "doc1.txt"}),
        ],
    }

    from src.rag_pipeline import ask
    response = ask(mock_chain, "What is Python?")

    assert "question" in response
    assert "answer" in response
    assert "sources" in response
    assert response["question"] == "What is Python?"
    assert response["answer"] == "Python is a programming language."
    assert "doc1.txt" in response["sources"]
