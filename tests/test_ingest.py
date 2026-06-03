"""Tests for the ingestion pipeline — ChromaDB and embedder mocked."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from app.rag.ingest import IngestionPipeline, IngestionStats


@pytest.fixture
def mock_pipeline(tmp_path: Path) -> IngestionPipeline:
    """Create an IngestionPipeline with mocked dependencies."""
    with patch.object(IngestionPipeline, "__post_init__"):
        pipeline = IngestionPipeline.__new__(IngestionPipeline)
        pipeline.settings = MagicMock()
        pipeline.collection_name = "test_papers"

        # Mock chunker
        from app.rag.chunker import RecursiveChunker
        pipeline._chunker = RecursiveChunker(chunk_size=512, chunk_overlap=50)

        # Mock embedder
        mock_embedder = MagicMock()
        mock_embedder.encode.return_value = MagicMock(
            tolist=lambda: [[0.1] * 384]
        )
        pipeline._embedder = mock_embedder

        # Mock ChromaDB collection
        mock_collection = MagicMock()
        mock_collection.count.return_value = 0
        mock_collection.get.return_value = {"ids": []}
        pipeline._collection = mock_collection

        return pipeline


def _create_test_pdf(path: Path) -> Path:
    """Create a minimal valid PDF file for testing."""
    # Minimal PDF that PyMuPDF can parse.
    pdf_content = (
        b"%PDF-1.0\n"
        b"1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
        b"2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj\n"
        b"3 0 obj<</Type/Page/MediaBox[0 0 612 792]/Parent 2 0 R"
        b"/Resources<</Font<</F1 4 0 R>>>>>>endobj\n"
        b"4 0 obj<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>endobj\n"
        b"xref\n0 5\n"
        b"0000000000 65535 f \n"
        b"0000000009 00000 n \n"
        b"0000000058 00000 n \n"
        b"0000000115 00000 n \n"
        b"0000000266 00000 n \n"
        b"trailer<</Size 5/Root 1 0 R>>\n"
        b"startxref\n345\n%%EOF\n"
    )
    pdf_path = path / "test_paper.pdf"
    pdf_path.write_bytes(pdf_content)
    return pdf_path


class TestIngestionPipeline:
    """Tests for the IngestionPipeline."""

    def test_ingest_pdf_not_found(self, mock_pipeline: IngestionPipeline) -> None:
        with pytest.raises(FileNotFoundError):
            mock_pipeline.ingest_pdf(Path("/nonexistent/file.pdf"))

    def test_ingest_non_pdf(self, mock_pipeline: IngestionPipeline, tmp_path: Path) -> None:
        txt = tmp_path / "file.txt"
        txt.write_text("not a pdf")
        with pytest.raises(ValueError, match="Not a PDF"):
            mock_pipeline.ingest_pdf(txt)

    def test_ingest_returns_stats(self, mock_pipeline: IngestionPipeline, tmp_path: Path) -> None:
        """Should return IngestionStats after processing."""
        # Mock the _extract_text to return some content.
        mock_pipeline._extract_text = MagicMock(return_value=["Page one content. " * 20])  # type: ignore[assignment]
        mock_pipeline._embedder.encode.return_value = MagicMock(
            tolist=lambda: [[0.1] * 384 for _ in range(10)]
        )

        pdf_path = tmp_path / "test.pdf"
        pdf_path.write_bytes(b"%PDF-1.0 fake")  # Won't be read due to mock.

        # Rename to .pdf
        stats = mock_pipeline.ingest_pdf(pdf_path)

        assert isinstance(stats, IngestionStats)
        assert stats.num_files == 1
        assert stats.duration_seconds >= 0

    def test_ingest_directory_no_pdfs(self, mock_pipeline: IngestionPipeline, tmp_path: Path) -> None:
        stats = mock_pipeline.ingest_directory(tmp_path)
        assert stats.num_files == 0
        assert stats.num_chunks == 0

    def test_ingest_directory_not_a_dir(self, mock_pipeline: IngestionPipeline, tmp_path: Path) -> None:
        f = tmp_path / "file.txt"
        f.write_text("hi")
        with pytest.raises(NotADirectoryError):
            mock_pipeline.ingest_directory(f)
