"""Tests for the text chunker — no external dependencies."""

from __future__ import annotations

from app.rag.chunker import ChunkMetadata, RecursiveChunker, TextChunk


class TestRecursiveChunker:
    """Tests for the RecursiveChunker."""

    def test_short_text_single_chunk(self) -> None:
        chunker = RecursiveChunker(chunk_size=100, chunk_overlap=0)
        chunks = chunker.split_text("Hello, world.", source_file="test.pdf", page_number=0)
        assert len(chunks) == 1
        assert chunks[0].text == "Hello, world."

    def test_long_text_multiple_chunks(self) -> None:
        chunker = RecursiveChunker(chunk_size=50, chunk_overlap=0)
        text = "First paragraph.\n\nSecond paragraph.\n\nThird paragraph about BERT."
        chunks = chunker.split_text(text, source_file="paper.pdf")
        assert len(chunks) >= 2
        combined = " ".join(c.text for c in chunks)
        assert "BERT" in combined

    def test_metadata_populated(self) -> None:
        chunker = RecursiveChunker(chunk_size=500, chunk_overlap=0)
        chunks = chunker.split_text("Some text.", source_file="paper.pdf", page_number=3)
        meta = chunks[0].metadata
        assert isinstance(meta, ChunkMetadata)
        assert meta.source_file == "paper.pdf"
        assert meta.page_number == 3
        assert meta.chunk_index == 0
        assert meta.total_chunks == 1

    def test_chunk_indices_sequential(self) -> None:
        chunker = RecursiveChunker(chunk_size=30, chunk_overlap=0)
        chunks = chunker.split_text("A" * 100, source_file="test.pdf")
        for i, chunk in enumerate(chunks):
            assert chunk.metadata.chunk_index == i
            assert chunk.metadata.total_chunks == len(chunks)

    def test_empty_text_no_chunks(self) -> None:
        chunker = RecursiveChunker()
        chunks = chunker.split_text("", source_file="test.pdf")
        assert len(chunks) == 0

    def test_overlap_produces_repeated_content(self) -> None:
        chunker = RecursiveChunker(chunk_size=50, chunk_overlap=10)
        text = "A" * 40 + "\n\n" + "B" * 40
        chunks = chunker.split_text(text, source_file="test.pdf")
        if len(chunks) >= 2:
            first_tail = chunks[0].text[-10:]
            assert first_tail in chunks[1].text

    def test_chunk_type(self) -> None:
        chunker = RecursiveChunker(chunk_size=50, chunk_overlap=0)
        chunks = chunker.split_text("Some content.", source_file="test.pdf")
        for chunk in chunks:
            assert isinstance(chunk, TextChunk)
            assert isinstance(chunk.metadata, ChunkMetadata)
