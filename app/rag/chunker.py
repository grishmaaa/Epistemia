"""Text chunking for RAG ingestion.

Implements recursive character-based text splitting with configurable
chunk size, overlap, and metadata tracking per chunk.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ChunkMetadata:
    """Metadata attached to every text chunk."""

    source_file: str
    page_number: int
    chunk_index: int
    total_chunks: int


@dataclass
class TextChunk:
    """A text chunk with its metadata."""

    text: str
    metadata: ChunkMetadata


@dataclass
class RecursiveChunker:
    """Recursive character-based text splitter.

    Splits text using a hierarchy of separators, falling back to finer
    granularity when chunks exceed the target size.

    Args:
        chunk_size: Target number of characters per chunk.
        chunk_overlap: Number of overlapping characters between adjacent chunks.
        separators: Ordered list of separator strings to split on.
    """

    chunk_size: int = 512
    chunk_overlap: int = 50
    separators: list[str] = field(
        default_factory=lambda: ["\n\n", "\n", ". ", " ", ""]
    )

    def split_text(
        self,
        text: str,
        *,
        source_file: str = "",
        page_number: int = 0,
    ) -> list[TextChunk]:
        """Split text into chunks with metadata.

        Args:
            text: The text to split.
            source_file: Source filename for metadata.
            page_number: Page number for metadata.

        Returns:
            List of TextChunk objects with populated metadata.
        """
        raw_chunks = self._recursive_split(text, self.separators)

        # Merge small chunks and enforce overlap.
        merged = self._merge_with_overlap(raw_chunks)

        # Attach metadata.
        total = len(merged)
        return [
            TextChunk(
                text=chunk_text,
                metadata=ChunkMetadata(
                    source_file=source_file,
                    page_number=page_number,
                    chunk_index=i,
                    total_chunks=total,
                ),
            )
            for i, chunk_text in enumerate(merged)
        ]

    def _recursive_split(self, text: str, separators: list[str]) -> list[str]:
        """Recursively split text using the separator hierarchy."""
        if not text:
            return []

        if len(text) <= self.chunk_size:
            return [text]

        if not separators:
            # No separators left — hard split by chunk_size.
            return self._hard_split(text)

        separator = separators[0]
        remaining_separators = separators[1:]

        if separator == "":
            return self._hard_split(text)

        parts = text.split(separator)
        chunks: list[str] = []
        current = ""

        for part in parts:
            candidate = f"{current}{separator}{part}" if current else part

            if len(candidate) <= self.chunk_size:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                # If the part itself exceeds chunk_size, recurse with finer separator.
                if len(part) > self.chunk_size:
                    chunks.extend(self._recursive_split(part, remaining_separators))
                else:
                    current = part

        if current:
            chunks.append(current)

        return chunks

    def _hard_split(self, text: str) -> list[str]:
        """Split text into fixed-size chunks as a last resort."""
        chunks: list[str] = []
        start = 0
        while start < len(text):
            end = min(start + self.chunk_size, len(text))
            chunks.append(text[start:end])
            start = end
        return chunks

    def _merge_with_overlap(self, chunks: list[str]) -> list[str]:
        """Merge small chunks and apply overlap between adjacent chunks."""
        if not chunks:
            return []

        # First pass: merge consecutive small chunks.
        merged: list[str] = []
        current = ""
        for chunk in chunks:
            if not current:
                current = chunk
            elif len(current) + len(chunk) + 1 <= self.chunk_size:
                current = f"{current} {chunk}"
            else:
                merged.append(current.strip())
                current = chunk
        if current:
            merged.append(current.strip())

        if self.chunk_overlap <= 0 or len(merged) <= 1:
            return merged

        # Second pass: apply overlap.
        overlapped: list[str] = [merged[0]]
        for i in range(1, len(merged)):
            prev = merged[i - 1]
            overlap_text = prev[-self.chunk_overlap :] if len(prev) > self.chunk_overlap else prev
            overlapped.append(f"{overlap_text} {merged[i]}".strip())

        return overlapped
