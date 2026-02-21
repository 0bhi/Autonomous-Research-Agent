"""Text chunking strategies"""

from typing import List, Dict, Any
import re


class ChunkingStrategy:
    """Base chunking strategy"""

    def chunk(self, text: str, **kwargs) -> List[Dict[str, Any]]:
        """Chunk text into segments"""
        raise NotImplementedError


class RecursiveCharacterChunker(ChunkingStrategy):
    """Recursive character-based chunking"""

    def __init__(
        self, chunk_size: int = 1000, chunk_overlap: int = 200, separators: List[str] = None
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or ["\n\n", "\n", ". ", " ", ""]

    def chunk(self, text: str, source: str = "", url: str = "") -> List[Dict[str, Any]]:
        """Chunk text recursively"""
        chunks = []

        # Try each separator in order
        for separator in self.separators:
            if separator == "":
                # Final fallback: character-level chunking
                chunks = self._chunk_by_characters(text)
                break

            splits = text.split(separator)
            if len(splits) > 1:
                chunks = self._merge_splits(splits, separator)
                break

        # Add metadata
        for i, chunk_text in enumerate(chunks):
            chunks[i] = {
                "text": chunk_text,
                "source": source,
                "url": url,
                "chunk_index": i,
            }

        return chunks

    def _merge_splits(self, splits: List[str], separator: str) -> List[str]:
        """Merge splits into chunks with overlap"""
        chunks = []
        current_chunk = ""

        for split in splits:
            if len(current_chunk) + len(split) + len(separator) <= self.chunk_size:
                current_chunk += separator + split if current_chunk else split
            else:
                if current_chunk:
                    chunks.append(current_chunk)
                # Start new chunk with overlap
                if self.chunk_overlap > 0 and current_chunk:
                    overlap_text = current_chunk[-self.chunk_overlap:]
                    current_chunk = overlap_text + separator + split
                else:
                    current_chunk = split

        if current_chunk:
            chunks.append(current_chunk)

        return chunks

    def _chunk_by_characters(self, text: str) -> List[str]:
        """Chunk by characters as final fallback"""
        chunks = []
        for i in range(0, len(text), self.chunk_size - self.chunk_overlap):
            chunk = text[i : i + self.chunk_size]
            chunks.append(chunk)
        return chunks


class SentenceChunker(ChunkingStrategy):
    """Sentence-based chunking"""

    def __init__(self, chunk_size: int = 10, chunk_overlap: int = 2):
        self.chunk_size = chunk_size  # Number of sentences
        self.chunk_overlap = chunk_overlap

    def chunk(self, text: str, source: str = "", url: str = "") -> List[Dict[str, Any]]:
        """Chunk text by sentences"""
        # Split into sentences
        sentences = re.split(r"[.!?]+", text)
        sentences = [s.strip() for s in sentences if s.strip()]

        chunks = []
        for i in range(0, len(sentences), self.chunk_size - self.chunk_overlap):
            chunk_sentences = sentences[i : i + self.chunk_size]
            chunk_text = ". ".join(chunk_sentences) + "."

            chunks.append({
                "text": chunk_text,
                "source": source,
                "url": url,
                "chunk_index": len(chunks),
            })

        return chunks


class SemanticChunker(ChunkingStrategy):
    """Semantic chunking (requires embeddings)"""

    def __init__(self, similarity_threshold: float = 0.7):
        self.similarity_threshold = similarity_threshold

    def chunk(
        self, text: str, embeddings: List[List[float]] = None, source: str = "", url: str = ""
    ) -> List[Dict[str, Any]]:
        """
        Chunk text semantically based on embedding similarity

        Note: This is a simplified version. Full implementation would
        compute embeddings and group by similarity.
        """
        # Fallback to sentence chunking if no embeddings
        if not embeddings:
            chunker = SentenceChunker()
            return chunker.chunk(text, source, url)

        # TODO: Implement semantic similarity-based chunking
        # For now, use sentence chunking
        chunker = SentenceChunker()
        return chunker.chunk(text, source, url)


def get_chunker(strategy: str = "recursive") -> ChunkingStrategy:
    """Get chunker by strategy name"""
    chunkers = {
        "recursive": RecursiveCharacterChunker(),
        "sentence": SentenceChunker(),
        "semantic": SemanticChunker(),
    }
    return chunkers.get(strategy, RecursiveCharacterChunker())

