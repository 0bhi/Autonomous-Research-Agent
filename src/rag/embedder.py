"""Embedding generation and utilities"""

from typing import List, Dict, Any, Optional
from src.models.llm import LLMProvider


class Embedder:
    """Embedding generator"""

    def __init__(self, llm_provider: LLMProvider, model: str = "text-embedding-ada-002"):
        self.llm_provider = llm_provider
        self.model = model
        self._embedding_cache: Dict[str, List[float]] = {}

    async def generate_embeddings(
        self, texts: List[str], use_cache: bool = True
    ) -> List[List[float]]:
        """
        Generate embeddings for texts

        Args:
            texts: List of texts to embed
            use_cache: Whether to use cache

        Returns:
            List of embedding vectors
        """
        # Check cache first
        if use_cache:
            cached_embeddings = []
            texts_to_embed = []
            indices_to_embed = []

            for i, text in enumerate(texts):
                text_hash = self._hash_text(text)
                if text_hash in self._embedding_cache:
                    cached_embeddings.append((i, self._embedding_cache[text_hash]))
                else:
                    texts_to_embed.append(text)
                    indices_to_embed.append(i)

            # Generate embeddings for uncached texts
            if texts_to_embed:
                new_embeddings = await self.llm_provider.generate_embeddings(
                    texts_to_embed, model=self.model
                )

                # Store in cache
                for text, embedding in zip(texts_to_embed, new_embeddings):
                    text_hash = self._hash_text(text)
                    self._embedding_cache[text_hash] = embedding

            # Combine cached and new embeddings
            all_embeddings = [None] * len(texts)
            for i, emb in cached_embeddings:
                all_embeddings[i] = emb
            for i, idx in enumerate(indices_to_embed):
                all_embeddings[idx] = new_embeddings[i]

            return all_embeddings
        else:
            # No cache, generate all
            return await self.llm_provider.generate_embeddings(texts, model=self.model)

    async def generate_embedding(self, text: str, use_cache: bool = True) -> List[float]:
        """Generate embedding for single text"""
        embeddings = await self.generate_embeddings([text], use_cache=use_cache)
        return embeddings[0] if embeddings else []

    def _hash_text(self, text: str) -> str:
        """Hash text for cache key"""
        import hashlib
        return hashlib.md5(text.encode()).hexdigest()

    def clear_cache(self):
        """Clear embedding cache"""
        self._embedding_cache.clear()

    def get_cache_size(self) -> int:
        """Get cache size"""
        return len(self._embedding_cache)

