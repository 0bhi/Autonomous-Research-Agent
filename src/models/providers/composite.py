"""Composite LLM provider: Groq for chat, Gemini for embeddings."""

from typing import Optional, List, Type, TypeVar

from ..llm import LLMProvider
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class CompositeProvider(LLMProvider):
    """
    Uses a chat provider (e.g. Groq) for generate/generate_structured/count_tokens/cost
    and an embedding provider (e.g. Gemini) for generate_embeddings.
    """

    def __init__(
        self,
        chat_provider: LLMProvider,
        embedding_provider: LLMProvider,
    ):
        self.chat_provider = chat_provider
        self.embedding_provider = embedding_provider

    async def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        stream: bool = False,
    ) -> str:
        return await self.chat_provider.generate(
            prompt=prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=stream,
        )

    async def generate_structured(
        self,
        prompt: str,
        response_model: Type[T],
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
    ) -> T:
        return await self.chat_provider.generate_structured(
            prompt=prompt,
            response_model=response_model,
            system_prompt=system_prompt,
            temperature=temperature,
        )

    async def count_tokens(self, text: str) -> int:
        return await self.chat_provider.count_tokens(text)

    def calculate_cost(self, input_tokens: int, output_tokens: int, model: Optional[str] = None) -> float:
        return self.chat_provider.calculate_cost(input_tokens, output_tokens, model)

    async def generate_embeddings(
        self, texts: List[str], model: Optional[str] = None
    ) -> List[List[float]]:
        return await self.embedding_provider.generate_embeddings(texts, model=model)
