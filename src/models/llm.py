"""LLM provider abstraction"""

from abc import ABC, abstractmethod
from typing import Optional, List, Dict, Any, TypeVar, Type
from pydantic import BaseModel
import asyncio

T = TypeVar("T", bound=BaseModel)


class LLMProvider(ABC):
    """Base class for LLM providers"""

    @abstractmethod
    async def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        stream: bool = False,
    ) -> str:
        """Generate text from prompt"""
        pass

    @abstractmethod
    async def generate_structured(
        self,
        prompt: str,
        response_model: Type[T],
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
    ) -> T:
        """Generate structured output matching Pydantic model"""
        pass

    @abstractmethod
    async def count_tokens(self, text: str) -> int:
        """Count tokens in text"""
        pass

    @abstractmethod
    def calculate_cost(self, tokens: int, model: str) -> float:
        """Calculate cost for token usage"""
        pass

    @abstractmethod
    async def generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for texts"""
        pass

