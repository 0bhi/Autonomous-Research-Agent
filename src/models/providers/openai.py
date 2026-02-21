"""OpenAI provider implementation"""

import os
import json
from typing import Optional, List, Type, TypeVar, Dict, Any
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletion
import tiktoken
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
    retry_if_exception,
)
from openai import APIError, RateLimitError, APITimeoutError


def _is_retryable_openai_error(exc: BaseException) -> bool:
    """Retry on transient errors; do not retry on insufficient_quota (billing)."""
    if isinstance(exc, (APIError, APITimeoutError)):
        return True
    if isinstance(exc, RateLimitError):
        # Quota exhaustion won't resolve by retrying
        return "insufficient_quota" not in str(exc).lower()
    return False

from ..llm import LLMProvider
from ..structured_output import parse_structured_output
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)

# OpenAI pricing (as of 2024, update as needed)
PRICING = {
    "gpt-4": {"input": 0.03 / 1000, "output": 0.06 / 1000},
    "gpt-4-turbo-preview": {"input": 0.01 / 1000, "output": 0.03 / 1000},
    "gpt-3.5-turbo": {"input": 0.0015 / 1000, "output": 0.002 / 1000},
    "text-embedding-ada-002": {"input": 0.0001 / 1000, "output": 0.0},
}


class OpenAIProvider(LLMProvider):
    """OpenAI LLM provider"""

    def __init__(self, api_key: Optional[str] = None, default_model: str = "gpt-4"):
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OpenAI API key is required")

        self.client = AsyncOpenAI(api_key=self.api_key)
        self.default_model = default_model
        self.encoding = tiktoken.encoding_for_model(default_model)

    async def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        stream: bool = False,
        model: Optional[str] = None,
    ) -> str:
        """Generate text from prompt with retry logic"""
        model = model or self.default_model

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        @retry(
            stop=stop_after_attempt(3),
            wait=wait_exponential(multiplier=1, min=2, max=10),
            retry=retry_if_exception(_is_retryable_openai_error),
        )
        async def _generate():
            response = await self.client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=stream,
            )
            if stream:
                # Handle streaming
                full_response = ""
                async for chunk in response:
                    if chunk.choices[0].delta.content:
                        full_response += chunk.choices[0].delta.content
                return full_response
            else:
                return response.choices[0].message.content

        return await _generate()

    async def generate_structured(
        self,
        prompt: str,
        response_model: Type[T],
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        model: Optional[str] = None,
    ) -> T:
        """Generate structured output matching Pydantic model"""
        model = model or self.default_model

        # Add instruction for structured output
        structured_prompt = f"""{prompt}

Please respond with a valid JSON object matching this schema:
{response_model.model_json_schema()}

Return only the JSON object, no additional text."""

        response_text = await self.generate(
            prompt=structured_prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            model=model,
        )

        # Parse structured output
        parsed = parse_structured_output(response_text, response_model)
        if parsed is None:
            # Fallback: try with function calling
            return await self._generate_with_function_calling(
                prompt, response_model, system_prompt, temperature, model
            )

        return parsed

    async def _generate_with_function_calling(
        self,
        prompt: str,
        response_model: Type[T],
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        model: Optional[str] = None,
    ) -> T:
        """Generate structured output using function calling"""
        model = model or self.default_model

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        # Convert Pydantic model to OpenAI function schema
        function_schema = {
            "name": "format_response",
            "description": "Format the response",
            "parameters": response_model.model_json_schema(),
        }

        @retry(
            stop=stop_after_attempt(3),
            wait=wait_exponential(multiplier=1, min=2, max=10),
            retry=retry_if_exception(_is_retryable_openai_error),
        )
        async def _generate():
            response = await self.client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                tools=[{"type": "function", "function": function_schema}],
                tool_choice={"type": "function", "function": {"name": "format_response"}},
            )

            if response.choices[0].message.tool_calls:
                function_call = response.choices[0].message.tool_calls[0]
                arguments = json.loads(function_call.function.arguments)
                return response_model(**arguments)
            else:
                raise ValueError("No function call in response")

        return await _generate()

    async def count_tokens(self, text: str, model: Optional[str] = None) -> int:
        """Count tokens in text"""
        model = model or self.default_model
        try:
            encoding = tiktoken.encoding_for_model(model)
        except KeyError:
            # Fallback to cl100k_base (used by GPT-3.5 and GPT-4)
            encoding = tiktoken.get_encoding("cl100k_base")

        return len(encoding.encode(text))

    def calculate_cost(
        self, input_tokens: int, output_tokens: int, model: str = None
    ) -> float:
        """Calculate cost for token usage"""
        model = model or self.default_model

        if model not in PRICING:
            # Default to GPT-4 pricing if unknown
            model = "gpt-4"

        pricing = PRICING[model]
        input_cost = input_tokens * pricing["input"]
        output_cost = output_tokens * pricing["output"]

        return input_cost + output_cost

    async def generate_embeddings(
        self, texts: List[str], model: str = "text-embedding-ada-002"
    ) -> List[List[float]]:
        """Generate embeddings for texts"""
        @retry(
            stop=stop_after_attempt(3),
            wait=wait_exponential(multiplier=1, min=2, max=10),
            retry=retry_if_exception(_is_retryable_openai_error),
        )
        async def _generate():
            response = await self.client.embeddings.create(
                model=model,
                input=texts,
            )
            return [item.embedding for item in response.data]

        return await _generate()

    async def get_usage_stats(self, response: ChatCompletion) -> Dict[str, Any]:
        """Extract usage statistics from response"""
        if response.usage:
            return {
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens,
                "cost": self.calculate_cost(
                    response.usage.prompt_tokens,
                    response.usage.completion_tokens,
                    response.model,
                ),
            }
        return {}

