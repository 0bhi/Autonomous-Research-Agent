"""Groq chat provider (OpenAI-compatible API)"""

import asyncio
import os
import json
import time
import logging
from typing import Optional, List, Type, TypeVar, Tuple
from openai import AsyncOpenAI
import tiktoken
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type, RetryCallState
from openai import APIError, RateLimitError, APITimeoutError, BadRequestError

from ..llm import LLMProvider
from ..structured_output import parse_structured_output
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)

logger = logging.getLogger(__name__)

# Groq free tier; use 0 for cost tracking or add pricing if needed
PRICING = {
    "meta-llama/llama-4-scout-17b-16e-instruct": {"input": 0.0, "output": 0.0},
}

# Rate limits: Use 80-90% of Groq API limits for meta-llama/llama-4-scout-17b-16e-instruct
# Actual limits: 30 RPM, 1K RPD, 30K TPM, 500K TPD
def _groq_rpm_limit() -> int:
    return int(os.getenv("GROQ_RPM_LIMIT", "25"))  # 85% of 30 RPM limit


def _groq_rpd_limit() -> int:
    return int(os.getenv("GROQ_RPD_LIMIT", "850"))  # 85% of 1K RPD limit


def _groq_tpm_limit() -> int:
    return int(os.getenv("GROQ_TPM_LIMIT", "25500"))  # 85% of 30K TPM limit


def _groq_tpd_limit() -> int:
    return int(os.getenv("GROQ_TPD_LIMIT", "425000"))  # 85% of 500K TPD limit


def _get_retry_after_from_exception(exc: BaseException) -> Optional[float]:
    """Extract retry-after value from exception if it's a RateLimitError with response headers."""
    if isinstance(exc, RateLimitError):
        # OpenAI SDK may expose response headers
        if hasattr(exc, 'response') and exc.response is not None:
            headers = getattr(exc.response, 'headers', {})
            retry_after = headers.get('retry-after') or headers.get('Retry-After')
            if retry_after:
                try:
                    return float(retry_after)
                except (ValueError, TypeError):
                    pass
        # Also check if it's in the error message or body
        if hasattr(exc, 'body'):
            try:
                body = json.loads(exc.body) if isinstance(exc.body, str) else exc.body
                if isinstance(body, dict) and 'retry_after' in body:
                    return float(body['retry_after'])
            except (json.JSONDecodeError, (ValueError, TypeError)):
                pass
    return None


def wait_with_retry_after(retry_state: RetryCallState) -> float:
    """Custom wait function that respects retry-after header."""
    exception = retry_state.outcome.exception()
    if exception:
        retry_after = _get_retry_after_from_exception(exception)
        if retry_after is not None:
            logger.warning(
                "Rate limit hit, waiting %s seconds (from retry-after header)",
                retry_after
            )
            return retry_after

    # Fall back to exponential backoff
    return wait_exponential(multiplier=1, min=2, max=30)(retry_state)


WINDOW_RPM_SECONDS = 60.0
WINDOW_RPD_SECONDS = 86400.0  # 24h


class GroqProvider(LLMProvider):
    """Groq LLM provider for chat (OpenAI-compatible). Does not provide embeddings.

    IMPORTANT: Llama 4 Scout on Groq does NOT reliably support tool/function calling
    for complex prompts (long context, report-writing tasks). It generates free-form
    text instead of JSON tool payloads, causing Groq to return 400 tool_use_failed.

    Strategy:
      - generate_structured() uses JSON mode (response_format={"type": "json_object"})
        with a schema-aware prompt. This is reliable for this model.
      - Function/tool calling fallback is intentionally removed.

    Rate-limited by RPM, RPD, TPM, TPD (rolling windows) when limits are set via env.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        default_model: str = "meta-llama/llama-4-scout-17b-16e-instruct",
    ):
        self.api_key = api_key or os.getenv("GROQ_API_KEY")
        if not self.api_key:
            raise ValueError("GROQ_API_KEY is required for GroqProvider")
        self.client = AsyncOpenAI(
            base_url="https://api.groq.com/openai/v1",
            api_key=self.api_key,
        )
        self.default_model = default_model
        # Llama tokenizer not in tiktoken; use cl100k_base as approximation
        self._encoding = tiktoken.get_encoding("cl100k_base")
        # Rate limiting: rolling windows (time_monotonic, tokens_or_zero for request-only)
        self._rpm_times: List[float] = []  # request times in last 60s
        self._rpd_times: List[float] = []  # request times in last 24h
        self._tpm_window: List[Tuple[float, int]] = []  # (time, tokens) in last 60s
        self._tpd_window: List[Tuple[float, int]] = []  # (time, tokens) in last 24h
        self._rate_limit_lock = asyncio.Lock()

    async def _wait_for_rpm_budget(self) -> None:
        """Wait until we have budget for 1 request in the current 1-minute window."""
        limit = max(1, _groq_rpm_limit())
        async with self._rate_limit_lock:
            now = time.monotonic()
            self._rpm_times = [t for t in self._rpm_times if now - t < WINDOW_RPM_SECONDS]
            while len(self._rpm_times) >= limit:
                if not self._rpm_times:
                    break
                oldest = min(self._rpm_times)
                sleep_for = WINDOW_RPM_SECONDS - (now - oldest)
                if sleep_for > 0:
                    await asyncio.sleep(min(sleep_for, WINDOW_RPM_SECONDS))
                now = time.monotonic()
                self._rpm_times = [t for t in self._rpm_times if now - t < WINDOW_RPM_SECONDS]

    async def _wait_for_rpd_budget(self) -> None:
        """Wait until we have budget for 1 request in the current 24-hour window."""
        limit = max(1, _groq_rpd_limit())
        async with self._rate_limit_lock:
            now = time.monotonic()
            self._rpd_times = [t for t in self._rpd_times if now - t < WINDOW_RPD_SECONDS]
            while len(self._rpd_times) >= limit:
                if not self._rpd_times:
                    break
                oldest = min(self._rpd_times)
                sleep_for = WINDOW_RPD_SECONDS - (now - oldest)
                if sleep_for > 0:
                    await asyncio.sleep(min(sleep_for, WINDOW_RPD_SECONDS))
                now = time.monotonic()
                self._rpd_times = [t for t in self._rpd_times if now - t < WINDOW_RPD_SECONDS]

    async def _wait_for_tpm_budget(self, tokens: int) -> None:
        """Wait until we have TPM budget for `tokens` in the current 1-minute window."""
        limit = max(1, _groq_tpm_limit())
        async with self._rate_limit_lock:
            now = time.monotonic()
            self._tpm_window = [(t, n) for t, n in self._tpm_window if now - t < WINDOW_RPM_SECONDS]
            current = sum(n for _, n in self._tpm_window)
            while current + tokens > limit:
                if not self._tpm_window:
                    break
                oldest = min(t for t, _ in self._tpm_window)
                sleep_for = WINDOW_RPM_SECONDS - (now - oldest)
                if sleep_for > 0:
                    await asyncio.sleep(min(sleep_for, WINDOW_RPM_SECONDS))
                now = time.monotonic()
                self._tpm_window = [(t, n) for t, n in self._tpm_window if now - t < WINDOW_RPM_SECONDS]
                current = sum(n for _, n in self._tpm_window)

    async def _wait_for_tpd_budget(self, tokens: int) -> None:
        """Wait until we have TPD budget for `tokens` in the current 24-hour window."""
        limit = max(1, _groq_tpd_limit())
        async with self._rate_limit_lock:
            now = time.monotonic()
            self._tpd_window = [(t, n) for t, n in self._tpd_window if now - t < WINDOW_RPD_SECONDS]
            current = sum(n for _, n in self._tpd_window)
            while current + tokens > limit:
                if not self._tpd_window:
                    break
                oldest = min(t for t, _ in self._tpd_window)
                sleep_for = WINDOW_RPD_SECONDS - (now - oldest)
                if sleep_for > 0:
                    await asyncio.sleep(min(sleep_for, WINDOW_RPD_SECONDS))
                now = time.monotonic()
                self._tpd_window = [(t, n) for t, n in self._tpd_window if now - t < WINDOW_RPD_SECONDS]
                current = sum(n for _, n in self._tpd_window)

    async def _record_usage(self, tokens: int) -> None:
        """Record one request and token usage for all rate-limit windows."""
        now = time.monotonic()
        async with self._rate_limit_lock:
            self._rpm_times.append(now)
            self._rpd_times.append(now)
            self._tpm_window.append((now, tokens))
            self._tpd_window.append((now, tokens))

    async def _extract_error_details(self, error: Exception) -> dict:
        """Extract detailed error information for debugging."""
        details = {
            "error_type": type(error).__name__,
            "error_message": str(error),
        }

        # Try to get HTTP response details
        if hasattr(error, 'response'):
            response = error.response
            details["has_response"] = True

            if hasattr(response, 'status_code'):
                details["status_code"] = response.status_code

            if hasattr(response, 'headers'):
                details["response_headers"] = dict(response.headers)

            if hasattr(response, 'text'):
                try:
                    error_body = json.loads(response.text)
                    details["error_body"] = error_body
                except (json.JSONDecodeError, AttributeError):
                    details["error_body_raw"] = str(response.text)[:1000]

        # Check for OpenAI-specific error codes
        if hasattr(error, 'code'):
            details["error_code"] = error.code

        return details

    async def _log_request_details(self, model: str, messages: List[dict], error: Exception):
        """Log request details for debugging 400 errors."""
        try:
            # Log sanitized request (don't log full content if it's huge)
            request_summary = {
                "model": model,
                "message_count": len(messages),
                "total_chars": sum(len(str(m.get("content", ""))) for m in messages),
            }

            # Log first and last message preview (first 100 chars)
            if messages:
                first_msg = str(messages[0].get("content", ""))[:100]
                last_msg = str(messages[-1].get("content", ""))[:100]
                request_summary["first_message_preview"] = first_msg
                request_summary["last_message_preview"] = last_msg

            # Get detailed error information
            error_details = await self._extract_error_details(error)

            logger.error(
                "Groq API 400 Bad Request - Request: %s, Error: %s",
                json.dumps(request_summary),
                json.dumps(error_details)
            )
        except Exception as log_err:
            logger.error("Failed to log request details: %s", log_err, exc_info=True)

    async def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        stream: bool = False,
        model: Optional[str] = None,
        json_mode: bool = False,
    ) -> str:
        model = model or self.default_model
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        # Estimate tokens for rate-limit wait (input + reserved for output)
        input_tokens = await self.count_tokens(prompt + (system_prompt or ""), model=model)
        estimated_tokens = input_tokens + (max_tokens or 2048)
        await self._wait_for_rpm_budget()
        await self._wait_for_rpd_budget()
        await self._wait_for_tpm_budget(estimated_tokens)
        await self._wait_for_tpd_budget(estimated_tokens)

        # Only add response_format when json_mode requested (for structured output).
        # Do NOT pass it for normal text — model output may not be valid JSON.
        extra_kwargs = {}
        if json_mode:
            extra_kwargs["response_format"] = {"type": "json_object"}

        @retry(
            stop=stop_after_attempt(3),
            wait=wait_with_retry_after,
            retry=retry_if_exception_type((APIError, RateLimitError, APITimeoutError)),
            reraise=True,
        )
        async def _generate():
            try:
                response = await self.client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    stream=stream,
                    **extra_kwargs,
                )
                if stream:
                    full_response = ""
                    async for chunk in response:
                        if chunk.choices[0].delta.content:
                            full_response += chunk.choices[0].delta.content
                    # Stream mode may not have usage; use estimate
                    await self._record_usage(estimated_tokens)
                    return full_response
                # Record actual usage when available
                total = 0
                if getattr(response, "usage", None) is not None:
                    total = getattr(response.usage, "total_tokens", 0) or (
                        getattr(response.usage, "input_tokens", 0) + getattr(response.usage, "output_tokens", 0)
                    )
                if total <= 0:
                    total = estimated_tokens
                await self._record_usage(total)
                return response.choices[0].message.content or ""
            except BadRequestError as e:
                # Log 400 errors with full context - don't retry these
                await self._log_request_details(model, messages, e)
                raise
            except RateLimitError as e:
                # Log 429 with retry-after info
                retry_after = _get_retry_after_from_exception(e)
                if retry_after:
                    logger.warning(
                        "Groq API rate limit (429) - retry-after: %s seconds",
                        retry_after
                    )
                else:
                    logger.warning("Groq API rate limit (429) - no retry-after header")
                raise

        return await _generate()

    async def generate_structured(
        self,
        prompt: str,
        response_model: Type[T],
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        model: Optional[str] = None,
    ) -> T:
        """
        Generate a structured (Pydantic) response using Groq's JSON mode.

        Llama 4 Scout on Groq ignores tool_choice for long/complex prompts and
        generates free-form text instead, which Groq rejects with 400 tool_use_failed.
        JSON mode (response_format={"type": "json_object"}) is used instead; the
        caller's prompt can ask for a report etc. — markdown inside a string field
        (e.g. {"report": "## Title\\n..."}) is fine.
        """
        model = model or self.default_model
        schema_str = json.dumps(response_model.model_json_schema(), indent=2)

        json_system = (
            (system_prompt + "\n\n" if system_prompt else "")
            + "You are a JSON-only responder. "
            + "Your entire response must be a single valid JSON object — "
            + "no markdown fences, no explanation, no text before or after the JSON."
        )

        structured_prompt = (
            f"{prompt}\n\n"
            "---\n"
            "Respond with ONLY a valid JSON object that matches this schema "
            "(no markdown, no extra text):\n"
            f"{schema_str}\n\n"
            "JSON response:"
        )

        response_text = await self.generate(
            prompt=structured_prompt,
            system_prompt=json_system,
            temperature=temperature,
            model=model,
            json_mode=True,
        )

        cleaned = response_text.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.split("```")[1]
            if cleaned.startswith("json"):
                cleaned = cleaned[4:]
            cleaned = cleaned.strip()

        parsed = parse_structured_output(cleaned, response_model)
        if parsed is None:
            logger.error(
                "generate_structured: parse failed after JSON mode. "
                "Raw response (first 500 chars): %s",
                response_text[:500],
            )
            raise ValueError(
                f"Failed to parse structured output from model. "
                f"Raw response: {response_text[:300]}"
            )
        return parsed

    async def count_tokens(self, text: str, model: Optional[str] = None) -> int:
        return len(self._encoding.encode(text))

    def calculate_cost(
        self, input_tokens: int, output_tokens: int, model: Optional[str] = None
    ) -> float:
        model = model or self.default_model
        pricing = PRICING.get(model, {"input": 0.0, "output": 0.0})
        return input_tokens * pricing["input"] + output_tokens * pricing["output"]

    async def generate_embeddings(
        self, texts: List[str], model: Optional[str] = None
    ) -> List[List[float]]:
        raise NotImplementedError(
            "GroqProvider does not support embeddings. Use a composite provider with Gemini for embeddings."
        )
