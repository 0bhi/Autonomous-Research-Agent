"""Gemini embedding provider (embeddings only) via REST API. No SDK dependency."""

import logging
import math
import os
import asyncio
import time
from typing import List, Optional, Tuple

import httpx

from ..llm import LLMProvider

logger = logging.getLogger(__name__)


# Default output size to match existing Qdrant collection (OpenAI ada-002 size)
GEMINI_EMBEDDING_DIM = 1536
GEMINI_EMBED_BASE = "https://generativelanguage.googleapis.com/v1beta"

# Conservative heuristic: Gemini tokenizer can be ~3 chars/token; we use 2.5 to overestimate tokens (safer)
CHARS_PER_TOKEN = 2.5

# Rate limits: Gemini embedding API is 100 RPM, 30k TPM, 1K RPD. We use 80-90% of limits.
WINDOW_RPM_SECONDS = 60.0
WINDOW_RPD_SECONDS = 86400.0  # 24h

# Hard cap: Gemini API peak TPM limit - NEVER exceed this
GEMINI_PEAK_TPM_LIMIT = 30000


def _rpm_limit() -> int:
    return int(os.getenv("GEMINI_EMBED_RPM_LIMIT", "50"))


def _rpd_limit() -> int:
    return int(os.getenv("GEMINI_EMBED_RPD_LIMIT", "850"))


def _tpm_limit() -> int:
    """Get TPM limit, capped at GEMINI_PEAK_TPM_LIMIT (30K) to never exceed API limit."""
    user_limit = int(os.getenv("GEMINI_EMBED_TPM_LIMIT", "15000"))
    # Enforce hard cap: never allow more than 30K TPM
    return min(user_limit, GEMINI_PEAK_TPM_LIMIT)


def _batch_size() -> int:
    return int(os.getenv("GEMINI_EMBED_BATCH_SIZE", "5"))


def _min_interval_seconds() -> float:
    """Minimum seconds between requests to avoid burst limits."""
    return float(os.getenv("GEMINI_EMBED_MIN_INTERVAL_SECONDS", "1.2"))  # 50 RPM = 1 req per 1.2s

def _max_retries_429() -> int:
    return int(os.getenv("GEMINI_EMBED_429_MAX_RETRIES", "3"))


def _estimate_tokens(text: str) -> int:
    """Conservative token estimate for TPM; uses 2.5 chars/token to overestimate (safer)."""
    # Use ceiling division to overestimate tokens (round up)
    return max(1, math.ceil(len(text) / CHARS_PER_TOKEN))


class GeminiEmbeddingProvider(LLMProvider):
    """
    Gemini-based embedding provider using the REST API (httpx).
    Rate-limited by RPM, TPM (rolling 1-min), and RPD (rolling 24h). Uses 80-90% of API limits (100 RPM, 30k TPM, 1K RPD).
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "models/gemini-embedding-001",
        output_dimensionality: int = GEMINI_EMBEDDING_DIM,
    ):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not self.api_key:
            raise ValueError(
                "GEMINI_API_KEY or GOOGLE_API_KEY is required for GeminiEmbeddingProvider"
            )
        self.model = model
        self.output_dimensionality = output_dimensionality
        # Rolling windows: RPM (request times), RPD (request times), TPM (time, tokens)
        self._rpm_times: List[float] = []
        self._rpd_times: List[float] = []
        self._tpm_window: List[Tuple[float, int]] = []
        self._last_request_time: float = 0.0  # for min interval between requests
        self._rate_limit_lock = asyncio.Lock()

    async def _wait_for_rpm_budget(self) -> None:
        """Wait until we have budget for 1 request in the current 1-minute window."""
        limit = max(1, _rpm_limit())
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
        limit = max(1, _rpd_limit())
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
        """Wait until we have budget for `tokens` in the current 1-minute window.
        Enforces hard cap of GEMINI_PEAK_TPM_LIMIT (30K) to never exceed API limit."""
        limit = max(1, _tpm_limit())
        # Additional safety: ensure limit never exceeds hard cap
        limit = min(limit, GEMINI_PEAK_TPM_LIMIT)

        # Safety check: ensure requested tokens don't exceed hard cap
        if tokens > GEMINI_PEAK_TPM_LIMIT:
            raise ValueError(
                f"Requested tokens ({tokens}) exceed Gemini peak TPM limit ({GEMINI_PEAK_TPM_LIMIT})"
            )

        async with self._rate_limit_lock:
            now = time.monotonic()
            self._tpm_window = [(t, n) for t, n in self._tpm_window if now - t < WINDOW_RPM_SECONDS]
            current = sum(n for _, n in self._tpm_window)

            # Wait until we have budget for the requested tokens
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

            # Final safety check: ensure we never exceed the hard cap (failsafe)
            if current + tokens > GEMINI_PEAK_TPM_LIMIT:
                logger.error(
                    "TPM hard cap violation prevented: current=%s, requested=%s, cap=%s",
                    current, tokens, GEMINI_PEAK_TPM_LIMIT
                )
                raise ValueError(
                    f"Cannot proceed: would exceed Gemini peak TPM limit ({GEMINI_PEAK_TPM_LIMIT}). "
                    f"Current: {current}, Requested: {tokens}, Total: {current + tokens}"
                )

    def _record_request(self, tokens: int) -> None:
        """Record one request and token usage (call after successful request; hold lock from caller if needed).
        Includes safety check to ensure we never exceed the hard cap."""
        now = time.monotonic()
        # Clean old entries before checking
        self._tpm_window = [(t, n) for t, n in self._tpm_window if now - t < WINDOW_RPM_SECONDS]
        current = sum(n for _, n in self._tpm_window)

        # Safety check: ensure recording this won't exceed hard cap
        if current + tokens > GEMINI_PEAK_TPM_LIMIT:
            logger.error(
                "Attempted to record tokens that would exceed hard cap: current=%s, tokens=%s, cap=%s",
                current, tokens, GEMINI_PEAK_TPM_LIMIT
            )
            raise ValueError(
                f"Cannot record: would exceed Gemini peak TPM limit ({GEMINI_PEAK_TPM_LIMIT}). "
                f"Current: {current}, Tokens: {tokens}"
            )

        self._last_request_time = now
        self._rpm_times.append(now)
        self._rpd_times.append(now)
        self._tpm_window.append((now, tokens))

    async def _wait_for_min_interval(self) -> None:
        """Wait so at least min_interval has passed since the last request (avoids burst 429)."""
        interval = max(0.0, _min_interval_seconds())
        if interval <= 0:
            return
        async with self._rate_limit_lock:
            now = time.monotonic()
            elapsed = now - self._last_request_time if self._last_request_time else interval
            sleep_for = max(0.0, interval - elapsed)
        if sleep_for > 0:
            await asyncio.sleep(sleep_for)

    async def _record_usage(self, tokens: int) -> None:
        """Record request + token usage for RPM, RPD, TPM (call after successful _embed_one)."""
        async with self._rate_limit_lock:
            self._record_request(tokens)

    async def _embed_one(
        self, client: httpx.AsyncClient, text: str, model: str
    ) -> List[float]:
        url = f"{GEMINI_EMBED_BASE}/{model}:embedContent"
        payload = {
            "content": {"parts": [{"text": text}]},
            "outputDimensionality": self.output_dimensionality,
        }
        resp = await client.post(
            url,
            json=payload,
            params={"key": self.api_key},
            timeout=30.0,
        )
        resp.raise_for_status()
        data = resp.json()
        emb = data.get("embedding", {}).get("values")
        if not emb:
            raise ValueError("Gemini embed response missing embedding.values")
        return emb

    async def generate_embeddings(
        self, texts: List[str], model: Optional[str] = None
    ) -> List[List[float]]:
        model = (
            model if model and "gemini" in model.lower() else self.model
        )
        if not texts:
            return []

        total = len(texts)
        batch_size = max(1, _batch_size())
        max_retries = max(0, _max_retries_429())
        out: List[List[float]] = []

        logger.info("Gemini embedding: starting %s chunks (batch_size=%s)", total, batch_size)
        async with httpx.AsyncClient() as client:
            for i in range(0, total, batch_size):
                batch = texts[i : i + batch_size]
                batch_results = await self._embed_batch_with_retry(
                    client, batch, model, max_retries
                )
                out.extend(batch_results)
                done = min(i + batch_size, total)
                left = total - done
                logger.info("Gemini embedding: processed %s of %s (%s left)", done, total, left)

        return out

    async def _embed_batch_with_retry(
        self,
        client: httpx.AsyncClient,
        batch: List[str],
        model: str,
        max_retries: int,
    ) -> List[List[float]]:
        """Run one batch sequentially; rate-limited by RPM/RPD/TPM. On 429, retry if max_retries > 0."""
        last_error = None
        for attempt in range(max_retries + 1):
            try:
                results: List[List[float]] = []
                for text in batch:
                    tokens = _estimate_tokens(text)
                    await self._wait_for_rpm_budget()
                    await self._wait_for_rpd_budget()
                    await self._wait_for_tpm_budget(tokens)
                    await self._wait_for_min_interval()
                    emb = await self._embed_one(client, text, model)
                    await self._record_usage(tokens)
                    results.append(emb)
                return results
            except httpx.HTTPStatusError as e:
                last_error = e
                if e.response.status_code == 429 and attempt < max_retries:
                    retry_after = 60
                    h = e.response.headers.get("retry-after")
                    if h and h.isdigit():
                        retry_after = int(h)
                    retry_after = min(retry_after, 90)
                    logger.warning(
                        "Gemini embedding 429 Too Many Requests; retry %s/%s in %ss",
                        attempt + 1,
                        max_retries,
                        retry_after,
                    )
                    await asyncio.sleep(retry_after)
                    continue
                raise
        if last_error is not None:
            raise last_error
        return []

    async def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        stream: bool = False,
    ) -> str:
        raise NotImplementedError("GeminiEmbeddingProvider is for embeddings only")

    async def generate_structured(
        self,
        prompt: str,
        response_model,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
    ):
        raise NotImplementedError("GeminiEmbeddingProvider is for embeddings only")

    async def count_tokens(self, text: str) -> int:
        raise NotImplementedError("GeminiEmbeddingProvider is for embeddings only")

    def calculate_cost(
        self, input_tokens: int, output_tokens: int, model: Optional[str] = None
    ) -> float:
        return 0.0
