"""Multi-provider LLM API client using OpenAI-compatible endpoints.

Supports OpenAI, Groq, Together, and Mistral APIs through the unified
OpenAI SDK interface. Includes retry logic, circuit breaker, and
Prometheus metrics.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any

import structlog
from openai import APIConnectionError, APITimeoutError, AsyncOpenAI, RateLimitError

from app.config import Settings, get_settings
from app.metrics import LLM_REQUEST_DURATION, LLM_REQUEST_TOTAL, LLM_TOKENS_TOTAL

logger = structlog.stdlib.get_logger(__name__)

# Provider → base URL mapping for OpenAI-compatible APIs.
PROVIDER_BASE_URLS: dict[str, str] = {
    "openai": "https://api.openai.com/v1",
    "groq": "https://api.groq.com/openai/v1",
    "together": "https://api.together.xyz/v1",
    "mistral": "https://api.mistral.ai/v1",
}

# Exceptions that trigger automatic retry.
_RETRYABLE_ERRORS = (APIConnectionError, APITimeoutError, RateLimitError)


@dataclass
class LLMResponse:
    """Structured response from an LLM API call."""

    text: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    model: str
    finish_reason: str | None = None


@dataclass
class _CircuitBreakerState:
    """Internal state for the circuit breaker pattern."""

    consecutive_failures: int = 0
    open_until: float = 0.0  # Unix timestamp when the circuit closes again.
    threshold: int = 5
    cooldown_seconds: float = 30.0


@dataclass
class LLMClient:
    """Unified async LLM client using OpenAI-compatible APIs.

    Features:
      - Multi-provider support via base URL mapping.
      - Automatic retries with exponential backoff on transient errors.
      - Circuit breaker: fast-fails for 30s after 5 consecutive failures.
      - Prometheus metrics for request count, latency, and token usage.

    Args:
        settings: Application settings. If None, loads from environment.
        max_retries: Maximum number of retry attempts per request.
        request_timeout: Per-request timeout in seconds.
    """

    settings: Settings = field(default_factory=get_settings)
    max_retries: int = 3
    request_timeout: float = 120.0
    _client: AsyncOpenAI = field(init=False, repr=False)
    _circuit: _CircuitBreakerState = field(init=False, repr=False)

    def __post_init__(self) -> None:
        base_url = self.settings.llm_api_base_url
        if self.settings.llm_api_provider != "custom":
            base_url = PROVIDER_BASE_URLS.get(
                self.settings.llm_api_provider, base_url
            )

        self._client = AsyncOpenAI(
            api_key=self.settings.llm_api_key,
            base_url=base_url,
            timeout=self.request_timeout,
            max_retries=0,  # We handle retries ourselves.
        )
        self._circuit = _CircuitBreakerState()

        logger.info(
            "llm_client_initialized",
            provider=self.settings.llm_api_provider,
            model=self.settings.llm_model_name,
            base_url=base_url,
        )

    # --------------------------------------------------------------------- #
    # Public API
    # --------------------------------------------------------------------- #

    async def generate(
        self,
        prompt: str,
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
        stop: list[str] | None = None,
        json_mode: bool = False,
    ) -> LLMResponse:
        """Generate a completion from the LLM API.

        Args:
            prompt: The user prompt (inserted as a single user message).
            max_tokens: Maximum tokens to generate. Defaults to settings value.
            temperature: Sampling temperature. Defaults to settings value.
            stop: Optional stop sequences.
            json_mode: If True, request JSON output format.

        Returns:
            LLMResponse with the generated text and token usage.

        Raises:
            RuntimeError: If the circuit breaker is open or all retries exhausted.
        """
        self._check_circuit_breaker()

        max_tokens = max_tokens or self.settings.llm_max_tokens
        temperature = temperature if temperature is not None else self.settings.llm_temperature
        model = self.settings.llm_model_name
        provider = self.settings.llm_api_provider

        messages: list[dict[str, str]] = [{"role": "user", "content": prompt}]
        response_format = {"type": "json_object"} if json_mode else None

        last_error: Exception | None = None
        backoff_delays = [1.0, 2.0, 4.0]  # Exponential backoff schedule.

        for attempt in range(1, self.max_retries + 1):
            start = time.monotonic()
            try:
                create_kwargs: dict[str, Any] = {
                    "model": model,
                    "messages": messages,
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                }
                if stop:
                    create_kwargs["stop"] = stop
                if response_format:
                    create_kwargs["response_format"] = response_format
                response = await self._client.chat.completions.create(**create_kwargs)
                elapsed = time.monotonic() - start

                # Extract response data.
                choice = response.choices[0]
                usage = response.usage
                result = LLMResponse(
                    text=choice.message.content or "",
                    prompt_tokens=usage.prompt_tokens if usage else 0,
                    completion_tokens=usage.completion_tokens if usage else 0,
                    total_tokens=usage.total_tokens if usage else 0,
                    model=response.model,
                    finish_reason=choice.finish_reason,
                )

                # Record metrics.
                LLM_REQUEST_TOTAL.labels(
                    provider=provider, model=model, status="success"
                ).inc()
                LLM_REQUEST_DURATION.labels(
                    provider=provider, model=model
                ).observe(elapsed)
                if usage:
                    LLM_TOKENS_TOTAL.labels(
                        provider=provider, model=model, type="prompt"
                    ).inc(usage.prompt_tokens)
                    LLM_TOKENS_TOTAL.labels(
                        provider=provider, model=model, type="completion"
                    ).inc(usage.completion_tokens)

                # Reset circuit breaker on success.
                self._circuit.consecutive_failures = 0

                logger.info(
                    "llm_request_success",
                    provider=provider,
                    model=model,
                    attempt=attempt,
                    elapsed=round(elapsed, 3),
                    prompt_tokens=result.prompt_tokens,
                    completion_tokens=result.completion_tokens,
                )
                return result

            except _RETRYABLE_ERRORS as exc:
                elapsed = time.monotonic() - start
                last_error = exc
                LLM_REQUEST_TOTAL.labels(
                    provider=provider, model=model, status="error"
                ).inc()

                if attempt < self.max_retries:
                    delay = backoff_delays[attempt - 1]
                    logger.warning(
                        "llm_request_retry",
                        provider=provider,
                        model=model,
                        attempt=attempt,
                        error=str(exc),
                        retry_in=delay,
                    )
                    await asyncio.sleep(delay)
                else:
                    logger.error(
                        "llm_request_failed",
                        provider=provider,
                        model=model,
                        attempts=self.max_retries,
                        error=str(exc),
                    )

            except Exception as exc:
                elapsed = time.monotonic() - start
                LLM_REQUEST_TOTAL.labels(
                    provider=provider, model=model, status="error"
                ).inc()
                self._record_failure()
                logger.error(
                    "llm_request_unexpected_error",
                    provider=provider,
                    model=model,
                    error=str(exc),
                    error_type=type(exc).__name__,
                )
                raise RuntimeError(f"LLM API error: {exc}") from exc

        # All retries exhausted.
        self._record_failure()
        raise RuntimeError(
            f"LLM API failed after {self.max_retries} retries: {last_error}"
        )

    async def health_check(self) -> bool:
        """Check if the LLM API is reachable by generating a single token.

        Returns:
            True if the API responds successfully, False otherwise.
        """
        try:
            await self.generate("Hi", max_tokens=1, temperature=0.0)
            return True
        except Exception:
            logger.warning("llm_health_check_failed")
            return False

    async def close(self) -> None:
        """Close the underlying HTTP client."""
        await self._client.close()

    # --------------------------------------------------------------------- #
    # Circuit Breaker
    # --------------------------------------------------------------------- #

    def _check_circuit_breaker(self) -> None:
        """Raise if the circuit breaker is open."""
        if self._circuit.consecutive_failures >= self._circuit.threshold:
            now = time.monotonic()
            if now < self._circuit.open_until:
                raise RuntimeError(
                    f"Circuit breaker open — LLM API unavailable. "
                    f"Retrying in {self._circuit.open_until - now:.0f}s."
                )
            # Cooldown elapsed — allow one probe request.
            logger.info("circuit_breaker_half_open", failures=self._circuit.consecutive_failures)
            self._circuit.consecutive_failures = 0

    def _record_failure(self) -> None:
        """Record a failure and potentially open the circuit breaker."""
        self._circuit.consecutive_failures += 1
        if self._circuit.consecutive_failures >= self._circuit.threshold:
            self._circuit.open_until = time.monotonic() + self._circuit.cooldown_seconds
            logger.warning(
                "circuit_breaker_opened",
                failures=self._circuit.consecutive_failures,
                cooldown=self._circuit.cooldown_seconds,
            )
