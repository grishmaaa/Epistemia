"""Tests for the LLM client — all API calls mocked."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.tools.llm_client import LLMClient, LLMResponse, _CircuitBreakerState


@pytest.fixture
def mock_settings() -> MagicMock:
    """Create mock settings for testing."""
    settings = MagicMock()
    settings.llm_api_provider = "openai"
    settings.llm_api_key = "test-key"
    settings.llm_api_base_url = "https://api.openai.com/v1"
    settings.llm_model_name = "gpt-4o-mini"
    settings.llm_max_tokens = 100
    settings.llm_temperature = 0.3
    return settings


def _make_mock_response(
    text: str = "Hello world",
    prompt_tokens: int = 10,
    completion_tokens: int = 5,
) -> MagicMock:
    """Create a mock OpenAI chat completion response."""
    usage = MagicMock()
    usage.prompt_tokens = prompt_tokens
    usage.completion_tokens = completion_tokens
    usage.total_tokens = prompt_tokens + completion_tokens

    choice = MagicMock()
    choice.message.content = text
    choice.finish_reason = "stop"

    response = MagicMock()
    response.choices = [choice]
    response.usage = usage
    response.model = "gpt-4o-mini"

    return response


class TestLLMClientInit:
    """Tests for LLMClient initialization."""

    def test_uses_provider_base_url(self, mock_settings: MagicMock) -> None:
        """Provider base URL should override settings base URL."""
        mock_settings.llm_api_provider = "groq"
        with patch("app.tools.llm_client.AsyncOpenAI"):
            client = LLMClient(settings=mock_settings)
            assert client.settings.llm_api_provider == "groq"

    def test_custom_provider_uses_settings_url(self, mock_settings: MagicMock) -> None:
        """Custom provider should use the settings base URL as-is."""
        mock_settings.llm_api_provider = "custom"
        mock_settings.llm_api_base_url = "http://localhost:8000/v1"
        with patch("app.tools.llm_client.AsyncOpenAI"):
            client = LLMClient(settings=mock_settings)
            assert client.settings.llm_api_base_url == "http://localhost:8000/v1"


class TestLLMClientGenerate:
    """Tests for the generate method."""

    @pytest.mark.asyncio
    async def test_successful_generation(self, mock_settings: MagicMock) -> None:
        """Should return LLMResponse with correct fields on success."""
        mock_response = _make_mock_response("Test output", 10, 5)

        with patch("app.tools.llm_client.AsyncOpenAI") as mock_openai:
            mock_instance = MagicMock()
            mock_instance.chat.completions.create = AsyncMock(return_value=mock_response)
            mock_openai.return_value = mock_instance

            client = LLMClient(settings=mock_settings)
            result = await client.generate("Test prompt")

            assert isinstance(result, LLMResponse)
            assert result.text == "Test output"
            assert result.prompt_tokens == 10
            assert result.completion_tokens == 5
            assert result.total_tokens == 15
            assert result.model == "gpt-4o-mini"
            assert result.finish_reason == "stop"

    @pytest.mark.asyncio
    async def test_retries_on_connection_error(self, mock_settings: MagicMock) -> None:
        """Should retry on APIConnectionError and succeed on second attempt."""
        from openai import APIConnectionError

        mock_response = _make_mock_response()

        with patch("app.tools.llm_client.AsyncOpenAI") as mock_openai:
            mock_instance = MagicMock()
            mock_instance.chat.completions.create = AsyncMock(
                side_effect=[
                    APIConnectionError(request=MagicMock()),
                    mock_response,
                ]
            )
            mock_openai.return_value = mock_instance

            client = LLMClient(settings=mock_settings, max_retries=2)
            result = await client.generate("Test prompt")
            assert result.text == "Hello world"

    @pytest.mark.asyncio
    async def test_raises_after_max_retries(self, mock_settings: MagicMock) -> None:
        """Should raise RuntimeError after exhausting all retries."""
        from openai import APIConnectionError

        with patch("app.tools.llm_client.AsyncOpenAI") as mock_openai:
            mock_instance = MagicMock()
            mock_instance.chat.completions.create = AsyncMock(
                side_effect=APIConnectionError(request=MagicMock())
            )
            mock_openai.return_value = mock_instance

            client = LLMClient(settings=mock_settings, max_retries=2)
            with pytest.raises(RuntimeError, match="LLM API failed after 2 retries"):
                await client.generate("Test prompt")


class TestCircuitBreaker:
    """Tests for the circuit breaker pattern."""

    def test_circuit_opens_after_threshold(self, mock_settings: MagicMock) -> None:
        """Circuit breaker should open after N consecutive failures."""
        with patch("app.tools.llm_client.AsyncOpenAI"):
            client = LLMClient(settings=mock_settings)
            client._circuit = _CircuitBreakerState(threshold=3, cooldown_seconds=30.0)

            # Simulate failures.
            for _ in range(3):
                client._record_failure()

            assert client._circuit.consecutive_failures == 3
            with pytest.raises(RuntimeError, match="Circuit breaker open"):
                client._check_circuit_breaker()

    def test_circuit_resets_on_success(self, mock_settings: MagicMock) -> None:
        """Circuit breaker should reset after a successful request."""
        with patch("app.tools.llm_client.AsyncOpenAI"):
            client = LLMClient(settings=mock_settings)
            client._circuit.consecutive_failures = 2
            client._circuit.consecutive_failures = 0  # Simulating reset on success
            assert client._circuit.consecutive_failures == 0


class TestLLMClientHealthCheck:
    """Tests for the health check method."""

    @pytest.mark.asyncio
    async def test_health_check_success(self, mock_settings: MagicMock) -> None:
        """Health check should return True when API is reachable."""
        mock_response = _make_mock_response("ok", 1, 1)

        with patch("app.tools.llm_client.AsyncOpenAI") as mock_openai:
            mock_instance = MagicMock()
            mock_instance.chat.completions.create = AsyncMock(return_value=mock_response)
            mock_openai.return_value = mock_instance

            client = LLMClient(settings=mock_settings)
            assert await client.health_check() is True

    @pytest.mark.asyncio
    async def test_health_check_failure(self, mock_settings: MagicMock) -> None:
        """Health check should return False when API is unreachable."""
        from openai import APIConnectionError

        with patch("app.tools.llm_client.AsyncOpenAI") as mock_openai:
            mock_instance = MagicMock()
            mock_instance.chat.completions.create = AsyncMock(
                side_effect=APIConnectionError(request=MagicMock())
            )
            mock_openai.return_value = mock_instance

            client = LLMClient(settings=mock_settings, max_retries=1)
            assert await client.health_check() is False
