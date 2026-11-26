"""Dynamic OpenAI-compatible multimodal model pool with circuit breaking."""

from __future__ import annotations

import asyncio
import importlib
import json
import random
import re
import time
import urllib.error
import urllib.request
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol

from park_anomaly.compat import StrEnum
from park_anomaly.config import ProviderConfig, VlmPoolConfig
from park_anomaly.domain import ModelRequest, ModelResponse


class ProviderFailure(RuntimeError):
    """A sanitized provider error carrying retry semantics."""

    def __init__(self, message: str, *, retriable: bool) -> None:
        super().__init__(message)
        self.retriable = retriable


class ModelPoolUnavailable(RuntimeError):
    """Raised when no provider can serve a request within its attempt budget."""


class CircuitState(StrEnum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"
    DISABLED = "disabled"


class VlmAdapter(Protocol):
    """Protocol implemented by dynamically loaded provider clients."""

    async def complete(self, request: ModelRequest) -> tuple[Mapping[str, Any], str | None]:
        """Return parsed JSON content and an optional upstream request ID."""

    async def close(self) -> None:
        """Release provider resources."""


class OpenAICompatibleAdapter:
    """OpenAI-compatible chat completions adapter for image and text prompts."""

    def __init__(self, config: ProviderConfig) -> None:
        self.config = config
        try:
            import httpx
        except ImportError:
            httpx = None
        self._httpx = httpx
        self._client = (
            httpx.AsyncClient(
                timeout=httpx.Timeout(config.timeout),
                limits=httpx.Limits(max_connections=config.max_concurrency),
            )
            if httpx is not None
            else None
        )

    async def complete(self, request: ModelRequest) -> tuple[Mapping[str, Any], str | None]:
        content: list[dict[str, Any]] = [{"type": "text", "text": request.prompt}]
        content.extend(
            {"type": "image_url", "image_url": {"url": image}} for image in request.images
        )
        body: dict[str, Any] = {
            "model": self.config.model,
            "messages": [{"role": "user", "content": content}],
            "stream": self.config.stream,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
        }
        if self.config.chat_template_kwargs:
            body["chat_template_kwargs"] = dict(self.config.chat_template_kwargs)
        headers = {
            "Authorization": f"Bearer {self.config.api_key.reveal()}",
            "Content-Type": "application/json",
            "X-Request-ID": request.request_id,
        }
        if self._client is None:
            return await asyncio.to_thread(self._complete_with_urllib, body, headers)
        try:
            response = await self._client.post(self.config.url, headers=headers, json=body)
        except self._httpx.TimeoutException as exc:
            raise ProviderFailure("provider request timed out", retriable=True) from exc
        except self._httpx.TransportError as exc:
            raise ProviderFailure("provider transport failure", retriable=True) from exc
        if response.status_code in {401, 403}:
            raise ProviderFailure("provider authentication failed", retriable=False)
        if response.status_code == 429 or response.status_code >= 500:
            raise ProviderFailure(
                f"provider temporary HTTP {response.status_code}", retriable=True
            )
        if response.status_code >= 400:
            raise ProviderFailure(
                f"provider rejected request with HTTP {response.status_code}", retriable=False
            )
        if len(response.content) > 10 * 1024 * 1024:
            raise ProviderFailure("provider response exceeded 10 MiB", retriable=False)
        try:
            data = response.json()
            parsed = _parse_response_envelope(data)
        except (KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise ProviderFailure(
                "provider returned an invalid observation JSON schema", retriable=True
            ) from exc
        upstream_id = str(data.get("id")) if data.get("id") is not None else None
        return parsed, upstream_id

    def _complete_with_urllib(
        self, body: Mapping[str, Any], headers: Mapping[str, str]
    ) -> tuple[Mapping[str, Any], str | None]:
        encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            self.config.url,
            data=encoded,
            headers=dict(headers),
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.config.timeout) as response:
                payload = response.read(10 * 1024 * 1024 + 1)
                if len(payload) > 10 * 1024 * 1024:
                    raise ProviderFailure(
                        "provider response exceeded 10 MiB", retriable=False
                    )
                data = json.loads(payload.decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code in {401, 403}:
                raise ProviderFailure("provider authentication failed", retriable=False) from exc
            if exc.code == 429 or exc.code >= 500:
                raise ProviderFailure(
                    f"provider temporary HTTP {exc.code}", retriable=True
                ) from exc
            raise ProviderFailure(
                f"provider rejected request with HTTP {exc.code}", retriable=False
            ) from exc
        except (TimeoutError, urllib.error.URLError) as exc:
            raise ProviderFailure("provider transport failure", retriable=True) from exc
        try:
            parsed = _parse_response_envelope(data)
        except (KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise ProviderFailure(
                "provider returned an invalid observation JSON schema", retriable=True
            ) from exc
        upstream_id = str(data.get("id")) if data.get("id") is not None else None
        return parsed, upstream_id

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()


class MockAdapter:
    """Deterministic no-network adapter for unit and smoke tests."""

    def __init__(
        self,
        config: ProviderConfig,
        responses: list[Mapping[str, Any] | Exception] | None = None,
        delay_seconds: float = 0.0,
    ) -> None:
        self.config = config
        self.responses = deque(responses or [{"observations": []}])
        self.delay_seconds = delay_seconds
        self.calls = 0

    async def complete(self, request: ModelRequest) -> tuple[Mapping[str, Any], str | None]:
        del request
        self.calls += 1
        if self.delay_seconds:
            await asyncio.sleep(self.delay_seconds)
        value = self.responses[0] if len(self.responses) == 1 else self.responses.popleft()
        if isinstance(value, Exception):
            raise value
        return value, f"mock-{self.calls}"

    async def close(self) -> None:
        return None


@dataclass(slots=True)
class ProviderRuntime:
    config: ProviderConfig
    adapter: VlmAdapter
    semaphore: asyncio.Semaphore = field(init=False)
    in_flight: int = 0
    successes: int = 0
    failures: int = 0
    consecutive_failures: int = 0
    state: CircuitState = CircuitState.CLOSED
    open_until: float = 0.0
    half_open_in_flight: bool = False
    latency_samples: deque[float] = field(default_factory=lambda: deque(maxlen=100))

    def __post_init__(self) -> None:
        self.semaphore = asyncio.Semaphore(self.config.max_concurrency)

    def available(self, now: float, request: ModelRequest) -> bool:
        if request.task_type not in self.config.task_types:
            return False
        if request.images and "image" not in self.config.capabilities:
            return False
        if self.state is CircuitState.DISABLED:
            return False
        if self.state is CircuitState.OPEN:
            if now < self.open_until:
                return False
            self.state = CircuitState.HALF_OPEN
        if self.state is CircuitState.HALF_OPEN and self.half_open_in_flight:
            return False
        return True

    @property
    def average_latency(self) -> float:
        if not self.latency_samples:
            return 0.0
        return sum(self.latency_samples) / len(self.latency_samples)


class VlmPool:
    """Least-busy weighted pool with a bounded cross-provider attempt budget."""

    def __init__(
        self,
        config: VlmPoolConfig,
        adapters: Mapping[str, VlmAdapter] | None = None,
        *,
        clock: Any = time.monotonic,
        randomizer: random.Random | None = None,
    ) -> None:
        self.config = config
        self._clock = clock
        self._random = randomizer or random.Random()
        supplied = adapters or {}
        self._providers: list[ProviderRuntime] = []
        for provider in config.providers:
            adapter = supplied.get(provider.name) or _load_adapter(provider)
            self._providers.append(ProviderRuntime(provider, adapter))

    async def complete(self, request: ModelRequest) -> ModelResponse:
        """Execute a request with health-aware fallback and no retry explosion."""
        attempted: set[str] = set()
        errors: list[str] = []
        attempt_limit = self.config.fallback.max_attempts if self.config.fallback.enabled else 1
        for attempt in range(1, attempt_limit + 1):
            runtime = self._select(request, attempted)
            if runtime is None:
                break
            attempted.add(runtime.config.name)
            started = self._clock()
            if runtime.state is CircuitState.HALF_OPEN:
                runtime.half_open_in_flight = True
            runtime.in_flight += 1
            acquired = False
            try:
                await runtime.semaphore.acquire()
                acquired = True
                try:
                    payload, upstream_id = await asyncio.wait_for(
                        runtime.adapter.complete(request), timeout=runtime.config.timeout
                    )
                except asyncio.TimeoutError:
                    error = ProviderFailure("provider request timed out", retriable=True)
                    self._mark_failure(runtime, error)
                    errors.append(f"{runtime.config.name}: timeout")
                    continue
                except ProviderFailure as error:
                    self._mark_failure(runtime, error)
                    errors.append(f"{runtime.config.name}: {error}")
                    if not error.retriable:
                        raise error
                    continue
                except Exception as exc:
                    error = ProviderFailure("unexpected provider failure", retriable=True)
                    self._mark_failure(runtime, error)
                    errors.append(f"{runtime.config.name}: {type(exc).__name__}")
                    continue
                else:
                    latency = max(0.0, self._clock() - started)
                    self._mark_success(runtime, latency)
                    return ModelResponse(
                        request_id=request.request_id,
                        provider=runtime.config.name,
                        model=runtime.config.model,
                        content=payload,
                        latency_seconds=latency,
                        attempts=attempt,
                        upstream_request_id=upstream_id,
                    )
            finally:
                if acquired:
                    runtime.semaphore.release()
                runtime.in_flight -= 1
                runtime.half_open_in_flight = False
        summary = "; ".join(errors) if errors else "no eligible provider"
        raise ModelPoolUnavailable(
            f"model pool exhausted after {len(attempted)} attempts: {summary}"
        )

    def _select(
        self, request: ModelRequest, attempted: set[str]
    ) -> ProviderRuntime | None:
        now = self._clock()
        candidates = [
            provider
            for provider in self._providers
            if provider.config.name not in attempted and provider.available(now, request)
        ]
        if not candidates:
            return None
        minimum = min(
            provider.in_flight / provider.config.max_concurrency for provider in candidates
        )
        least_busy = [
            provider
            for provider in candidates
            if provider.in_flight / provider.config.max_concurrency == minimum
        ]
        return self._random.choices(
            least_busy, weights=[item.config.weight for item in least_busy], k=1
        )[0]

    def _mark_failure(self, runtime: ProviderRuntime, error: ProviderFailure) -> None:
        runtime.failures += 1
        runtime.consecutive_failures += 1
        if not error.retriable:
            runtime.state = CircuitState.DISABLED
            return
        if runtime.consecutive_failures >= self.config.failure_threshold:
            runtime.state = CircuitState.OPEN
            runtime.open_until = self._clock() + self.config.fallback.cooldown_seconds

    @staticmethod
    def _mark_success(runtime: ProviderRuntime, latency: float) -> None:
        runtime.successes += 1
        runtime.consecutive_failures = 0
        runtime.state = CircuitState.CLOSED
        runtime.latency_samples.append(latency)

    def status(self) -> list[dict[str, Any]]:
        """Return secret-free provider status for logs and the CLI."""
        now = self._clock()
        return [
            {
                "name": item.config.name,
                "model": item.config.model,
                "state": item.state.value,
                "in_flight": item.in_flight,
                "max_concurrency": item.config.max_concurrency,
                "successes": item.successes,
                "failures": item.failures,
                "average_latency_seconds": round(item.average_latency, 4),
                "cooldown_remaining_seconds": round(max(0.0, item.open_until - now), 3),
            }
            for item in self._providers
        ]

    async def close(self) -> None:
        """Close all adapters, even if one close operation fails."""
        await asyncio.gather(
            *(provider.adapter.close() for provider in self._providers),
            return_exceptions=True,
        )


def _load_adapter(config: ProviderConfig) -> VlmAdapter:
    module_name, separator, attribute = config.adapter.partition(":")
    if not separator or not module_name or not attribute:
        raise ValueError(f"invalid adapter path for provider {config.name!r}")
    module = importlib.import_module(module_name)
    adapter_class = getattr(module, attribute)
    return adapter_class(config)


def _parse_json_content(value: Any) -> Mapping[str, Any]:
    if isinstance(value, list):
        value = "".join(
            str(item.get("text", "")) for item in value if isinstance(item, Mapping)
        )
    if isinstance(value, Mapping):
        return value
    if not isinstance(value, str):
        raise ValueError("assistant content is not text or an object")
    cleaned = value.strip().lstrip("\ufeff")
    cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
    fenced = re.search(r"```(?:json)?\s*(.*?)\s*```", cleaned, re.DOTALL | re.IGNORECASE)
    if fenced:
        cleaned = fenced.group(1).strip()
    parsed = _decode_first_json_value(cleaned)
    if isinstance(parsed, str):
        parsed = _decode_first_json_value(parsed.strip())
    if isinstance(parsed, list):
        return {"observations": parsed}
    if not isinstance(parsed, Mapping):
        raise ValueError("assistant JSON content must be an object")
    return parsed


def _parse_response_envelope(value: Any) -> Mapping[str, Any]:
    """Extract and validate observations from common gateway response envelopes."""
    envelope = value
    for _ in range(3):
        if isinstance(envelope, Mapping) and "choices" in envelope:
            break
        if not isinstance(envelope, Mapping):
            break
        nested = next(
            (
                envelope[key]
                for key in ("data", "result", "response")
                if key in envelope
            ),
            None,
        )
        if nested is None:
            break
        envelope = nested
    if isinstance(envelope, Mapping) and isinstance(envelope.get("observations"), list):
        parsed = envelope
    else:
        choices = envelope["choices"]
        if not isinstance(choices, list) or not choices:
            raise ValueError("response has no choices")
        choice = choices[0]
        if not isinstance(choice, Mapping):
            raise ValueError("response choice is not an object")
        message = choice.get("message", choice)
        if not isinstance(message, Mapping):
            raise ValueError("response message is not an object")
        content = message.get("content")
        if content is None or content == "":
            content = message.get("reasoning_content")
        parsed = _parse_json_content(content)
    observations = next(
        (
            parsed[key]
            for key in (
                "observations",
                "detections",
                "objects",
                "targets",
                "people",
                "persons",
            )
            if key in parsed
        ),
        None,
    )
    if observations is None and ("bbox" in parsed or "bbox_2d" in parsed):
        observations = [parsed]
    if not isinstance(observations, list):
        raise ValueError("observations must be a list")
    return {**parsed, "observations": _normalize_observations(observations)}


def _normalize_observations(values: list[Any]) -> list[dict[str, Any]]:
    """Normalize common Qwen detection aliases without weakening validation."""
    observations: list[dict[str, Any]] = []
    for index, value in enumerate(values, 1):
        if not isinstance(value, Mapping):
            raise ValueError("each observation must be an object")
        bbox = value.get("bbox", value.get("bbox_2d"))
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            raise ValueError("each observation must contain bbox or bbox_2d")
        bbox_values = [float(item) for item in bbox]
        if any(item < 0 or item > 1000 for item in bbox_values):
            raise ValueError("observation bbox coordinates must be within 0..1000")
        if bbox_values[0] >= bbox_values[2] or bbox_values[1] >= bbox_values[3]:
            raise ValueError("observation bbox coordinates must be ordered")
        object_type = str(
            value.get("object_type")
            or value.get("category")
            or value.get("label")
            or "object"
        )
        target_id = str(
            value.get("target_id")
            or value.get("track_id")
            or value.get("id")
            or f"{object_type}_{index}"
        )
        foot = value.get("foot_point")
        if foot is None:
            foot = [(bbox_values[0] + bbox_values[2]) / 2.0, bbox_values[3]]
        if not isinstance(foot, (list, tuple)) or len(foot) != 2:
            raise ValueError("observation foot_point must contain two coordinates")
        foot_values = [float(item) for item in foot]
        if any(item < 0 or item > 1000 for item in foot_values):
            raise ValueError("observation foot_point coordinates must be within 0..1000")
        confidence = float(value.get("confidence", value.get("score", 0.5)))
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("observation confidence must be within 0..1")
        observations.append(
            {
                "target_id": target_id,
                "object_type": object_type,
                "description": str(
                    value.get("description")
                    or value.get("object_description")
                    or value.get("label")
                    or target_id
                ),
                "bbox": bbox_values,
                "foot_point": foot_values,
                "confidence": confidence,
                "visible": bool(value.get("visible", True)),
                "action": str(value.get("action", value.get("behavior", ""))),
            }
        )
    return observations


def _decode_first_json_value(value: str) -> Any:
    """Decode a JSON value even when the model adds short surrounding prose."""
    try:
        return json.loads(value)
    except json.JSONDecodeError as original:
        decoder = json.JSONDecoder()
        for index, character in enumerate(value):
            if character not in "{[\"":
                continue
            try:
                parsed, _ = decoder.raw_decode(value[index:])
            except json.JSONDecodeError:
                continue
            return parsed
        raise original
