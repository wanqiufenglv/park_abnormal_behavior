"""Typed configuration loading and secret-safe fingerprints."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence


class ConfigurationError(ValueError):
    """Raised when a configuration file is invalid."""


@dataclass(frozen=True, slots=True)
class SecretValue:
    """A directly configured secret whose representation is always redacted."""

    _value: str = field(repr=False)

    def reveal(self) -> str:
        """Return the raw value only at the HTTP authorization boundary."""
        return self._value

    def __repr__(self) -> str:
        return "SecretValue('**********')"

    def __str__(self) -> str:
        return "**********"


@dataclass(frozen=True, slots=True)
class FallbackConfig:
    enabled: bool = True
    max_attempts: int = 2
    cooldown_seconds: float = 300.0


@dataclass(frozen=True, slots=True)
class ProviderConfig:
    name: str
    url: str
    model: str
    api_key: SecretValue
    stream: bool = False
    temperature: float = 0.4
    max_tokens: int = 8192
    timeout: float = 240.0
    chat_template_kwargs: Mapping[str, Any] = field(default_factory=dict)
    capabilities: tuple[str, ...] = ("text", "image")
    task_types: tuple[str, ...] = ("frame_observation",)
    weight: int = 1
    max_concurrency: int = 4
    adapter: str = "park_anomaly.model_pool:OpenAICompatibleAdapter"

    def __post_init__(self) -> None:
        if not self.name or not self.url or not self.model:
            raise ConfigurationError("provider name, url and model are required")
        if not self.api_key.reveal():
            raise ConfigurationError(f"provider {self.name!r} has an empty api_key")
        if self.max_concurrency < 1 or self.weight < 1:
            raise ConfigurationError("provider weight and max_concurrency must be positive")
        if self.timeout <= 0 or self.max_tokens < 1:
            raise ConfigurationError("provider timeout and max_tokens must be positive")


@dataclass(frozen=True, slots=True)
class VlmPoolConfig:
    strategy: str
    fallback: FallbackConfig
    providers: tuple[ProviderConfig, ...]
    failure_threshold: int = 3

    def __post_init__(self) -> None:
        if self.strategy != "least_busy_weighted_fallback":
            raise ConfigurationError(f"unsupported VLM pool strategy: {self.strategy}")
        if not self.providers:
            raise ConfigurationError("at least one VLM provider is required")
        if len({provider.name for provider in self.providers}) != len(self.providers):
            raise ConfigurationError("provider names must be unique")
        if self.fallback.max_attempts < 1 or self.failure_threshold < 1:
            raise ConfigurationError("attempt and failure thresholds must be positive")


@dataclass(frozen=True, slots=True)
class SamplingConfig:
    coarse_fps: float = 1.0
    fine_fps: float = 4.0
    context_frames: int = 4
    jpeg_quality: int = 85
    max_image_side: int = 1280


@dataclass(frozen=True, slots=True)
class ClipConfig:
    pre_roll_seconds: float = 5.0
    post_roll_seconds: float = 5.0
    video_codec: str = "libx264"


@dataclass(frozen=True, slots=True)
class BehaviorThresholds:
    boundary_seconds: float = 2.0
    boundary_min_observations: int = 3
    boundary_hysteresis_ratio: float = 0.01
    loitering_window_seconds: float = 60.0
    loitering_presence_ratio: float = 0.8
    loitering_direction_changes: int = 3
    loitering_path_displacement_ratio: float = 2.5
    loitering_revisit_count: int = 3
    stay_window_seconds: float = 120.0
    stay_presence_ratio: float = 0.8
    stay_max_diameter_ratio: float = 0.1
    stay_max_speed_ratio_per_second: float = 0.01
    missing_tolerance_seconds: float = 10.0


@dataclass(frozen=True, slots=True)
class PipelineConfig:
    video_workers: int = 2
    queue_size: int = 8
    checkpoint_every_frames: int = 1
    infer_label_from_parent: bool = True


@dataclass(frozen=True, slots=True)
class ZoneConfig:
    zone_id: str
    kind: str
    points: tuple[tuple[float, float], ...]
    behaviors: tuple[str, ...]

    def __post_init__(self) -> None:
        minimum = 3 if self.kind == "polygon" else 2
        if self.kind not in {"polygon", "line"}:
            raise ConfigurationError(f"zone {self.zone_id!r} has unsupported kind")
        if len(self.points) < minimum:
            raise ConfigurationError(f"zone {self.zone_id!r} needs at least {minimum} points")
        if any(not 0.0 <= value <= 1.0 for point in self.points for value in point):
            raise ConfigurationError(f"zone {self.zone_id!r} points must be normalized")


@dataclass(frozen=True, slots=True)
class CameraConfig:
    camera_id: str
    zones: tuple[ZoneConfig, ...]


@dataclass(frozen=True, slots=True)
class AppConfig:
    schema_version: str
    sampling: SamplingConfig
    clips: ClipConfig
    thresholds: BehaviorThresholds
    pipeline: PipelineConfig
    vlm_pool: VlmPoolConfig
    cameras: tuple[CameraConfig, ...]

    def camera(self, camera_id: str) -> CameraConfig:
        """Return a camera configuration by stable identifier."""
        for camera in self.cameras:
            if camera.camera_id == camera_id:
                return camera
        known = ", ".join(camera.camera_id for camera in self.cameras)
        raise ConfigurationError(f"unknown camera {camera_id!r}; configured: {known}")

    def fingerprint(self) -> str:
        """Return a deterministic SHA-256 excluding raw API keys."""
        encoded = json.dumps(_public_value(self), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _read_mapping(path: Path) -> Mapping[str, Any]:
    text = path.read_text(encoding="utf-8")
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        try:
            import yaml  # type: ignore[import-untyped]
        except ImportError as exc:
            raise ConfigurationError(
                "configuration is not JSON-compatible YAML; install PyYAML"
            ) from exc
        value = yaml.safe_load(text)
    if not isinstance(value, Mapping):
        raise ConfigurationError("configuration root must be a mapping")
    return value


def _provider(value: Mapping[str, Any]) -> ProviderConfig:
    return ProviderConfig(
        name=str(value["name"]),
        url=str(value["url"]),
        model=str(value["model"]),
        api_key=SecretValue(str(value["api_key"])),
        stream=bool(value.get("stream", False)),
        temperature=float(value.get("temperature", 0.4)),
        max_tokens=int(value.get("max_tokens", 8192)),
        timeout=float(value.get("timeout", 240)),
        chat_template_kwargs=dict(value.get("chat_template_kwargs", {})),
        capabilities=tuple(str(item) for item in value.get("capabilities", ())),
        task_types=tuple(str(item) for item in value.get("task_types", ())),
        weight=int(value.get("weight", 1)),
        max_concurrency=int(value.get("max_concurrency", 4)),
        adapter=str(value.get("adapter", "park_anomaly.model_pool:OpenAICompatibleAdapter")),
    )


def _zone(value: Mapping[str, Any]) -> ZoneConfig:
    raw_points = value.get("points", ())
    points = tuple((float(point[0]), float(point[1])) for point in raw_points)
    return ZoneConfig(
        zone_id=str(value["zone_id"]),
        kind=str(value.get("kind", "polygon")),
        points=points,
        behaviors=tuple(str(item) for item in value.get("behaviors", ())),
    )


def _cameras(values: Sequence[Mapping[str, Any]]) -> tuple[CameraConfig, ...]:
    return tuple(
        CameraConfig(
            camera_id=str(value["camera_id"]),
            zones=tuple(_zone(zone) for zone in value.get("zones", ())),
        )
        for value in values
    )


def load_config(path: Path, camera_path: Path | None = None) -> AppConfig:
    """Load application and optional camera override configuration."""
    raw = _read_mapping(path)
    fallback_raw = raw["vlm_pool"].get("fallback", {})
    providers = tuple(_provider(item) for item in raw["vlm_pool"]["providers"])
    camera_values = raw.get("cameras", ())
    if camera_path is not None:
        camera_values = _read_mapping(camera_path).get("cameras", ())
    config = AppConfig(
        schema_version=str(raw.get("schema_version", "1.0")),
        sampling=SamplingConfig(**raw.get("sampling", {})),
        clips=ClipConfig(**raw.get("clips", {})),
        thresholds=BehaviorThresholds(**raw.get("thresholds", {})),
        pipeline=PipelineConfig(**raw.get("pipeline", {})),
        vlm_pool=VlmPoolConfig(
            strategy=str(raw["vlm_pool"]["strategy"]),
            fallback=FallbackConfig(**fallback_raw),
            providers=providers,
            failure_threshold=int(raw["vlm_pool"].get("failure_threshold", 3)),
        ),
        cameras=_cameras(camera_values),
    )
    if config.sampling.coarse_fps <= 0 or config.sampling.fine_fps <= 0:
        raise ConfigurationError("sampling rates must be positive")
    if config.sampling.context_frames < 1:
        raise ConfigurationError("context_frames must be positive")
    if config.pipeline.video_workers < 1 or config.pipeline.queue_size < 1:
        raise ConfigurationError("pipeline concurrency settings must be positive")
    return config


def _public_value(value: Any) -> Any:
    if isinstance(value, SecretValue):
        return "<redacted>"
    if dataclasses.is_dataclass(value):
        return {
            item.name: _public_value(getattr(value, item.name))
            for item in dataclasses.fields(value)
        }
    if isinstance(value, Mapping):
        return {str(key): _public_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_public_value(item) for item in value]
    return value


def public_config(config: AppConfig) -> Mapping[str, Any]:
    """Return a representation safe for diagnostics and status commands."""
    result = _public_value(config)
    if not isinstance(result, Mapping):
        raise AssertionError("AppConfig must serialize to a mapping")
    return result
