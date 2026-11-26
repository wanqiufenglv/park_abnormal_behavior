"""Independent concurrent validation for generated ShareGPT video datasets."""

from __future__ import annotations

import csv
import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

from park_anomaly.domain import BehaviorLabel, QualityIssue
from park_anomaly.output import ROUTE_FILENAMES, _atomic_json
from park_anomaly.video import VideoBackendUnavailable, VideoDecodeError, probe_video

SECRET_PATTERN = re.compile(r"(?i)(bearer\s+\S+|sk-[a-z0-9_-]{8,})")
VALID_LABELS = {item.value for item in BehaviorLabel}
ZH_LABELS = {item.chinese: item.value for item in BehaviorLabel}


@dataclass(frozen=True, slots=True)
class ValidationReport:
    total: int
    passed: int
    failed: int
    warnings: int
    route_counts: Mapping[str, int]
    issue_counts: Mapping[str, int]
    issues: tuple[QualityIssue, ...]
    reference_agreement: Mapping[str, int | float] | None = None

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["issues"] = [asdict(issue) for issue in self.issues]
        return value


def validate_dataset(
    root: Path,
    *,
    workers: int = 4,
    validate_media: bool = True,
    reference_csv: Path | None = None,
) -> ValidationReport:
    """Validate a dataset with bounded concurrent media and schema checks."""
    root = root.resolve()
    records: list[tuple[str, int, Mapping[str, Any], BehaviorLabel]] = []
    issues: list[QualityIssue] = []
    route_counts: Counter[str] = Counter()
    datasets = [(label, root / filename) for label, filename in ROUTE_FILENAMES.items()]
    if not any(path.is_file() for _, path in datasets):
        expected = ", ".join(filename for filename in ROUTE_FILENAMES.values())
        raise FileNotFoundError(f"none of the routed datasets exist: {expected}")
    for expected_label, dataset in datasets:
        if not dataset.is_file():
            issues.append(
                QualityIssue("missing_route_file", f"missing routed file: {dataset.name}")
            )
            continue
        with dataset.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                try:
                    value = json.loads(line)
                except json.JSONDecodeError as exc:
                    issues.append(
                        QualityIssue(
                            "invalid_json", f"{dataset.name}:{line_number}: {exc}"
                        )
                    )
                    continue
                if not isinstance(value, Mapping):
                    issues.append(
                        QualityIssue(
                            "invalid_record",
                            f"{dataset.name}:{line_number} is not an object",
                        )
                    )
                    continue
                records.append((dataset.name, line_number, value, expected_label))
                route_counts[expected_label.value] += 1
    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        for record_issues in executor.map(
            lambda item: _validate_record(
                root, item[0], item[1], item[2], item[3], validate_media
            ),
            records,
        ):
            issues.extend(record_issues)
    identifiers = [str(record.get("id", "")) for _, _, record, _ in records]
    for identifier, count in Counter(identifiers).items():
        if identifier and count > 1:
            issues.append(QualityIssue("duplicate_id", f"ID appears {count} times", identifier))
    failed_ids = {item.sample_id for item in issues if item.severity == "error" and item.sample_id}
    unscoped_errors = sum(1 for item in issues if item.severity == "error" and not item.sample_id)
    passed = max(0, len(records) - len(failed_ids))
    failed = len(failed_ids) + unscoped_errors
    agreement = _reference_agreement(records, reference_csv) if reference_csv else None
    report = ValidationReport(
        total=len(records),
        passed=passed,
        failed=failed,
        warnings=sum(item.severity == "warning" for item in issues),
        route_counts={label.value: route_counts[label.value] for label in BehaviorLabel},
        issue_counts=dict(Counter(item.code for item in issues)),
        issues=tuple(issues),
        reference_agreement=agreement,
    )
    _atomic_json(root / "quality_report.json", report.to_dict())
    return report


def _validate_record(
    root: Path,
    source_name: str,
    line_number: int,
    record: Mapping[str, Any],
    expected_label: BehaviorLabel,
    validate_media: bool,
) -> list[QualityIssue]:
    sample_id = str(record.get("id", "")) or f"{source_name}:{line_number}"
    issues: list[QualityIssue] = []
    conversations = record.get("conversations")
    videos = record.get("videos")
    metadata = record.get("metadata")
    if not isinstance(conversations, list) or len(conversations) != 2:
        return [QualityIssue("conversations", "expected exactly two turns", sample_id)]
    if not isinstance(videos, list) or not videos:
        return [QualityIssue("videos", "at least one video is required", sample_id)]
    if not isinstance(metadata, Mapping):
        return [QualityIssue("metadata", "metadata object is required", sample_id)]
    human_value = str(conversations[0].get("value", ""))
    if human_value.count("<video>") != len(videos):
        issues.append(
            QualityIssue("placeholder_count", "video placeholders do not match", sample_id)
        )
    answer_text = str(conversations[1].get("value", "")).strip()
    if not answer_text:
        issues.append(
            QualityIssue("assistant_text", "assistant natural-language text is empty", sample_id)
        )
    label = record.get("label")
    label_zh = record.get("label_zh")
    if label not in VALID_LABELS:
        issues.append(QualityIssue("label", "undefined behavior label", sample_id))
    elif label != expected_label.value:
        issues.append(QualityIssue("route_label", "label does not match route file", sample_id))
    if label_zh not in ZH_LABELS:
        issues.append(QualityIssue("label_zh", "undefined Chinese label", sample_id))
    elif str(label_zh) not in answer_text:
        issues.append(
            QualityIssue("answer_behavior", "natural-language answer omits behavior", sample_id)
        )
    if metadata.get("label") != label or metadata.get("label_zh") != label_zh:
        issues.append(QualityIssue("metadata_label", "metadata label is inconsistent", sample_id))
    target_description = str(metadata.get("target_description", "")).strip()
    if not target_description or target_description not in answer_text:
        issues.append(
            QualityIssue(
                "target_description",
                "natural-language answer must identify the abnormal target",
                sample_id,
            )
        )
    try:
        confidence = float(metadata["confidence"])
        if not 0.0 <= confidence <= 1.0:
            raise ValueError
    except (KeyError, TypeError, ValueError):
        issues.append(QualityIssue("confidence", "confidence must be within 0..1", sample_id))
    if not str(metadata.get("reasoning_summary", "")).strip():
        issues.append(QualityIssue("reasoning_summary", "decision summary is required", sample_id))
    event_start: float | None = None
    event_end: float | None = None
    clip_start: float | None = None
    clip_end: float | None = None
    try:
        event_start = float(metadata["event_start_s"])
        event_end = float(metadata["event_end_s"])
        clip_start = float(metadata["clip_start_s"])
        clip_end = float(metadata["clip_end_s"])
        if not (0 <= clip_start <= event_start <= event_end <= clip_end):
            raise ValueError
    except (KeyError, TypeError, ValueError):
        issues.append(QualityIssue("time_range", "clip/event time range is invalid", sample_id))
    evidence = metadata.get("evidence")
    if not isinstance(evidence, list) or not evidence:
        issues.append(QualityIssue("evidence", "at least one evidence item is required", sample_id))
    elif clip_start is not None and clip_end is not None:
        for item in evidence:
            try:
                evidence_time = float(item["time_s"])
                if not clip_start <= evidence_time <= clip_end:
                    raise ValueError
            except (KeyError, TypeError, ValueError):
                issues.append(
                    QualityIssue("evidence_time", "evidence falls outside the clip", sample_id)
                )
                break
    thresholds = metadata.get("thresholds")
    if not isinstance(thresholds, Mapping):
        issues.append(QualityIssue("thresholds", "threshold evidence is required", sample_id))
    elif (
        event_start is not None
        and event_end is not None
        and metadata.get("label_source", "rule_engine") == "rule_engine"
    ):
        duration = event_end - event_start
        if label == BehaviorLabel.BOUNDARY_CROSSING.value:
            required = float(thresholds.get("duration_s", 0.0))
            observations = int(thresholds.get("min_observations", 0))
            if required <= 0 or observations < 1 or duration + 1e-6 < required:
                issues.append(
                    QualityIssue("boundary_threshold", "boundary threshold is not met", sample_id)
                )
        elif label in {
            BehaviorLabel.LOITERING.value,
            BehaviorLabel.PROLONGED_STAY.value,
        }:
            window = float(thresholds.get("window_s", 0.0))
            ratio = float(thresholds.get("presence_ratio", 0.0))
            if window <= 0 or not 0.0 < ratio <= 1.0 or duration + 1e-6 < window:
                issues.append(
                    QualityIssue("temporal_threshold", "temporal threshold is not met", sample_id)
                )
    required_metadata = {
        "source_video_id",
        "source_video_name",
        "camera_id",
        "zone_id",
        "target_id",
        "target_type",
        "target_description",
        "label",
        "label_zh",
        "confidence",
        "reasoning_summary",
        "evidence",
        "thresholds",
        "needs_review",
        "label_source",
        "model_trace_ids",
        "config_fingerprint",
        "prompt_version",
    }
    missing = sorted(required_metadata - set(metadata))
    if missing:
        issues.append(QualityIssue("traceability", f"missing fields: {missing}", sample_id))
    serialized = json.dumps(record, ensure_ascii=False)
    if SECRET_PATTERN.search(serialized):
        issues.append(
            QualityIssue("secret_leak", "record contains credential-like text", sample_id)
        )
    for relative in videos:
        media = (root / str(relative)).resolve()
        try:
            media.relative_to(root)
        except ValueError:
            issues.append(QualityIssue("unsafe_path", "video path escapes dataset root", sample_id))
            continue
        if not media.is_file():
            issues.append(QualityIssue("missing_media", f"missing {relative}", sample_id))
            continue
        if validate_media:
            try:
                info = probe_video(media)
                if info.duration_seconds <= 0:
                    issues.append(
                        QualityIssue("media_duration", "video duration is zero", sample_id)
                    )
            except VideoBackendUnavailable:
                issues.append(
                    QualityIssue(
                        "media_backend_unavailable",
                        "media exists but no FFmpeg/OpenCV backend is installed",
                        sample_id,
                        "warning",
                    )
                )
            except VideoDecodeError:
                issues.append(QualityIssue("media_decode", "video is not decodable", sample_id))
    return issues


def _reference_agreement(
    records: list[tuple[str, int, Mapping[str, Any], BehaviorLabel]],
    reference_csv: Path,
) -> Mapping[str, int | float]:
    labels: dict[str, str] = {}
    with reference_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            filename = Path(row.get("输出路径") or row.get("原路径") or row.get("文件名", "")).name
            label = ZH_LABELS.get(row.get("分类", ""))
            if filename and label:
                labels[filename] = label
    compared = 0
    matched = 0
    for _, _, record, _ in records:
        videos = record.get("videos", [])
        if not videos:
            continue
        metadata = record.get("metadata", {})
        filename = Path(
            str(metadata.get("source_video_name") or videos[0])
        ).name
        expected = labels.get(filename)
        if expected is None:
            continue
        compared += 1
        actual = record.get("label")
        matched += actual == expected
    return {
        "compared": compared,
        "matched": matched,
        "accuracy": round(matched / compared, 4) if compared else 0.0,
    }
