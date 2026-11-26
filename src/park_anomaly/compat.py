"""Small compatibility helpers for supported Python versions."""

from __future__ import annotations

try:
    from datetime import UTC as UTC
except ImportError:  # pragma: no cover - exercised on Python 3.10
    from datetime import timezone

    UTC = timezone.utc

try:
    from enum import StrEnum as StrEnum
except ImportError:  # pragma: no cover - exercised on Python 3.10
    from enum import Enum

    class StrEnum(str, Enum):
        """Python 3.10-compatible subset of :class:`enum.StrEnum`."""

        def __str__(self) -> str:
            return str(self.value)


__all__ = ["StrEnum", "UTC"]
