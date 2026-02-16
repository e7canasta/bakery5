"""
Runtime health contracts.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Dict, List


class HealthStatus(StrEnum):
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNHEALTHY = "unhealthy"


@dataclass(frozen=True)
class StageHealth:
    """Immutable health snapshot for one stage."""

    name: str
    is_ready: bool
    last_error: str | None = None
    consecutive_errors: int = 0


@dataclass(frozen=True)
class RuntimeHealth:
    """Immutable health snapshot for runtime state."""

    status: HealthStatus
    stages: Dict[str, StageHealth]
    validation_errors: List[str]

    @property
    def is_ready(self) -> bool:
        return self.status != HealthStatus.UNHEALTHY

    @property
    def all_stages_healthy(self) -> bool:
        return all(stage.is_ready for stage in self.stages.values())

    @property
    def unhealthy_stages(self) -> List[str]:
        return [
            name for name, stage in self.stages.items() if not stage.is_ready
        ]
