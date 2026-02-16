"""Protocol surfaces used by bakery_runtime core orchestration."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, Tuple, runtime_checkable

from bakery_runtime_contracts.protocols import InferenceBackend, ProcessingBackend

if TYPE_CHECKING:
    from bakery_runtime.core.scheduled_model import ScheduledInferResult
    from bakery_runtime.core.scheduling import InferenceContext


@runtime_checkable
class InferenceInstance(Protocol):
    """Tier 3 orchestration contract consumed by stage orchestrators."""

    def infer(self, context: "InferenceContext") -> "ScheduledInferResult":
        ...

    def get_input_shape(self) -> Tuple[int, int]:
        ...


__all__ = ["InferenceBackend", "ProcessingBackend", "InferenceInstance"]
