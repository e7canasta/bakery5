"""
NModelInference - internal stage-oriented orchestrator.

Experimental internal building block for orchestrating N scheduled stages while
preserving the stable DualModelInference public API.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Dict, Sequence, TYPE_CHECKING

import numpy as np

from bakery_runtime.core.dependencies import (
    DependencyGraph,
    DependencyPolicy,
    ExecutionOrderStrategy,
    StableTopologicalSort,
)
from bakery_runtime.core.health import HealthStatus, RuntimeHealth, StageHealth
from bakery_runtime.core.metrics import MetricsCollector, RuntimeMetrics
from bakery_runtime.core.stage_filtering import (
    DecodedOutput,
    StageFilterRegistry,
    default_stage_filter_registry,
)
from bakery_runtime.core.stages import ScheduledStage
from bakery_runtime.core.scheduling import InferenceContext
from bakery_runtime.core.types import (
    Freshness,
    InferenceEnvelope,
    InferenceMetadata,
    StageEnvelope,
    StageOutput,
)
from bakery_runtime.processing.image import PreprocessCache, PreprocessResult

if TYPE_CHECKING:
    from bakery_runtime.filtering.policy import FilterPolicy


_CONSECUTIVE_ERROR_THRESHOLD = 3


@dataclass(frozen=True)
class StageExecutionResult:
    """Execution envelope for a single stage in one processed frame."""

    stage_name: str
    output: StageOutput[DecodedOutput]
    source_frame_id: int
    did_run: bool
    metadata: InferenceMetadata


@dataclass(frozen=True)
class NInferenceOutput:
    """Aggregated output for one frame across all configured stages."""

    frame_id: int
    by_stage: Dict[str, StageExecutionResult]


@dataclass
class _MutableStageHealth:
    """Internal mutable stage health counters."""

    consecutive_errors: int = 0
    last_error: str | None = None

    def record_success(self) -> None:
        self.consecutive_errors = 0
        self.last_error = None

    def record_error(self, exc: Exception) -> None:
        self.consecutive_errors += 1
        self.last_error = f"{type(exc).__name__}: {exc}"

    @property
    def is_ready(self) -> bool:
        return self.consecutive_errors < _CONSECUTIVE_ERROR_THRESHOLD


class NModelInference:
    """
    Internal N-stage inference orchestrator.

    Responsibilities:
    - Shared preprocessing reuse by input-shape groups
    - Stage scheduling/caching via ScheduledModel proxy
    - Optional post-NMS filtering for known stage roles
    - Per-stage run metrics based on ScheduledInferResult.did_run
    """

    __slots__ = (
        "_stages",
        "_stages_by_name",
        "_dependency_graph",
        "_order_strategy",
        "_execution_order",
        "_filter_policy",
        "_stage_filter_registry",
        "_preprocess_cache",
        "_stage_outputs",
        "_last_run_times",
        "_metrics_collector",
        "_stage_health",
    )

    def __init__(
        self,
        stages: Sequence[ScheduledStage],
        filter_policy: FilterPolicy | None = None,
        stage_filter_registry: StageFilterRegistry | None = None,
        order_strategy: ExecutionOrderStrategy | None = None,
    ) -> None:
        if len(stages) == 0:
            raise ValueError("NModelInference requires at least one stage")

        names = [stage.name for stage in stages]
        if len(set(names)) != len(names):
            raise ValueError("Stage names must be unique")

        self._stages = tuple(stages)
        self._stages_by_name = {stage.name: stage for stage in self._stages}
        self._dependency_graph = DependencyGraph(self._stages)
        self._order_strategy = order_strategy or StableTopologicalSort()
        self._execution_order = tuple(
            self._order_strategy.compute_order(self._stages, self._dependency_graph)
        )
        self._filter_policy = filter_policy
        self._stage_filter_registry = (
            stage_filter_registry or default_stage_filter_registry()
        )
        self._preprocess_cache = PreprocessCache()
        self._stage_outputs: Dict[str, StageOutput[DecodedOutput]] = {}
        self._last_run_times: Dict[str, float] = {}
        self._metrics_collector = MetricsCollector(stage_names=self._execution_order)
        self._stage_health = {
            stage_name: _MutableStageHealth() for stage_name in self._execution_order
        }

    def process(self, image: np.ndarray, frame_id: int) -> NInferenceOutput:
        """
        Process one frame through all stages.

        Returns stage outputs in model-input space. Coordinate unscale remains
        the caller's responsibility via InferenceMetadata.
        """
        output, _ = self._process_frame(image, frame_id, include_envelope=False)
        return output

    def process_envelope(self, image: np.ndarray, frame_id: int) -> InferenceEnvelope:
        """Process one frame and return the enriched envelope output."""
        _, envelope = self._process_frame(image, frame_id, include_envelope=True)
        assert envelope is not None
        return envelope

    def _process_frame(
        self,
        image: np.ndarray,
        frame_id: int,
        include_envelope: bool,
    ) -> tuple[NInferenceOutput, InferenceEnvelope | None]:
        frame_start = time.perf_counter()
        frame_latency_ms = 0.0
        by_shape = self._compute_preprocess_by_shape(image, frame_id)
        by_stage: Dict[str, StageExecutionResult] = {}
        stage_envelopes: Dict[str, StageEnvelope[DecodedOutput]] | None = (
            {} if include_envelope else None
        )

        try:
            for stage_name in self._execution_order:
                stage = self._stages_by_name[stage_name]
                shape = stage.inference_instance.get_input_shape()
                prep = by_shape[shape]
                stage_latency_ms = 0.0

                try:
                    upstream_outputs, dependencies_satisfied = self._resolve_upstream_outputs(
                        stage
                    )
                    dependencies_freshness = {
                        name: output.freshness for name, output in upstream_outputs.items()
                    }
                    previous_output = self._stage_outputs.get(stage.name)

                    # Dependency policy may force a cache-only step even if the proxy schedule says run.
                    if not dependencies_satisfied and previous_output is not None:
                        infer_did_run = False
                        output = StageOutput.cached(previous_output)
                    else:
                        context = InferenceContext(
                            frame_id=frame_id,
                            tensor=prep.tensor,
                            metadata=prep.metadata,
                            upstream_outputs=upstream_outputs,
                            elapsed_since_last_run_ms=self._elapsed_since_last_run_ms(
                                stage.name
                            ),
                            last_output=previous_output,
                        )
                        infer_start = time.perf_counter()
                        infer = stage.infer(context)
                        infer_elapsed_ms = (time.perf_counter() - infer_start) * 1000.0
                        infer_did_run = infer.did_run
                        if infer.did_run:
                            self._last_run_times[stage.name] = time.monotonic()
                            stage_latency_ms = infer_elapsed_ms
                            output = StageOutput.from_infer_result(infer)
                        elif previous_output is not None:
                            output = StageOutput.cached(previous_output)
                        else:
                            output = StageOutput.from_infer_result(infer)

                    output = self._apply_stage_filter(str(stage.role), output)
                    self._stage_outputs[stage.name] = output
                    by_stage[stage.name] = StageExecutionResult(
                        stage_name=stage.name,
                        output=output,
                        source_frame_id=output.source_frame_id,
                        did_run=infer_did_run,
                        metadata=InferenceMetadata.from_preprocess(prep.metadata),
                    )
                    self._metrics_collector.record_stage(
                        name=stage.name,
                        latency_ms=stage_latency_ms,
                        did_run=infer_did_run,
                    )
                    self._stage_health[stage.name].record_success()

                    if stage_envelopes is not None:
                        stage_envelopes[stage.name] = StageEnvelope(
                            name=stage.name,
                            role=str(stage.role),
                            output=output,
                            latency_ms=stage_latency_ms,
                            dependencies_freshness=dependencies_freshness,
                        )
                except Exception as exc:
                    self._stage_health[stage.name].record_error(exc)
                    raise

            frame_latency_ms = (time.perf_counter() - frame_start) * 1000.0
            n_output = NInferenceOutput(frame_id=frame_id, by_stage=by_stage)

            if stage_envelopes is None:
                return n_output, None

            stages_executed = sum(1 for stage in stage_envelopes.values() if stage.did_run)
            stages_cached = len(stage_envelopes) - stages_executed
            return n_output, InferenceEnvelope(
                frame_id=frame_id,
                timestamp=time.monotonic(),
                stages=stage_envelopes,
                total_latency_ms=frame_latency_ms,
                stages_executed=stages_executed,
                stages_cached=stages_cached,
            )
        finally:
            if frame_latency_ms <= 0.0:
                frame_latency_ms = (time.perf_counter() - frame_start) * 1000.0
            self._metrics_collector.record_frame(frame_latency_ms)

    def _compute_preprocess_by_shape(
        self,
        image: np.ndarray,
        frame_id: int,
    ) -> Dict[tuple[int, int], PreprocessResult]:
        """
        Compute/reuse one PreprocessResult per unique input shape across all stages.

        Stages sharing the same input shape receive the same PreprocessResult object
        (zero extra allocation, same tensor reference).
        """
        by_shape: Dict[tuple[int, int], PreprocessResult] = {}
        for stage in self._stages:
            shape = stage.inference_instance.get_input_shape()
            if shape in by_shape:
                continue
            by_shape[shape] = self._preprocess_cache.get_or_compute_single(
                image, frame_id, shape, stream_id=("nmodel", shape)
            )
        return by_shape

    def _resolve_upstream_outputs(
        self,
        stage: ScheduledStage,
    ) -> tuple[Dict[str, StageOutput[DecodedOutput]], bool]:
        upstream: Dict[str, StageOutput[DecodedOutput]] = {}
        dependencies_satisfied = True

        for dependency in self._dependency_graph.dependencies_for(stage.name):
            candidate = self._stage_outputs.get(dependency.upstream_stage)
            if candidate is None:
                if dependency.policy == DependencyPolicy.OPTIONAL:
                    continue
                dependencies_satisfied = False
                continue

            upstream[dependency.upstream_stage] = candidate
            if (
                dependency.policy == DependencyPolicy.REQUIRE_FRESH
                and candidate.freshness != Freshness.FRESH
            ):
                dependencies_satisfied = False

        return upstream, dependencies_satisfied

    def _elapsed_since_last_run_ms(self, stage_name: str) -> float:
        last = self._last_run_times.get(stage_name)
        if last is None:
            return float("inf")
        return (time.monotonic() - last) * 1000.0

    def _apply_stage_filter(
        self,
        role: str,
        output: StageOutput[DecodedOutput],
    ) -> StageOutput[DecodedOutput]:
        if self._filter_policy is None:
            return output

        strategy = self._stage_filter_registry.resolve(role)
        if strategy is None:
            return output
        filtered = strategy.apply(output.value, self._filter_policy)
        return StageOutput(
            value=filtered,
            source_frame_id=output.source_frame_id,
            freshness=output.freshness,
            produced_at=output.produced_at,
        )

    def reset(self) -> None:
        for stage in self._stages:
            reset = getattr(stage.inference_instance, "reset", None)
            if callable(reset):
                reset()
        self._preprocess_cache.invalidate()
        self._stage_outputs = {}
        self._last_run_times = {}

    @property
    def stage_runs(self) -> Dict[str, int]:
        return {
            name: self._metrics_collector.stage_runs(name)
            for name in self._stages_by_name
        }

    @property
    def total_frames(self) -> int:
        return self._metrics_collector.total_frames

    def get_metrics(self) -> RuntimeMetrics:
        return self._metrics_collector.snapshot()

    def reset_metrics(self) -> None:
        self._metrics_collector.reset()

    def validate(self) -> list[str]:
        """
        Validate runtime state after successful construction.

        Construction-time validation already handles graph correctness and
        schedule parameter validity (fail-fast).
        """
        errors: list[str] = []
        for stage in self._stages:
            try:
                input_shape = stage.inference_instance.get_input_shape()
            except Exception as exc:
                errors.append(
                    f"Stage '{stage.name}' model not responding: {type(exc).__name__}: {exc}"
                )
                continue

            if not isinstance(input_shape, tuple) or len(input_shape) != 2:
                errors.append(
                    f"Stage '{stage.name}' has invalid input shape: {input_shape!r}"
                )
                continue

            height, width = input_shape
            if (
                not isinstance(height, int)
                or not isinstance(width, int)
                or height <= 0
                or width <= 0
            ):
                errors.append(
                    f"Stage '{stage.name}' has non-positive input shape: {input_shape!r}"
                )

        return errors

    def get_health(self) -> RuntimeHealth:
        validation_errors = self.validate()
        stages = {
            name: StageHealth(
                name=name,
                is_ready=state.is_ready,
                last_error=state.last_error,
                consecutive_errors=state.consecutive_errors,
            )
            for name, state in self._stage_health.items()
        }

        if validation_errors:
            status = HealthStatus.UNHEALTHY
        else:
            unhealthy_count = sum(1 for stage in stages.values() if not stage.is_ready)
            if unhealthy_count == 0:
                status = HealthStatus.HEALTHY
            elif unhealthy_count == len(stages):
                status = HealthStatus.UNHEALTHY
            else:
                status = HealthStatus.DEGRADED

        return RuntimeHealth(
            status=status,
            stages=stages,
            validation_errors=validation_errors,
        )

    def is_ready(self) -> bool:
        return self.get_health().is_ready

    @property
    def stages(self) -> Sequence[ScheduledStage]:
        """Return the sequence of configured stages."""
        return self._stages

    @property
    def filter_policy(self) -> "FilterPolicy | None":
        """Return the active FilterPolicy, or None if filtering is disabled."""
        return self._filter_policy
