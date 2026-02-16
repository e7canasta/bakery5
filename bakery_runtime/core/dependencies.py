"""
Dependency contracts and DAG utilities for stage orchestration.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
import heapq
from typing import Dict, List, Protocol, Sequence, Tuple


class DependencyPolicy(StrEnum):
    REQUIRE_FRESH = "require_fresh"
    ACCEPT_CACHED = "accept_cached"
    OPTIONAL = "optional"


@dataclass(frozen=True)
class StageDependency:
    """Declares a dependency on another stage name."""

    upstream_stage: str
    policy: DependencyPolicy = DependencyPolicy.ACCEPT_CACHED


class StageWithDependencies(Protocol):
    """Minimal contract needed by dependency graph builders."""

    name: str
    dependencies: Tuple[StageDependency, ...]


class ExecutionOrderStrategy(Protocol):
    """Strategy for computing stage execution order from a dependency graph."""

    def compute_order(
        self,
        stages: Sequence[StageWithDependencies],
        graph: "DependencyGraph",
    ) -> List[str]:
        ...


@dataclass(frozen=True)
class StableTopologicalSort:
    """
    Kahn's topological sort with insertion-order tie-breaking.

    Guarantees stable order for independent stages.
    """

    def compute_order(
        self,
        stages: Sequence[StageWithDependencies],
        graph: "DependencyGraph",
    ) -> List[str]:
        insertion_index = {stage.name: idx for idx, stage in enumerate(stages)}
        indegree = graph.indegree_map()

        queue: list[tuple[int, str]] = [
            (insertion_index[name], name)
            for name in graph.stage_names
            if indegree[name] == 0
        ]
        heapq.heapify(queue)

        order: list[str] = []
        while queue:
            _, name = heapq.heappop(queue)
            order.append(name)

            dependents = sorted(
                graph.dependents_for(name),
                key=lambda stage_name: insertion_index[stage_name],
            )
            for dependent in dependents:
                indegree[dependent] -= 1
                if indegree[dependent] == 0:
                    heapq.heappush(queue, (insertion_index[dependent], dependent))

        if len(order) != len(graph.stage_names):
            remaining = [name for name, degree in indegree.items() if degree > 0]
            raise ValueError(
                "Cycle detected in stage dependencies involving: "
                + ", ".join(sorted(remaining))
            )

        return order


class DependencyGraph:
    """Validated dependency graph for a configured stage set."""

    __slots__ = (
        "_dependencies_by_stage",
        "_dependents_by_stage",
        "_indegree_by_stage",
        "_stage_names",
        "_default_execution_order",
    )

    def __init__(self, stages: Sequence[StageWithDependencies]) -> None:
        stage_names = [stage.name for stage in stages]
        if len(stage_names) != len(set(stage_names)):
            raise ValueError("Stage names must be unique")

        available = set(stage_names)
        dependencies_by_stage: dict[str, tuple[StageDependency, ...]] = {}
        dependents_by_stage: dict[str, set[str]] = {name: set() for name in stage_names}
        indegree_by_stage: dict[str, int] = {name: 0 for name in stage_names}

        for stage in stages:
            seen_upstreams: set[str] = set()
            stage_dependencies: list[StageDependency] = []
            for dependency in stage.dependencies:
                upstream = dependency.upstream_stage
                if upstream not in available:
                    raise ValueError(
                        f"Stage '{stage.name}' depends on unknown stage '{upstream}'"
                    )
                if upstream == stage.name:
                    raise ValueError(
                        f"Stage '{stage.name}' cannot depend on itself"
                    )
                if upstream in seen_upstreams:
                    raise ValueError(
                        f"Stage '{stage.name}' has duplicated dependency '{upstream}'"
                    )
                seen_upstreams.add(upstream)
                stage_dependencies.append(dependency)
                dependents_by_stage[upstream].add(stage.name)
                indegree_by_stage[stage.name] += 1

            dependencies_by_stage[stage.name] = tuple(stage_dependencies)

        self._stage_names = tuple(stage_names)
        self._dependencies_by_stage = dependencies_by_stage
        self._dependents_by_stage = {
            name: tuple(sorted(children, key=stage_names.index))
            for name, children in dependents_by_stage.items()
        }
        self._indegree_by_stage = indegree_by_stage
        self._default_execution_order = tuple(
            StableTopologicalSort().compute_order(stages, self)
        )

    @property
    def stage_names(self) -> Tuple[str, ...]:
        return self._stage_names

    def dependencies_for(self, stage_name: str) -> Tuple[StageDependency, ...]:
        return self._dependencies_by_stage[stage_name]

    def dependents_for(self, stage_name: str) -> Tuple[str, ...]:
        return self._dependents_by_stage[stage_name]

    def indegree_map(self) -> Dict[str, int]:
        return dict(self._indegree_by_stage)

    @property
    def execution_order(self) -> Tuple[str, ...]:
        return self._default_execution_order
