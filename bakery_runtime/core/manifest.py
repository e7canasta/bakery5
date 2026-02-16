"""
Pipeline Manifest — Serializable orchestration topology.

Follows the Manifest/Descriptor pattern used by workflow engines:
- Airflow: DAG serialization → dag.serialize()
- Temporal: WorkflowDefinition → JSON-serializable workflow spec
- Kubernetes: Resource Spec → YAML/JSON manifest
- Prefect: Flow serialization → flow.serialize()
- n8n: Workflow Definition → exportable JSON

The orchestrator describes *what it is*. Rendering (Rich, logging, YAML export)
is the consumer's responsibility — not the pipeline's.

A PipelineManifest is:
- Immutable (frozen dataclass)
- Serializable (to_dict → JSON/YAML-ready)
- Introspectable (typed fields with meaningful structure)
- The foundation for future declarative pipeline definitions

Usage:
    manifest = runtime.manifest
    print(manifest.to_dict())        # JSON/YAML export
    console.print(manifest)          # Rich rendering (via __rich__)
    save_yaml(manifest.to_dict())    # Persist pipeline definition
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Dict, List, Optional, Sequence, TYPE_CHECKING

if TYPE_CHECKING:
    from bakery_runtime.core.scheduling import ConditionalSchedule, SchedulePolicy
    from bakery_runtime.filtering import FilterPolicy

MANIFEST_SCHEMA_VERSION = 3
SUPPORTED_MANIFEST_VERSIONS = (2, 3)


class ValidationMode(StrEnum):
    TOLERANT = "tolerant"
    STRICT = "strict"


def _resolve_validation_mode(mode: ValidationMode | str) -> ValidationMode:
    if isinstance(mode, ValidationMode):
        return mode
    if isinstance(mode, str):
        try:
            return ValidationMode(mode)
        except ValueError as exc:
            allowed = ", ".join(v.value for v in ValidationMode)
            raise ValueError(
                f"Invalid validation mode {mode!r}. Allowed values: {allowed}."
            ) from exc
    raise TypeError(
        "PipelineManifest.from_dict: mode must be ValidationMode or str, "
        f"got {type(mode).__name__}"
    )


def _validate_manifest_version(
    data: Dict[str, Any], validation_mode: ValidationMode
) -> None:
    manifest_version = data.get("manifest_version")
    if validation_mode == ValidationMode.STRICT:
        if manifest_version is None:
            raise ValueError(
                "PipelineManifest.from_dict(..., mode='strict') requires "
                "'manifest_version' in payload."
            )
        if not isinstance(manifest_version, int):
            raise TypeError(
                "PipelineManifest.from_dict: 'manifest_version' must be an int "
                "in strict mode."
            )
        if manifest_version not in SUPPORTED_MANIFEST_VERSIONS:
            supported = ", ".join(str(v) for v in SUPPORTED_MANIFEST_VERSIONS)
            raise ValueError(
                f"Unsupported manifest_version {manifest_version}. "
                f"Supported versions: {supported}."
            )
    elif manifest_version is not None and not isinstance(manifest_version, int):
        raise TypeError(
            "PipelineManifest.from_dict: 'manifest_version' must be an int "
            "when present."
        )


@dataclass(frozen=True)
class ScheduleDescriptor:
    """
    Describes a scheduling policy without binding to its implementation.

    This is the manifest representation of a SchedulePolicy.
    The live policy object stays in the orchestrator — the manifest carries
    only the declarative description.
    """

    policy_type: str          # e.g. "FixedInterval", "AlwaysRun"
    params: Dict[str, Any]    # e.g. {"interval": 5}

    @classmethod
    def from_policy(cls, policy: object) -> ScheduleDescriptor:
        """Extract descriptor from a live SchedulePolicy instance."""
        policy_type = type(policy).__name__

        # Preferred path: policy-owned serialization contract.
        params: Dict[str, Any] = {}
        manifest_params = getattr(policy, "manifest_params", None)
        if callable(manifest_params):
            params = manifest_params()

        return cls(policy_type=policy_type, params=params)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "policy_type": self.policy_type,
            "params": self.params,
        }

    def to_schedule_policy(self) -> "SchedulePolicy | ConditionalSchedule":
        """
        Rebuild a built-in schedule policy from this descriptor.

        Supported policy types:
        - FixedInterval
        - AlwaysRun
        - TimeBasedSchedule
        """
        from bakery_runtime.core.scheduling import (
            AlwaysRun,
            FixedInterval,
            TimeBasedSchedule,
        )

        if self.policy_type == "FixedInterval":
            interval_raw = self.params.get("interval", 5)
            try:
                interval = int(interval_raw)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid FixedInterval interval: {interval_raw!r}"
                ) from exc
            return FixedInterval(interval=interval)

        if self.policy_type == "AlwaysRun":
            return AlwaysRun()

        if self.policy_type == "TimeBasedSchedule":
            value_raw = self.params.get("min_interval_ms", 0.0)
            try:
                min_interval_ms = float(value_raw)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid TimeBasedSchedule min_interval_ms: {value_raw!r}"
                ) from exc
            return TimeBasedSchedule(min_interval_ms=min_interval_ms)

        raise ValueError(
            f"SchedulePolicy '{self.policy_type}' is not restorable. "
            "Only FixedInterval, AlwaysRun, and TimeBasedSchedule are supported."
        )

    @property
    def human_label(self) -> str:
        """Human-readable schedule description."""
        if self.policy_type == "FixedInterval":
            interval = self.params.get("interval", "?")
            if interval == 1:
                return "Cada frame"
            return f"Cada {interval} frames"
        if self.policy_type == "AlwaysRun":
            return "Cada frame"
        if self.policy_type == "TimeBasedSchedule":
            min_interval_ms = self.params.get("min_interval_ms", "?")
            return f"Cada {min_interval_ms} ms"
        return self.policy_type


@dataclass(frozen=True)
class StageDescriptor:
    """
    Describes one inference stage in the pipeline topology.

    This is the manifest representation of a ScheduledStage + its underlying model.
    Contains everything needed to understand, serialize, or recreate the stage.
    """

    name: str                    # Stage identifier (e.g. "seg", "pose")
    role: str                    # Semantic role (e.g. "segmentation", "pose")
    schedule: ScheduleDescriptor # How often this stage runs
    model: ModelManifest         # What model backs this stage
    dependencies: List[DependencyDescriptor] = field(default_factory=list)


@dataclass(frozen=True)
class DependencyDescriptor:
    """Serializable dependency entry for one stage."""

    upstream_stage: str
    policy: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "upstream_stage": self.upstream_stage,
            "policy": self.policy,
        }


@dataclass(frozen=True)
class ModelManifest:
    """
    Serializable descriptor of a model instance.

    Describes the model's static configuration and runtime state (device, precision).
    Can be rendered to console (Rich) or serialized to JSON/YAML.
    """

    model_name: str              # e.g. "yolo11n-seg"
    model_type: str              # e.g. "segmentation", "pose"
    resolution: int              # e.g. 320
    precision: str               # e.g. "fp16"
    device: str                  # e.g. "GPU", "CPU"
    confidence: float            # e.g. 0.25
    input_shape: tuple           # e.g. (320, 320)
    num_outputs: int             # e.g. 2
    postprocessor: str           # e.g. "SegmentationPostprocessor"
    model_path: str = ""         # Optional — full path to model artifact

    @classmethod
    def from_model_instance(cls, instance: object) -> ModelManifest:
        """
        Extract manifest from a live ModelInstance (or ProcessingBackend).

        Uses get_summary() if available (ModelInstance contract),
        falls back to individual attribute probing for custom backends.
        """
        if hasattr(instance, "get_summary"):
            s = instance.get_summary()
            return cls(
                model_name=s.get("model_name", "unknown"),
                model_type=s.get("model_type", "unknown"),
                resolution=s.get("resolution", 0),
                precision=s.get("precision", "unknown"),
                device=s.get("active_device", "unknown"),
                confidence=s.get("confidence", 0.0),
                input_shape=tuple(s.get("input_shape", ())),
                num_outputs=s.get("num_outputs", 0),
                postprocessor=s.get("postprocessor", "unknown"),
                model_path=s.get("model_path", ""),
            )

        # Fallback for custom ProcessingBackend implementations
        input_shape = ()
        if hasattr(instance, "get_input_shape"):
            input_shape = instance.get_input_shape()

        return cls(
            model_name=getattr(instance, "model_name", "unknown"),
            model_type=getattr(instance, "model_type", "unknown"),
            resolution=getattr(instance, "resolution", 0),
            precision=getattr(instance, "precision", "unknown"),
            device=getattr(instance, "active_device", "unknown"),
            confidence=getattr(instance, "confidence", 0.0),
            input_shape=tuple(input_shape),
            num_outputs=0,
            postprocessor=type(instance).__name__,
        )

    def to_dict(self) -> Dict[str, Any]:
        d = {
            "model_name": self.model_name,
            "model_type": self.model_type,
            "resolution": self.resolution,
            "precision": self.precision,
            "device": self.device,
            "confidence": self.confidence,
            "input_shape": list(self.input_shape),
            "num_outputs": self.num_outputs,
            "postprocessor": self.postprocessor,
        }
        if self.model_path:
            d["model_path"] = self.model_path
        return d

    def __rich__(self):
        from rich.panel import Panel
        from rich.table import Table
        from rich.text import Text
        from rich.console import Group

        # Detail table
        table = Table(box=None, padding=(0, 2), show_header=False)
        table.add_column("Key", style="cyan bold")
        table.add_column("Value", style="yellow")

        table.add_row("Type", self.model_type)
        table.add_row("Resolution", f"{self.resolution}px")
        table.add_row("Precision", self.precision)
        table.add_row("Device", self.device)
        table.add_row("Confidence", f"{self.confidence:.2f}")
        table.add_row("Input Shape", str(self.input_shape))
        
        if self.model_path:
            # Truncate path if too long
            path_str = self.model_path
            if len(path_str) > 60:
                path_str = "..." + path_str[-57:]
            table.add_row("Path", Text(path_str, style="dim"))

        return Panel(
            table,
            title=f"[bold green]{self.model_name}[/bold green]",
            subtitle=f"[dim]{self.postprocessor}[/dim]",
            border_style="green",
            expand=False,
        )


@dataclass(frozen=True)
class FilterPolicyDescriptor:
    """
    Describes a filter policy without binding to the live instance.
    """

    policy_type: str
    params: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_policy(cls, policy: object) -> Optional[FilterPolicyDescriptor]:
        """Extract descriptor from a live FilterPolicy, or None if no policy."""
        if policy is None:
            return None

        params: Dict[str, Any] = {}
        to_dict = getattr(policy, "to_dict", None)
        if callable(to_dict):
            params = to_dict()

        return cls(
            policy_type=type(policy).__name__,
            params=params,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "policy_type": self.policy_type,
            "params": self.params,
        }

    def to_filter_policy(self) -> "FilterPolicy":
        """
        Rebuild FilterPolicy from descriptor params.

        Raises:
            ValueError: If policy type is not FilterPolicy or params are invalid.
        """
        from bakery_runtime.filtering import FilterPolicy

        if self.policy_type != "FilterPolicy":
            raise ValueError(
                f"Cannot restore FilterPolicy from policy_type='{self.policy_type}'"
            )
        if not isinstance(self.params, dict):
            raise ValueError(
                f"FilterPolicy descriptor params must be a dict, got {type(self.params).__name__}"
            )

        try:
            return FilterPolicy.from_dict(self.params)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid FilterPolicy params: {exc}") from exc


def _parse_model_manifest(model_data: object, idx: int) -> ModelManifest:
    if not isinstance(model_data, dict):
        raise TypeError(
            f"PipelineManifest.from_dict: stage[{idx}].model must be a dict, "
            f"got {type(model_data).__name__}"
        )

    input_shape_raw = model_data.get("input_shape", ())
    if input_shape_raw is None:
        input_shape = ()
    else:
        input_shape = tuple(input_shape_raw)

    return ModelManifest(
        model_name=str(model_data.get("model_name", "")),
        model_type=str(model_data.get("model_type", "")),
        resolution=int(model_data.get("resolution", 0)),
        precision=str(model_data.get("precision", "")),
        device=str(model_data.get("device", "")),
        confidence=float(model_data.get("confidence", 0.0)),
        input_shape=input_shape,
        num_outputs=int(model_data.get("num_outputs", 0)),
        postprocessor=str(model_data.get("postprocessor", "")),
        model_path=str(model_data.get("model_path", "")),
    )


def _parse_schedule_descriptor(schedule_data: object, idx: int) -> ScheduleDescriptor:
    if not isinstance(schedule_data, dict):
        raise TypeError(
            f"PipelineManifest.from_dict: stage[{idx}].schedule must be a dict, "
            f"got {type(schedule_data).__name__}"
        )

    schedule_params_raw = schedule_data.get("params")
    if schedule_params_raw is None:
        schedule_params = {k: v for k, v in schedule_data.items() if k != "policy_type"}
    elif isinstance(schedule_params_raw, dict):
        schedule_params = dict(schedule_params_raw)
    else:
        raise TypeError(
            "PipelineManifest.from_dict: "
            f"stage[{idx}].schedule.params must be a dict, got {type(schedule_params_raw).__name__}"
        )

    return ScheduleDescriptor(
        policy_type=str(schedule_data.get("policy_type", "")),
        params=schedule_params,
    )


def _parse_stage_descriptor(stage_data: object, idx: int) -> StageDescriptor:
    if not isinstance(stage_data, dict):
        raise TypeError(
            f"PipelineManifest.from_dict: stage[{idx}] must be a dict, "
            f"got {type(stage_data).__name__}"
        )

    model = _parse_model_manifest(stage_data.get("model", {}) or {}, idx)
    schedule = _parse_schedule_descriptor(stage_data.get("schedule", {}) or {}, idx)
    dependencies = _parse_dependency_list(stage_data.get("dependencies", []), idx)
    return StageDescriptor(
        name=str(stage_data.get("name", "")),
        role=str(stage_data.get("role", "")),
        schedule=schedule,
        model=model,
        dependencies=dependencies,
    )


def _parse_stage_list(raw_stages: object) -> List[StageDescriptor]:
    if raw_stages is None:
        raw_stages = []
    if not isinstance(raw_stages, list):
        raise TypeError(
            "PipelineManifest.from_dict: 'stages' must be a list, "
            f"got {type(raw_stages).__name__}"
        )
    return [_parse_stage_descriptor(stage_data, idx) for idx, stage_data in enumerate(raw_stages)]


def _payload_has_dependencies(raw_stages: object) -> bool:
    if not isinstance(raw_stages, list):
        return False
    for stage in raw_stages:
        if not isinstance(stage, dict):
            continue
        dependencies = stage.get("dependencies")
        if isinstance(dependencies, list) and len(dependencies) > 0:
            return True
    return False


def _parse_dependency_list(raw_dependencies: object, idx: int) -> List[DependencyDescriptor]:
    if raw_dependencies is None:
        return []
    if not isinstance(raw_dependencies, list):
        raise TypeError(
            "PipelineManifest.from_dict: "
            f"stage[{idx}].dependencies must be a list, got {type(raw_dependencies).__name__}"
        )

    dependencies: List[DependencyDescriptor] = []
    for dep_idx, dependency_data in enumerate(raw_dependencies):
        if not isinstance(dependency_data, dict):
            raise TypeError(
                "PipelineManifest.from_dict: "
                f"stage[{idx}].dependencies[{dep_idx}] must be a dict, got {type(dependency_data).__name__}"
            )
        dependencies.append(
            DependencyDescriptor(
                upstream_stage=str(dependency_data.get("upstream_stage", "")),
                policy=str(dependency_data.get("policy", "")),
            )
        )
    return dependencies


def _parse_filter_policy_descriptor(
    filter_policy_data: object,
) -> Optional[FilterPolicyDescriptor]:
    if filter_policy_data is None:
        return None
    if not isinstance(filter_policy_data, dict):
        raise TypeError(
            "PipelineManifest.from_dict: 'filter_policy' must be a dict or None"
        )

    # Current format: {"policy_type": "...", "params": {...}}
    # Legacy format: flat FilterPolicy payload without envelope.
    if "policy_type" in filter_policy_data:
        policy_type = str(filter_policy_data.get("policy_type", ""))
        params_raw = filter_policy_data.get("params", {})
    else:
        policy_type = "FilterPolicy"
        params_raw = filter_policy_data

    if params_raw is None:
        params = {}
    elif isinstance(params_raw, dict):
        params = dict(params_raw)
    else:
        raise TypeError("PipelineManifest.from_dict: filter_policy.params must be a dict")

    return FilterPolicyDescriptor(policy_type=policy_type, params=params)


@dataclass(frozen=True)
class PipelineManifest:
    """
    Complete serializable description of an inference pipeline topology.

    This is the "shadow DOM" of the orchestrator — a data-only mirror
    of the live pipeline structure. It captures:

    - What stages exist, in what order
    - What model backs each stage
    - How each stage is scheduled
    - What filtering policy is active

    The manifest is the single source of truth for pipeline introspection.
    It is the starting point for:
    - Rich console rendering
    - JSON/YAML pipeline definition export
    - Pipeline comparison and diffing
    - Declarative pipeline reconstruction (future)

    Analogies:
    - Kubernetes: `kubectl get pod -o yaml`
    - Airflow: `dag.serialize()`
    - Temporal: `WorkflowExecutionInfo`
    - React: Virtual DOM / component tree
    """

    pipeline_type: str                              # e.g. "DualModelInference"
    stages: List[StageDescriptor]                   # Ordered stage topology
    filter_policy: Optional[FilterPolicyDescriptor] # Post-NMS filter config

    @property
    def stage_names(self) -> List[str]:
        """Ordered list of stage identifiers."""
        return [s.name for s in self.stages]

    @property
    def num_stages(self) -> int:
        return len(self.stages)

    def stage(self, name: str) -> Optional[StageDescriptor]:
        """Look up a stage by name. Returns None if not found."""
        for s in self.stages:
            if s.name == name:
                return s
        return None

    def to_dict(self) -> Dict[str, Any]:
        """
        Serialize the full manifest to a JSON/YAML-ready dictionary.

        This is the format you'd write to a pipeline definition file.
        """
        manifest_version = (
            3
            if any(len(stage.dependencies) > 0 for stage in self.stages)
            else 2
        )
        return {
            "manifest_version": manifest_version,
            "pipeline_type": self.pipeline_type,
            "stages": [
                {
                    "name": s.name,
                    "role": s.role,
                    "schedule": s.schedule.to_dict(),
                    "model": s.model.to_dict(),
                    "dependencies": [d.to_dict() for d in s.dependencies],
                }
                for s in self.stages
            ],
            "filter_policy": (
                self.filter_policy.to_dict() if self.filter_policy else None
            ),
        }

    @classmethod
    def from_dict(
        cls,
        data: Dict[str, Any],
        mode: ValidationMode | str = ValidationMode.TOLERANT,
    ) -> PipelineManifest:
        """
        Deserialize PipelineManifest from a dict payload.

        Supports current descriptor envelopes (`policy_type + params`) and
        legacy flat descriptor payloads where params were top-level fields.
        """
        if not isinstance(data, dict):
            raise TypeError(
                f"PipelineManifest.from_dict expects a dict, got {type(data).__name__}"
            )
        validation_mode = _resolve_validation_mode(mode)
        if (
            validation_mode == ValidationMode.TOLERANT
            and data.get("manifest_version") is None
            and _payload_has_dependencies(data.get("stages", []))
        ):
            raise ValueError(
                "PipelineManifest.from_dict: payloads with stage dependencies must "
                "include manifest_version."
            )
        _validate_manifest_version(data, validation_mode)
        stages = _parse_stage_list(data.get("stages", []))
        filter_policy = _parse_filter_policy_descriptor(data.get("filter_policy"))

        return cls(
            pipeline_type=str(data.get("pipeline_type", "")),
            stages=stages,
            filter_policy=filter_policy,
        )

    def to_config_params(self) -> Dict[str, Any]:
        """
        Extract reconstruction-friendly configuration parameters.

        Returns a best-effort config map that can be used to recreate a
        similar pipeline (assuming model instances are available).
        """
        config: Dict[str, Any] = {
            "pipeline_type": self.pipeline_type,
            "stages": [],
        }

        for stage in self.stages:
            interval: Optional[int] = None
            try:
                policy = stage.schedule.to_schedule_policy()
                interval = int(getattr(policy, "interval", 1))
            except ValueError:
                interval = None

            stage_config: Dict[str, Any] = {
                "name": stage.name,
                "role": stage.role,
                "model_name": stage.model.model_name,
                "model_type": stage.model.model_type,
                "resolution": stage.model.resolution,
                "precision": stage.model.precision,
                "device": stage.model.device,
                "confidence": stage.model.confidence,
                "input_shape": stage.model.input_shape,
                "num_outputs": stage.model.num_outputs,
                "postprocessor": stage.model.postprocessor,
                "model_path": stage.model.model_path,
                "schedule_policy_type": stage.schedule.policy_type,
                "schedule_params": dict(stage.schedule.params),
                "interval": interval,
                "dependencies": [dep.to_dict() for dep in stage.dependencies],
            }
            config["stages"].append(stage_config)

        seg_stage = next(
            (s for s in config["stages"] if s["role"] == "segmentation"),
            None,
        )
        pose_stage = next((s for s in config["stages"] if s["role"] == "pose"), None)

        if seg_stage is not None:
            config["seg_model_name"] = seg_stage["model_name"]
            config["seg_interval"] = seg_stage["interval"]
        if pose_stage is not None:
            config["pose_model_name"] = pose_stage["model_name"]
            config["pose_interval"] = pose_stage["interval"]

        if self.filter_policy is None:
            config["filter_policy"] = None
        else:
            try:
                config["filter_policy"] = self.filter_policy.to_filter_policy()
            except ValueError:
                config["filter_policy"] = None
                config["filter_policy_raw"] = self.filter_policy.to_dict()

        return config

    def __rich__(self):
        """
        Rich console rendering — the manifest renders itself because
        it IS the data. This is presentation of a value object,
        not business logic leaking into rendering.
        """
        from rich.panel import Panel
        from rich.table import Table
        from rich.text import Text
        from rich.console import Group

        # Stage topology table
        table = Table(
            box=None,
            padding=(0, 2),
            show_header=True,
            header_style="bold underline",
        )
        table.add_column("Stage", style="cyan bold")
        table.add_column("Role", style="magenta")
        table.add_column("Model", style="green")
        table.add_column("Schedule", style="blue")
        table.add_column("Device", style="yellow")

        for stage in self.stages:
            m = stage.model
            model_label = f"{m.model_name} @ {m.resolution}px ({m.precision})"
            table.add_row(
                stage.name,
                stage.role,
                model_label,
                stage.schedule.human_label,
                m.device,
            )

        # Filter policy line
        if self.filter_policy:
            fp = self.filter_policy
            params_str = ", ".join(f"{k}={v}" for k, v in fp.params.items())
            policy_line = Text.from_markup(
                f"Filter: [bold]{fp.policy_type}[/bold]({params_str})"
            )
        else:
            policy_line = Text.from_markup("Filter: [dim]None[/dim]")

        return Panel(
            Group(table, Text(""), policy_line),
            title=f"[bold magenta]{self.pipeline_type}[/bold magenta]",
            subtitle="[dim]Pipeline Manifest · Bakery Runtime[/dim]",
            border_style="magenta",
            expand=False,
        )
