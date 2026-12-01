"""Verify official benchmark rubric bindings and support archived projections."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
from pathlib import Path
from functools import lru_cache
from typing import Any


@dataclass(frozen=True)
class ScoringProjection:
    path: str
    sha256: str
    scheme: str
    weights: dict[str, dict[str, Fraction]]
    task_count: int
    effective_atomic_count: int

    @classmethod
    def load(cls, path: str | Path) -> "ScoringProjection":
        resolved = Path(path).expanduser().resolve()
        payload = json.loads(resolved.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("scoring projection must be an object")
        raw_weights = payload.get("weights")
        if not isinstance(raw_weights, dict) or not raw_weights:
            raise ValueError("scoring projection weights are missing")
        weights: dict[str, dict[str, Fraction]] = {}
        effective = 0
        for task_id, raw in raw_weights.items():
            if not isinstance(raw, dict) or not raw:
                raise ValueError(f"scoring projection has no weights for {task_id}")
            task_weights: dict[str, Fraction] = {}
            for atomic_id, value in raw.items():
                try:
                    fraction = Fraction(str(value))
                except (ValueError, ZeroDivisionError) as exc:
                    raise ValueError(f"invalid scoring projection weight: {task_id}/{atomic_id}") from exc
                if fraction <= 0:
                    raise ValueError(f"scoring projection weights must be positive: {task_id}/{atomic_id}")
                task_weights[str(atomic_id)] = fraction
            if sum(task_weights.values(), Fraction()) != 1:
                raise ValueError(f"scoring projection weights do not sum to one: {task_id}")
            weights[str(task_id)] = task_weights
            effective += len(task_weights)
        declared = payload.get("effective_atomic_count")
        if declared is not None and int(declared) != effective:
            raise ValueError("scoring projection effective_atomic_count disagrees with weights")
        return cls(
            path=str(resolved),
            sha256=hashlib.sha256(resolved.read_bytes()).hexdigest(),
            scheme=str(payload.get("scheme", "")),
            weights=weights,
            task_count=int(payload.get("task_count", len(weights))),
            effective_atomic_count=effective,
        )

    def project(self, task_id: str, criteria: list[dict[str, Any]]) -> dict[str, Any]:
        if task_id not in self.weights:
            raise ValueError(f"task is absent from scoring projection: {task_id}")
        declared = self.weights[task_id]
        available = {str(item.get("id")): item for item in criteria}
        missing = sorted(set(declared) - set(available))
        if missing:
            raise ValueError(f"scoring projection references unknown atomics for {task_id}: {missing[:3]}")
        projected = [available[atomic_id] for atomic_id in declared]
        dimension_weight_sums: dict[str, float] = {}
        dimension_scores: dict[str, float] = {}
        for item in projected:
            dimension = str(item["dimension"])
            weight = float(declared[item["id"]])
            dimension_weight_sums[dimension] = dimension_weight_sums.get(dimension, 0.0) + weight
        for dimension, total in dimension_weight_sums.items():
            if total <= 0:
                raise ValueError(f"scoring projection has empty dimension mass: {task_id}/{dimension}")
            dimension_scores[dimension] = sum(
                float(declared[item["id"]]) * float(item["score"])
                for item in projected if item["dimension"] == dimension
            ) / total
        capability = sum(
            float(declared[item["id"]]) * float(item["score"])
            for item in projected
        )
        return {
            "scheme": self.scheme,
            "path": self.path,
            "sha256": self.sha256,
            "task_id": task_id,
            "included_atomic_count": len(projected),
            "source_atomic_count": len(criteria),
            "excluded_atomic_count": len(criteria) - len(projected),
            "weights": {item["id"]: str(declared[item["id"]]) for item in projected},
            "dimension_weights": dimension_weight_sums,
            "dimension_scores": dimension_scores,
            "capability_score": capability,
            "excluded_atomic_ids": sorted(set(available) - set(declared)),
        }


@lru_cache(maxsize=8)
def load_projection(path: str) -> ScoringProjection:
    return ScoringProjection.load(path)


def verify_rubric_projection(path, task_dir, task_id, declaration):
    """Verify the release index against the task-local official declaration."""
    if __package__ == "evaluator":
        from scoring.adapter import CONTRACT, rubric_sha256
    else:
        from ..scoring.adapter import CONTRACT, rubric_sha256

    configuration = _rubric_index(str(Path(path).expanduser().resolve()))
    row = configuration.get("tasks", {}).get(task_id)
    relative = Path("tasks", task_dir.parent.name, task_dir.name, "task.yaml")
    if (configuration.get("contract") != CONTRACT or not row
            or Path(row["task_path"]) != relative
            or row["rubric_check_count"] != len(declaration["checks"])
            or row["rubric_sha256"] != rubric_sha256(declaration)):
        raise ValueError(f"scoring projection does not match the official benchmark rubric: {task_id}")


@lru_cache(maxsize=8)
def _rubric_index(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
