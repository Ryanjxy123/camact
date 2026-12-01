"""CamAct benchmark metrics for grader-produced evidence scores."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
from math import nextafter
from pathlib import Path
from statistics import fmean


# Published rubric identifier used by datasets and saved evaluation records.
CONTRACT = "camact.hard400.rubric"
DIMENSIONS = {"outcome_correctness", "execution_state", "context_grounding",
              "interaction_adaptation"}


@dataclass(frozen=True)
class RubricCheck:
    id: str
    dimension: str
    weight: Fraction
    evidence: tuple[tuple[str, str], ...]


def read_rubric(task_dir):
    """Read the task-local metric declaration without changing the grader YAML."""
    path = Path(task_dir) / "evaluator_config.json"
    return json.loads(path.read_text(encoding="utf-8"))["rubric_scoring"]


def rubric_sha256(declaration):
    serialized = json.dumps(declaration, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def load_rubric(task, declaration):
    """Validate the ordered official rubric, including all source bindings."""
    if not isinstance(declaration, dict) or declaration.get("contract") != CONTRACT:
        raise ValueError("task must declare the CamAct scoring contract")
    components = {item["id"]: item for item in task["scoring_components"]}
    gates = {item["id"]: item for item in task["safety_checks"] if item.get("mandatory")}
    sources = {
        "atomic": set(components),
        "safety": set(gates),
        "episode": {"finished"},
        "history": set(declaration.get("history", {})),
        "clarification": set(declaration.get("clarification", {})),
    }
    checks = declaration.get("checks")
    if not isinstance(checks, list) or not checks:
        raise ValueError("task must declare at least one Rubric Check")
    seen_ids, seen_evidence = set(), set()
    rubric = []
    for check in checks:
        identity = check["id"]
        if not isinstance(identity, str) or not identity or identity in seen_ids:
            raise ValueError(f"invalid or duplicate Rubric ID: {identity}")
        seen_ids.add(identity)
        if check["dimension"] not in DIMENSIONS or not check.get("description", "").strip():
            raise ValueError(f"Rubric dimension or description is missing: {identity}")
        weight = Fraction(str(check["weight"]))
        if weight <= 0:
            raise ValueError(f"Rubric weight must be positive: {identity}")
        evidence = []
        for item in check["evidence"]:
            kind, source = item["kind"], item["id"]
            key = (kind, source)
            if source not in sources.get(kind, ()) or key in seen_evidence:
                raise ValueError(f"invalid or repeated Rubric evidence: {kind}/{source}")
            seen_evidence.add(key)
            evidence.append(key)
        if not evidence:
            raise ValueError(f"Rubric has no evidence: {identity}")
        rubric.append(RubricCheck(identity, check["dimension"], weight, tuple(evidence)))
    if sum((check.weight for check in rubric), Fraction()) != 1:
        raise ValueError("Rubric weights must sum to exactly one")
    required = {(kind, key) for kind in ("safety", "episode", "history", "clarification")
                for key in sources[kind]}
    required.update(("atomic", key) for key, value in components.items() if value["mandatory"])
    if required - seen_evidence:
        raise ValueError(f"required Rubric evidence is missing: {sorted(required - seen_evidence)}")
    return tuple(rubric)


def _score(value):
    if type(value) not in (int, float):
        raise ValueError("Rubric evidence scores must be numbers")
    try:
        score = Fraction(str(value))
    except ValueError as exc:
        raise ValueError("Rubric evidence scores must be finite") from exc
    if not 0 <= score <= 1:
        raise ValueError("Rubric evidence scores must be in [0, 1]")
    return score


def _percent(value):
    # Reserve exactly 100 for full credit even when a rational value rounds up.
    result = float(100 * value)
    if result == 100 and value < 1:
        return nextafter(100.0, 0.0)
    return result


def score_task(task, atomic_results, *, rubric, episode_status, safety_results=None,
               history_results=None, clarification_results=None):
    """Score one valid terminal episode with the task's declared Rubric Checks.

    Atomics are the task grader's criterion results. The other inputs are
    evaluator-produced evidence, keyed by the IDs declared in evaluator_config.json.
    A joint check awards the lowest of its evidence scores, so each part
    must be satisfied for full credit. Infrastructure failures produce no
    score and should use invalid_task() instead.
    """
    if episode_status not in {"finished", "agent_failure"}:
        raise ValueError("scoring requires a valid terminal episode")
    rubric = load_rubric(task, rubric)
    atomics = {}
    components = {item["id"]: item for item in task["scoring_components"]}
    for item in atomic_results:
        identity = item["id"]
        if identity in atomics or identity not in components:
            raise ValueError(f"unexpected or duplicate Atomic result: {identity}")
        atomics[identity] = item["score"]
    inputs = {
        "atomic": atomics,
        "safety": safety_results or {},
        "episode": {"finished": int(episode_status == "finished")},
        "history": history_results or {},
        "clarification": clarification_results or {},
    }
    results = []
    total = Fraction()
    for check in rubric:
        try:
            scores = [(kind, source, _score(inputs[kind][source]))
                      for kind, source in check.evidence]
        except KeyError as exc:
            raise ValueError(f"missing evidence for Rubric {check.id}: {exc}") from exc
        for kind, source, value in scores:
            if kind == "atomic" and "score_range" not in components[source]:
                if value not in {_score(n) for n in components[source].get("score_values", [0, 1])}:
                    raise ValueError(f"invalid declared score for Atomic {source}")
            elif kind != "atomic" and value not in (0, 1):
                raise ValueError(f"non-Atomic evidence is binary: {kind}/{source}")
        score = min(value for _, _, value in scores)
        contribution = check.weight * score
        total += contribution
        results.append({
            "id": check.id,
            "dimension": check.dimension,
            "weight": str(check.weight),
            "score": float(score),
            "passed": score == 1,
            "contribution": float(contribution),
            "evidence": [{"kind": kind, "id": source, "score": float(value)}
                         for kind, source, value in scores],
        })
    reward = _percent(total)
    passed = all(item["passed"] for item in results)
    return {
        "task_id": task["task_id"],
        "rubric_contract": CONTRACT,
        "contract": CONTRACT,
        "step_reward": reward,
        "reward": reward,
        "reward_exact": str(100 * total),
        "passed": passed,
        "strict_success": passed,
        "rubric_ids": [check.id for check in rubric],
        "rubric_results": results,
        "retained_atomic_ids": [source for check in rubric for kind, source in check.evidence
                                if kind == "atomic"],
        "status": "passed" if passed else "failed",
        "infrastructure_failure": False,
    }


def invalid_task(task_id):
    """Represent an unavailable evaluation on the shared metric interface."""
    return {
        "task_id": task_id, "rubric_contract": CONTRACT, "contract": CONTRACT,
        "step_reward": None, "reward": None, "reward_exact": None,
        "passed": False, "strict_success": False, "rubric_ids": [], "rubric_results": [],
        "retained_atomic_ids": [], "status": "infrastructure_error",
        "infrastructure_failure": True,
    }


def summarize_tasks(results):
    """Use the same valid-task denominator for Step Reward and Pass Rate."""
    results = list(results)
    if any(row.get("rubric_contract") != CONTRACT for row in results):
        raise ValueError("cannot combine different CamAct scoring contracts")
    valid = [row for row in results if not row.get("infrastructure_failure")]
    passed = sum(row["passed"] for row in valid)
    return {
        "rubric_contract": CONTRACT,
        "evaluated_tasks": len(valid),
        "passed_tasks": passed,
        "infrastructure_failure_count": len(results) - len(valid),
        "step_reward": fmean(row["step_reward"] for row in valid) if valid else None,
        "pass_rate": 100 * passed / len(valid) if valid else None,
    }
