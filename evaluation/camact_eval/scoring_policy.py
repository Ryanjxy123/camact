"""Explicit, opt-in terminal policy above unchanged task rubric scores.

The legacy version remains the default. A policy result must be kept alongside
its original evaluation; it is not comparable to a legacy aggregate.
"""
from __future__ import annotations

import copy

LEGACY = "camact.scoring.legacy.v1"
TURN_LIMIT_ZERO = "camact.scoring.agent-turn-limit-zero.v1"
POLICIES = (LEGACY, TURN_LIMIT_ZERO)


def validate_policy(policy):
    if policy not in POLICIES:
        raise ValueError(f"unsupported scoring policy: {policy}")
    return policy


def trusted_turn_limit(submission, state):
    """Require a valid terminal Episode, not a label or a failed API request."""
    from benchmark.services.episode import episode_error
    if episode_error(submission, state):
        return False
    metadata = submission.get("runtime_metadata", {})
    turns, limit = metadata.get("agent_turns"), metadata.get("max_agent_turns")
    return (
        submission.get("trajectory_class") == "agent_failure"
        and metadata.get("status") == "agent_failure"
        and metadata.get("termination_reason") == "agent_turn_limit_exceeded"
        and metadata.get("failure_type") in (None, "agent_turn_limit_exceeded")
        and type(turns) is int and type(limit) is int
        and limit > 0 and turns >= limit
    )


def terminal_result(submission, state, *, policy=LEGACY, original=None):
    """Return a fresh policy result only for proven terminal turn exhaustion.

    Task-grader or evidence failures cannot certify execution. Conversely a
    valid terminal budget failure needs no image or semantic Judge decision.
    Original partial rubric scores, when available, remain diagnostic evidence.
    """
    validate_policy(policy)
    if policy != TURN_LIMIT_ZERO or not trusted_turn_limit(submission, state):
        return None
    result = copy.deepcopy(original) if original is not None else {}
    metadata = submission["runtime_metadata"]
    previous = {k: result.get(k) for k in (
        "score", "capability_score", "rubric_score", "completion_score",
        "strict_success", "status", "failure_type")}
    for name in ("score", "capability", "capability_score", "rubric_score", "completion_score"):
        result[name] = 0.0
    for name in ("strict_success", "passed", "overall_task_success"):
        result[name] = False
    for name in ("evaluation_infrastructure_failure", "completion_infrastructure_failure"):
        result.pop(name, None)
    reasons = result.setdefault("failure_reason", [])
    reasons.append({"type": "agent_failure", "message": "agent_turn_limit_exceeded"})
    result.update(
        task_id=submission["task_id"], status="failed", comparable=True,
        failure_type="agent_failure", agent_failure=True,
        infrastructure_failure=False, trajectory_class="agent_failure",
        termination_reason="agent_turn_limit_exceeded", retryable=False,
        scoring_policy=policy,
        scoring_policy_audit={
            "applied": True, "reason": "agent_turn_limit_exceeded",
            "agent_turns": metadata["agent_turns"],
            "max_agent_turns": metadata["max_agent_turns"],
            "session_id": metadata["session_id"],
            "original_aggregate": previous if original is not None else None,
            "rubric_criteria_preserved_as_diagnostics": original is not None,
            "comparable_with_legacy_aggregate": False,
        })
    if original is None:
        result.update(weighted_scoring_executed=False, atomic_criteria=[],
                      criterion_results={}, action_checks=[],
                      safety_score=None, final_state_score=None,
                      judge_summary={"status": "not_needed", "call_count": 0, "calls": []})
    return result
