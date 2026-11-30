"""Versioned handling of an unknown *observation*, without inventing facts.

The raw visual reader and task-owned dependencies remain authoritative. A
photo-ID match depends on a committed receipt, whereas a registered visual
check depends on proof of the Agent's observation. A semantic Judge can still
need the original attached image even when that observation cannot be proven.
"""
from __future__ import annotations

LEGACY = "camact.evidence.task-gate.v1"
PER_CRITERION = "camact.evidence.per-criterion.v1"
POLICIES = (LEGACY, PER_CRITERION)


def validate_policy(policy):
    if policy not in POLICIES:
        raise ValueError(f"unsupported evidence policy: {policy}")
    return policy


def visual_decision(audit, policy):
    """Return an atomic decision, retaining the untouched source audit.

    Unknown never establishes an observation. Only the new policy awards zero
    to the registered dependent check; no Judge decision is manufactured and
    no image, receipt, task rubric or normalization denominator is changed.
    """
    validate_policy(policy)
    if audit["status"] == "evidence_unknown":
        if policy == LEGACY:
            return None
        return {"score": 0, "passed": False,
                "reason": "Insufficient trusted visual observation evidence.",
                "evidence": [{"visual_evidence": audit}],
                "evidence_adjudication": {"policy": policy,
                    "status": "insufficient_evidence", "source_status": "evidence_unknown",
                    "judge_decision": False}}
    return {"score": audit["score"], "passed": audit["score"] == 1,
            "reason": audit["reason"], "evidence": [{"visual_evidence": audit}]}
