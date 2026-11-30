"""Narrow CLAR-only provider identities verified by the real gateway probe.

The canonical Baseline's source and identity defaults stay unchanged. This
mapping is a response label for the explicitly requested model, never a fallback.
"""
from contextlib import contextmanager


VERIFIED_ALIASES = {"deepseek-v4.1-flash": {
    "DeepSeek-V4.1-Flash-1017": "deepseek-v4.1-flash",
}}
PROOF = "validation/connectivity_attempt_005/visual_wire.jsonl"


@contextmanager
def verified_model_aliases(baseline):
    original = baseline._provider_model_aliases

    def aliases(requested):
        return {**original(requested), **VERIFIED_ALIASES.get(requested, {})}

    baseline._provider_model_aliases = aliases
    try:
        yield
    finally:
        baseline._provider_model_aliases = original


def check_model(directory, requested):
    from harness.baseline import cli as baseline
    with verified_model_aliases(baseline):
        result = baseline._provider_model_policy(directory, requested)
    if requested in VERIFIED_ALIASES:
        result["clar_gateway_identity_proof"] = PROOF
        result["historical_baseline_model_identity_proven_equal"] = False
    return result
