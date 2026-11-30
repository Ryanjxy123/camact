"""Common Confirmed Usage and All Physical Attempts reporting contract.

This consumes existing request-normalizer facts. It never estimates usage,
edits a request, borrows retry counters, or changes an Agent loop/transport.
"""
from __future__ import annotations

from collections import Counter
import copy

VERSION = "camact.usage.confirmed.v1"
PRIMARY = ("input_tokens", "output_tokens", "total_tokens")
NOTICE = ("本表 Token 采用 Confirmed Usage 口径，排除无法确认实际消耗的请求；"
          "模型请求数仍包含所有物理 HTTP 请求。所列 Token 为已确认消耗的准确合计，"
          "不代表全部请求的最终实际计费总量。")


def normalized(row):
    if isinstance(row.get("standardized_tokens"), dict):
        return row
    from .normalization import normalize_request
    return {**row, **normalize_request(row)}


def classification(row):
    """Reliable failed generations count just like reliable successful ones."""
    row = normalized(row)
    tokens = row.get("standardized_tokens") or {}
    valid = (row.get("comparable") is True and row.get("usage_status") == "complete"
             and all(type(tokens.get(key)) is int and tokens[key] >= 0 for key in PRIMARY)
             and tokens["input_tokens"] + tokens["output_tokens"] == tokens["total_tokens"])
    if not valid:
        return "unknown_usage"
    if row.get("coverage_status") == "verified_zero" or row.get("usage_source") == "verified_preinference_rejection":
        proof = row.get("preinference_rejection") or {}
        if (all(tokens[key] == 0 for key in PRIMARY)
                and proof.get("schema_version") == "camact.preinference_rejection.v1"
                and proof.get("reason") == "request_encoding_rejected_before_decode"
                and proof.get("response_sha256") == row.get("response_sha256")
                and bool(row.get("response_sha256"))):
            return "confirmed_zero"
        return "unknown_usage"
    return "reliable_provider_usage"


def exclusion_reason(row):
    return (row.get("usage_gap_reason") or row.get("missing_reason")
            or "unreliable_" + str(row.get("usage_status") or "unverified_usage"))


def views(rows):
    """Two explicit views over exactly the same physical request inventory.

    Legacy exact/known totals remain separate. Confirmed integers are exact
    only for included requests; lower bounds never imply exact billing.
    """
    rows = [normalized(row) for row in rows]
    classes = [classification(row) for row in rows]
    counts = Counter(classes)
    included = [r for r, state in zip(rows, classes) if state != "unknown_usage"]
    excluded = [r for r, state in zip(rows, classes) if state == "unknown_usage"]
    tokens = {key: sum(row["standardized_tokens"][key] for row in included) for key in PRIMARY}
    reasons = dict(sorted(Counter(exclusion_reason(row) for row in excluded).items()))
    def failed(row):
        return (row.get("request_status") in {"error", "failed", "interrupted", "timeout"}
                or type(row.get("http_status")) is int and row["http_status"] >= 400
                or row.get("generation_status") in {"failed_generation_with_usage", "incomplete_generation"})
    confirmed = {
        "policy_version": VERSION, "tokens": tokens,
        "physical_http_requests": len(rows), "included_requests": len(included),
        "reliable_provider_usage_requests": counts["reliable_provider_usage"],
        "confirmed_zero_requests": counts["confirmed_zero"],
        "excluded_unknown_usage_requests": len(excluded),
        "usage_coverage": len(included) / len(rows) if rows else None,
        "provider_usage_coverage": counts["reliable_provider_usage"] / len(rows) if rows else None,
        "included_failed_requests": sum(failed(r) for r in included),
        "excluded_reason_counts": reasons,
        "exact_for_included_requests": True, "all_physical_usage_exact": not excluded,
        "billing_total_exact": False, "notice": NOTICE,
    }
    audit = {
        "policy_version": VERSION, "physical_http_requests": len(rows),
        "known_token_lower_bound": tokens.copy(),
        "lower_bound_display": {key: "≥" + str(value) for key, value in tokens.items()},
        "confirmed_zero_requests": counts["confirmed_zero"], "unknown_usage_requests": len(excluded),
        "unknown_reason_counts": reasons,
        "request_records_preserved": True,
        "unknown_request_ids": [r.get("physical_http_attempt_id") or r.get("model_request_id") for r in excluded],
    }
    return {"confirmed_usage": confirmed, "all_physical_attempts": audit}


def merge_physical_attempts(*sources):
    """Append-only union by real role/request UUID, rejecting conflicting copies.

    Repeated evidence is recorded as an alias. Neither repeated payload hashes
    nor retry order can identify one physical request.
    """
    output, aliases = {}, []
    ownership = ("run_id", "harness_id", "user_id", "task_id", "attempt_id")
    facts = (*ownership, "request_sha256", "response_sha256", "http_status", "request_status",
             "standardized_tokens", "coverage_status", "usage_status", "comparable")
    for source_name, rows in sources:
        for original in rows:
            row = normalized(original)
            request_id = row.get("physical_http_attempt_id") or row.get("model_request_id")
            if not request_id or not row.get("role"):
                raise ValueError("physical request identity/role is missing")
            key = row["role"], request_id
            if key in output:
                previous = output[key]
                if any(previous.get(field) != row.get(field) for field in facts):
                    raise ValueError("conflicting physical request evidence: " + str(key))
                aliases.append({"role": key[0], "request_id": request_id, "source": source_name,
                                "evidence": copy.deepcopy(row.get("evidence"))})
                continue
            output[key] = {**copy.deepcopy(row), "accounting_source": source_name}
    return list(output.values()), aliases
