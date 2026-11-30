"""Physical-request accounting from exact wire evidence; unknown stays unknown."""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

from .common import now, write

LEDGERS = {"hipporag_requests.jsonl", "role_requests.jsonl", "camroll_requests.jsonl", "judge_requests.jsonl"}
COUNT_FIELDS = ("logical_requests", "physical_requests", "http_operations", "retries", "sdk_retries",
    "parser_retry_requests", "failed_requests", "unfinished_http_requests", "unknown_usage_requests",
    "confirmed_usage_requests", "confirmed_input_tokens", "confirmed_output_tokens", "confirmed_total_tokens")


def summarize(paths, *, reconcile=True, split_openie=False):
    from harness.camroll.responses import usage
    paths = sorted(set(map(Path, paths)))
    attempts, logicals, caches = {}, {}, Counter()
    for path in paths:
        with path.open() as stream:
            for line in stream:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    # A writer can be between write and fsync during a live report.
                    continue
                if row.get("http_attempt_id"):
                    attempts[(str(path), row["http_attempt_id"])] = (path, row)
                elif row.get("event") in {"logical_started", "logical_finished"}:
                    logicals[(str(path), row["logical_request_id"])] = row
                elif row.get("event", "").endswith("cache_hit"):
                    caches[row["event"]] += 1
    stages = {}
    if split_openie:
        for path, row in attempts.values():
            if row.get("model_role") != "offline_openie":
                continue
            stage = row.get("extraction_stage")
            if not stage and row.get("request_body_file"):
                request = json.loads(gzip.decompress((path.parent / row["request_body_file"]).read_bytes()))
                messages = request.get("messages", [])
                system = messages[0].get("content", "") if messages else ""
                if system.startswith("Your task is to extract named entities from the given paragraph."):
                    stage = "ner"
                elif system.startswith("Your task is to construct an RDF (Resource Description Framework) graph"):
                    stage = "triple_extraction"
            stages[(str(path), row.get("logical_request_id"))] = stage or "unknown_stage"
    groups, evidence_errors, wires = {}, [], {}
    operations = set()
    def group(row, path):
        role = row.get("model_role", "unknown")
        if split_openie and role == "offline_openie":
            role += "_" + (row.get("extraction_stage") or stages.get((str(path),row.get("logical_request_id")), "unknown_stage"))
        key = row.get("phase", "unknown") + "/" + role
        return groups.setdefault(key, {"logical_requests":0,"physical_requests":0,"http_operations":0,
            "retries":0,"sdk_retries":0,"parser_retry_requests":0,"failed_requests":0,"unfinished_http_requests":0,
            "unknown_usage_requests":0,"confirmed_usage_requests":0,"confirmed_input_tokens":0,
            "confirmed_output_tokens":0,"confirmed_total_tokens":0,"http_statuses":{},"models":{}})
    for (path, _), row in logicals.items():
        group(row,path)["logical_requests"] += 1
    for path, row in attempts.values():
        g = group(row,path)
        g["physical_requests"] += 1
        # Earlier offline captures scoped a native embedding batch as one
        # logical call. Its different HTTP batches are distinct operations,
        # even though the reused observer labelled them retry_of each other.
        operation = (str(path), row.get("logical_request_id"), row.get("request_sha256") or row["http_attempt_id"])
        sdk_retry = operation in operations
        if "embedding" not in row.get("model_role", ""):
            sdk_retry = sdk_retry or bool(row.get("retry_of"))
        parser_retry = bool(row.get("parser_retry_index", 0)) and not sdk_retry
        g["http_operations"] += not sdk_retry
        g["sdk_retries"] += sdk_retry
        g["parser_retry_requests"] += parser_retry
        g["retries"] += sdk_retry or parser_retry
        operations.add(operation)
        g["failed_requests"] += row.get("status") in {"error", "interrupted", "failed"}
        g["unfinished_http_requests"] += row.get("status") == "in_flight"
        status = str(row.get("http_status"))
        g["http_statuses"][status] = g["http_statuses"].get(status,0)+1
        model = row.get("model_name", "unknown")
        g["models"][model] = g["models"].get(model,0)+1
        observed = row
        relative = row.get("response_body_file")
        raw = None
        if reconcile and relative:
            raw = gzip.decompress((path.parent / relative).read_bytes())
        elif reconcile and row.get("source_wire") and row.get("source_wire_request_id"):
            source=Path(row["source_wire"])
            if source not in wires:
                wires[source] = {}
                for line in source.read_text().splitlines():
                    try:
                        wire_row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if wire_row.get("capture_stage") == "completed":
                        wires[source][wire_row.get("request_id")] = wire_row
            actual_wire=wires[source].get(row["source_wire_request_id"],{})
            if isinstance(actual_wire.get("response_body"),str):
                raw=actual_wire["response_body"].encode()
        if raw is not None:
            if row.get("response_sha256") and hashlib.sha256(raw).hexdigest() != row["response_sha256"]:
                raise ValueError("Raw response digest mismatch: " + str(path))
            actual = usage(raw, "embedding" in row.get("model_role", ""))
            for field in ("input_tokens", "output_tokens", "total_tokens"):
                if row.get(field) is not None and actual.get(field) != row[field]:
                    evidence_errors.append({"ledger":str(path),"attempt":row["http_attempt_id"],"field":field})
            observed = {**row, **actual}
        complete = observed.get("usage_completeness") == "complete"
        g["confirmed_usage_requests"] += complete
        g["unknown_usage_requests"] += not complete
        for name in ("input_tokens", "output_tokens", "total_tokens"):
            value = observed.get(name)
            if isinstance(value,int) and value >= 0:
                g["confirmed_"+name] += value
    for g in groups.values():
        for name in ("input_tokens", "output_tokens", "total_tokens"):
            g[name] = g["confirmed_"+name] if not g["unknown_usage_requests"] else None
    return {"groups":groups,"cache_events":dict(caches),"physical_requests":len(attempts),
            "ledger_paths":[str(path.absolute()) for path in paths],
            "logical_requests":len(logicals),"wire_reconciliation_errors":evidence_errors,
            "logical_scope":"instrumented native or role calls; http_operations splits older multi-batch embedding calls",
            "retry_policy":"same logical call and exact request hash; native parser retries recorded separately",
            "unknown_is_zero":False,"estimated_tokens":False}


def merge_summaries(summaries):
    """Merge disjoint reconciled snapshots without rereading live ledgers."""
    result = summarize([])
    seen = set()
    for summary in summaries:
        paths = set(summary["ledger_paths"])
        if seen.intersection(paths):
            raise ValueError("Accounting snapshots contain overlapping request ledgers")
        seen.update(paths)
        result["physical_requests"] += summary["physical_requests"]
        result["logical_requests"] += summary["logical_requests"]
        result["wire_reconciliation_errors"].extend(summary["wire_reconciliation_errors"])
        result["cache_events"] = dict(Counter(result["cache_events"]) + Counter(summary["cache_events"]))
        for role, group in summary["groups"].items():
            target = result["groups"].setdefault(role, {**dict.fromkeys(COUNT_FIELDS, 0),
                "http_statuses": {}, "models": {}})
            for field in COUNT_FIELDS:
                target[field] += group[field]
            for field in ("http_statuses", "models"):
                target[field] = dict(Counter(target[field]) + Counter(group[field]))
    result["ledger_paths"] = sorted(seen)
    for group in result["groups"].values():
        for name in ("input_tokens", "output_tokens", "total_tokens"):
            group[name] = group["confirmed_" + name] if not group["unknown_usage_requests"] else None
    return result


def collect(root, output=None):
    root = Path(root)
    paths = [p for p in root.rglob("*.jsonl") if p.name in LEDGERS]
    result = summarize(paths)
    result.update(root=str(root), updated_at=now(), ledger_count=len(paths))
    if output:
        write(output,result)
    return result
