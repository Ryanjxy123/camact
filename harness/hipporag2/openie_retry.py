"""Retry failed native OpenIE parses without changing prompts or parsers.

The upstream LLM cache is populated before the native OpenIE parser runs. A
syntactically invalid extraction must therefore be evicted before retrying;
otherwise every resumed build sees the same failed response forever. Exact
rejected rows are archived before eviction. Successful extractions stay cached.
"""
from contextvars import ContextVar
import functools
import json
from pathlib import Path
import sqlite3
from uuid import uuid4

from filelock import FileLock

from .common import append, now


operation = ContextVar("hipporag2_openie_operation", default=None)


def invalidate_failed_response(llm, result, evidence, *, stage, chunk_id):
    response = result.response
    if not response or not Path(llm.cache_file_name).exists():
        return 0
    expected = {k: v for k, v in result.metadata.items() if k not in {"cache_hit", "error"}}
    removed = 0
    with FileLock(llm.cache_file_name + ".lock"):
        with sqlite3.connect(llm.cache_file_name) as connection:
            rows = connection.execute("SELECT key, message, metadata FROM cache WHERE message = ?", (response,)).fetchall()
            for key, message, metadata in rows:
                if json.loads(metadata) != expected:
                    continue
                # Persist first: a crash can leave a still-cached rejected row,
                # but can never discard the original response evidence.
                append(evidence, {"event": "native_openie_rejected_cache_row", "timestamp": now(),
                    "stage": stage, "chunk_id": chunk_id, "cache_key": key,
                    "message": message, "metadata": json.loads(metadata),
                    "native_parse_error": result.metadata["error"]})
                connection.execute("DELETE FROM cache WHERE key = ? AND message = ? AND metadata = ?",
                                   (key, message, metadata))
                removed += 1
    return removed


def install(rag, config, session):
    limit = config["roles"]["openie"]["retry_attempts"]
    evidence = Path(session) / "openie_rejected_cache.jsonl"
    events = Path(session) / "build_events.jsonl"
    for stage in ("ner", "triple_extraction"):
        original = getattr(rag.openie, stage)

        def decorate(original, stage):
            @functools.wraps(original)
            def extract(*args, **kwargs):
                ident = uuid4().hex
                chunk_id = kwargs.get("chunk_key", args[0] if args else None)
                for attempt in range(limit):
                    context = {"extraction_id": ident, "extraction_stage": stage,
                               "chunk_id": chunk_id, "parser_retry_index": attempt}
                    token = operation.set(context)
                    try:
                        result = original(*args, **kwargs)
                    finally:
                        operation.reset(token)
                    if not result.metadata.get("error"):
                        return result
                    removed = invalidate_failed_response(rag.extraction_llm, result, evidence,
                                                         stage=stage, chunk_id=chunk_id)
                    append(events, {"event": "native_openie_extraction_failed", "timestamp": now(),
                        **context, "evicted_invalid_cache_rows": removed,
                        "native_parse_error": result.metadata["error"], "will_retry": attempt + 1 < limit})
                return result
            return extract

        setattr(rag.openie, stage, decorate(original, stage))
