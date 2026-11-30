"""Observe official SDK calls, checkpoint completed embedding HTTP responses.

Algorithms, prompts, native LLM response cache, model/provider routing and index
manifests are unchanged. The offline HTTP cache only reuses complete, validated
embedding responses from this user and this endpoint/request body. Its hits do
not count as physical model requests or add tokens a second time.
"""
from __future__ import annotations

from contextlib import contextmanager
import gzip
import hashlib
import json
import os
from pathlib import Path
import time
from uuid import uuid4

import httpx

from harness.camroll.clients import Ledger, ObservedTransport
from harness.camroll.responses import usage

from .common import append, lock, now, read, write
from .resources import DiskGuard


from .admission import request_slot


class ModelTransport(httpx.BaseTransport):
    def __init__(self, ledger, config, *, group, cache_directory=None, inner=None):
        self.ledger = ledger
        self.config = config
        self.group = group
        self.cache = Path(cache_directory) if cache_directory else None
        self.observed = ObservedTransport(ledger, inner)
        self.disk = DiskGuard(config)

    def handle_request(self, request):
        body = request.read()
        if self.cache is not None:
            self.disk.wait(admission=True)
        if self.cache is None or not request.url.path.endswith("/embeddings"):
            return self._send(request)
        key = hashlib.sha256(str(request.url).encode() + b"\0" + body).hexdigest()
        directory = self.cache / key[:2]
        path = directory / (key + ".json.gz")
        with lock(directory / (key + ".lock"), blocking=True):
            if path.exists():
                cached = json.loads(gzip.decompress(path.read_bytes()))
                payload = cached["response_body"].encode()
                if hashlib.sha256(payload).hexdigest() != cached["response_sha256"]:
                    raise ValueError("Embedding response checkpoint hash changed")
                self.ledger.append({"event": "embedding_response_cache_hit", "cache_key": key,
                    "cache_file": str(path), "timestamp": now(), "physical_request": False,
                    "original_response_sha256": cached["response_sha256"]})
                return httpx.Response(200, content=payload, headers={"content-type": "application/json"}, request=request)
            response = self._send(request)
            payload = response.content
            if response.status_code == 200:
                data = json.loads(payload)
                request_data = json.loads(body)
                items = sorted(data.get("data", []), key=lambda item: item["index"])
                complete = usage(payload, True)["usage_completeness"] == "complete"
                expected = self.config["roles"]["embedding"]["dimension"]
                if (complete and [item["index"] for item in items] == list(range(len(request_data["input"])))
                        and all(len(item["embedding"]) == expected for item in items)):
                    self.disk.wait()
                    directory.mkdir(parents=True, exist_ok=True)
                    temporary = path.with_suffix(".tmp-" + uuid4().hex)
                    with temporary.open("xb") as stream:
                        stream.write(gzip.compress(json.dumps({"response_body": payload.decode(),
                            "response_sha256": hashlib.sha256(payload).hexdigest(),
                            "endpoint": str(request.url), "request_sha256": hashlib.sha256(body).hexdigest(),
                            "created_at": now()}, ensure_ascii=False).encode()))
                        stream.flush()
                        os.fsync(stream.fileno())
                    temporary.replace(path)
            return response

    def _send(self, request):
        self.disk.wait()
        with request_slot(self.config, self.group, self.ledger.path.parent):
            return self.observed.handle_request(request)

    def close(self):
        self.observed.close()


def observe_native(rag, config, ledger_path, *, phase, user, session, cache_directory=None, inner=None):
    secrets = [os.environ.get(r["api_key_env"], "") for r in config["roles"].values()]
    ledger = Ledger(ledger_path, {"phase": phase, "user_id": user, "session_id": str(session),
                    "attempt_id": str(session), "experiment_id": config["archive"]}, secrets)
    llm = rag.extraction_llm
    native_llm_client = llm.openai_client
    llm.openai_client = native_llm_client.with_options(
        http_client=httpx.Client(transport=ModelTransport(ledger, config, group="deepseek", inner=inner)),
        timeout=config["roles"]["openie"]["timeout_seconds"])
    native_llm_client.close()
    original_infer = llm.infer
    role = ("offline_openie" if phase == "offline" else
            "index_validation_recognition_memory" if phase == "index_validation" else "online_recognition_memory")

    def infer(*args, **kwargs):
        with ledger.logical(role, config["roles"]["openie"]["model"]) as logical:
            from .openie_retry import operation
            if operation.get():
                logical.update(operation.get())
            result = original_infer(*args, **kwargs)
            if len(result) == 3 and result[2]:
                ledger.append({"event": "official_llm_cache_hit", "logical_request_id": logical["logical_request_id"],
                    "model_role": role, "model_name": config["roles"]["openie"]["model"],
                    "timestamp": now(), "physical_request": False})
            return result
    llm.infer = infer
    # DSPyFilter captured the bound method during the native constructor.
    rag.rerank_filter.llm_infer_fn = infer

    embedding = rag.embedding_model
    native_embedding_client = embedding.client
    embedding.client = native_embedding_client.with_options(
        http_client=httpx.Client(transport=ModelTransport(ledger, config, group="embedding",
            cache_directory=cache_directory, inner=inner)))
    native_embedding_client.close()
    original_batch = embedding.batch_encode
    original_encode = embedding.encode
    embedding_role = ("offline_embedding" if phase == "offline" else
        "index_validation_embedding" if phase == "index_validation" else "online_query_embedding")

    def encode(texts):
        with ledger.logical(embedding_role, config["roles"]["embedding"]["model"]):
            return original_encode(texts)

    def batch(texts, **kwargs):
        result = original_batch(texts, **kwargs)
        if result.ndim != 2 or result.shape[1] != config["roles"]["embedding"]["dimension"]:
            raise ValueError("Native embedding dimension differs from the configured provider")
        return result

    embedding.encode = encode
    embedding.batch_encode = batch
    if phase == "offline":
        from .openie_retry import install
        install(rag, config, session)
    return ledger


class AdmissionTransport(httpx.BaseTransport):
    """Admission only, for clients that already retain their own exact wire."""
    def __init__(self, config, group, audit_root, inner=None):
        self.config, self.group, self.audit_root = config, group, audit_root
        self.inner = inner or httpx.HTTPTransport(retries=0)

    def handle_request(self, request):
        DiskGuard(self.config).wait()
        with request_slot(self.config, self.group, self.audit_root):
            return self.inner.handle_request(request)

    def close(self):
        self.inner.close()
