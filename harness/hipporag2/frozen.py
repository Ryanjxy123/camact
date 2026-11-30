"""Required frozen-index functions, extracted without algorithm changes."""
import functools
from pathlib import Path
import time
from harness.hipporag2 import OFFICIAL_COMMIT
from harness.hipporag2.common import bootstrap, fingerprint, read, sha

def index_config(config):
    """Only public configuration that determines the official index content."""
    return {"method": "hipporag2", "openie": {k:v for k,v in config["roles"]["openie"].items() if k != "api_key_env"},
            "embedding": {k:v for k,v in config["roles"]["embedding"].items() if k != "api_key_env"},
            "official": config["official"], "document_schema": "image-caption-source-header-v1"}


def load_documents(config, user):
    directory = Path(config["memory_root"]) / user
    payload = read(directory / "documents.json")
    manifest = read(directory / "caption_manifest.json")
    if payload["user_id"] != user or fingerprint(payload) != manifest["export_payload_sha256"]:
        raise ValueError("Frozen caption export identity or content changed")
    if not manifest["complete"] or not manifest["images_verified"]:
        raise ValueError("Frozen captions were not fully validated")
    return payload["records"], manifest


def base_config(config, user, *, force_graph_rebuild=False):
    bootstrap()
    from hipporag.utils.config_utils import BaseConfig
    return BaseConfig(save_dir=str(Path(config["index_root"]) / user),
        llm_name=config["roles"]["openie"]["model"], llm_base_url=config["roles"]["openie"]["base_url"],
        llm_api_key_env=config["roles"]["openie"]["api_key_env"],
        embedding_model_name=config["roles"]["embedding"]["model"], embedding_provider="openai",
        embedding_base_url=config["roles"]["embedding"]["base_url"],
        embedding_api_key_env=config["roles"]["embedding"]["api_key_env"],
        force_index_from_scratch=force_graph_rebuild, **config["official"])


def working_directory(config, user):
    name = config["roles"]["openie"]["model"].replace("/", "_") + "_" + config["roles"]["embedding"]["model"].replace("/", "_")
    return Path(config["index_root"]) / user / name


def index_artifacts(directory):
    # Mutable logs/HTTP cache are outside the native working directory.
    return {str(path.relative_to(directory)): sha(path) for path in sorted(Path(directory).rglob("*"))
            if path.is_file() and not path.name.endswith((".lock", ".tmp"))
            and "embedding_http_cache" not in path.parts and "llm_cache" not in path.parts
            and path.name not in {"hipporag_requests.jsonl","request_admission.jsonl","build_events.jsonl","build_manifest.json"}}


def check_index(config, user):
    directory = Path(config["index_root"]) / user
    manifest = read(directory / "build_manifest.json")
    records, captions = load_documents(config, user)
    if (manifest.get("complete") is not True or manifest["user_id"] != user or
            manifest["official_commit"] != OFFICIAL_COMMIT or manifest["index_configuration"] != index_config(config)
            or manifest["caption_manifest_sha256"] != fingerprint(captions)):
        raise ValueError("Native index is not accepted for this user/configuration")
    if index_artifacts(working_directory(config, user)) != manifest["native_artifacts"]:
        raise ValueError("Frozen native index content changed")
    return manifest


def trace_retrieval(rag, output):
    """Observe native methods without changing inputs, return values or ranking."""
    calls = []
    for name in ("retrieve", "get_query_embeddings", "get_fact_scores", "rerank_facts",
                 "graph_search_with_fact_entities", "run_ppr", "dense_passage_retrieval"):
        original = getattr(rag, name)
        def decorate(original, name):
            @functools.wraps(original)
            def call(*args, **kwargs):
                started = time.monotonic()
                value = original(*args, **kwargs)
                row = {"method": name, "module": original.__module__, "seconds": time.monotonic()-started}
                if name == "rerank_facts":
                    row.update(facts_before=value[2].get("facts_before_rerank", []),
                               facts_after=value[2].get("facts_after_rerank", []),
                               recognition_error=value[2].get("error"))
                calls.append(row)
                return value
            return call
        setattr(rag, name, decorate(original, name))
    return calls
