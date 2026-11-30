from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path
from datetime import datetime, timezone

def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def dump(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".writing")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def append(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n")


def read(path: Path, default=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default


def rows(path: Path):
    if path.is_file():
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    yield json.loads(line)


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def object_sha(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


class Trace:
    """Append-only original observations, with content-addressed original image bytes."""

    def __init__(self, directory: Path):
        self.directory = directory
        self.sequence = 0

    def materialize(self, value):
        if isinstance(value, dict):
            return {key: self.materialize(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self.materialize(item) for item in value]
        if isinstance(value, str) and value.startswith("data:image/") and ";base64," in value:
            header, encoded = value.split(";base64,", 1)
            payload = base64.b64decode(encoded, validate=True)
            digest = hashlib.sha256(payload).hexdigest()
            target = self.directory / "observations" / digest
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                target.write_bytes(payload)
            return {"clar_blob": str(target.relative_to(self.directory)), "sha256": digest,
                    "media_type": header[5:], "bytes": len(payload), "encoding": "original_data_url"}
        return value

    def event(self, kind: str, **value) -> None:
        self.sequence += 1
        append(self.directory / "trace.jsonl", {"sequence": self.sequence, "timestamp": now(),
               "kind": kind, **self.materialize(value)})

    def diagnostic(self, kind: str, **value) -> None:
        append(self.directory / "diagnostics.jsonl", {"timestamp": now(), "kind": kind, **value})
