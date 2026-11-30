from __future__ import annotations
import json
import os
from pathlib import Path
import re
import shutil
from benchmark.paths import PROJECT_ROOT, dataset_root, project_path
from urllib.parse import urlsplit

NAMES = ("claude", "codex", "deepseek", "openclaw")
METHODS = NAMES
PROTOCOLS = {
    "claude": {"anthropic-messages"},
    "codex": {"openai-responses"},
    "openclaw": {"openai-responses", "openai-chat", "anthropic-messages"},
    "deepseek": {"deepseek-messages"},
}

def load(path: Path, *, benchmark_root=None) -> dict:
    value = json.loads(project_path(path).read_text(encoding="utf-8"))
    if value.get("schema_version") != "camact.multi_harness_config.v1":
        raise ValueError("Unsupported configuration schema")
    if value.get("tool_profile") != "native" or value.get("album_extensions", {}).get("enabled"):
        raise ValueError("Only native profile is implemented; album extension slot is reserved")
    value["benchmark_root"] = str(dataset_root(benchmark_root or os.environ.get("CAMACT_BENCHMARK_ROOT") or value.get("benchmark_root")))
    tools = PROJECT_ROOT / ".tools"
    lock = json.loads(Path(__file__).with_name("runtimes.json").read_text())
    entries = value.get("harnesses", {})
    if not entries or set(entries) - set(NAMES):
        raise ValueError(f"Configure at least one supported native harness: {NAMES}")
    for name, entry in entries.items():
        if entry.get("sandbox_backend", "bwrap") not in {"bwrap", "gvisor"}:
            raise ValueError(f"{name}: unsupported sandbox backend")
        if "api_key" in entry.get("provider", {}):
            raise ValueError("Use api_key_env; inline API keys are forbidden")
        locked = lock["cli"][name]
        package_root = tools / name
        binary = locked["executable"]
        installed = package_root / "node_modules" / ".bin" / binary
        override = entry.get("executable")
        entry["executable"] = str(
            project_path(override) if override else installed if installed.is_file()
            else shutil.which(binary) or installed)
        entry.setdefault("version", locked["version"])
        default_roots = [package_root] if installed.is_file() and not override else []
        node = tools / "node" / "bin" / "node"
        if node.is_file():
            default_roots.append(tools / "node")
            entry.setdefault("node_executable", str(node))
        runtime_roots = [project_path(p) for p in entry.get("runtime_roots", default_roots)]
        data = Path(value["benchmark_root"])
        if any(root in {Path.home(), PROJECT_ROOT, Path("/")} or PROJECT_ROOT.is_relative_to(root)
               or data.is_relative_to(root) or root.is_relative_to(data) for root in runtime_roots):
            raise ValueError(f"{name}: runtime roots must be dedicated package directories")
        entry["runtime_roots"] = [str(root) for root in runtime_roots]
        if entry.get("node_executable"):
            entry["node_executable"] = str(project_path(entry["node_executable"]))
        entry["runsc"] = str(project_path(entry.get("runsc") or tools / "gvisor" /
                                          lock["gvisor"]["version"] / "runsc"))
    value.setdefault("distro", None)
    for role in ("simulator", "judge"):
        if "api_key" in value.get(role, {}):
            raise ValueError(f"{role}: use api_key_env; inline API keys are forbidden")
    return value

def provider_ready(name: str, provider: dict, *, require_key: bool = True):
    for key in ("provider", "model", "base_url", "api_key_env", "protocol"):
        if not provider.get(key):
            raise ValueError(f"{name}: provider.{key} is not configured")
    if provider["protocol"] not in PROTOCOLS[name]:
        raise ValueError(f"{name}: protocol is not supported by this adapter: {provider['protocol']}")
    parsed = urlsplit(provider["base_url"])
    if parsed.scheme not in {"https", "http"} or not parsed.netloc or parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("base_url must be an HTTP(S) URL without credentials, query or fragment")
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", provider["api_key_env"]):
        raise ValueError("Invalid API key environment variable name")
    if require_key and not os.environ.get(provider["api_key_env"]):
        raise ValueError(f"Missing environment variable: {provider['api_key_env']}")
    from harness.common.roles import role_provider
    role_provider(provider, role="agent", protocol=provider["protocol"], require_key=require_key)

def archive_path(value: str) -> Path:
    return project_path(value)
