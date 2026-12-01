from __future__ import annotations
import argparse
import json
from pathlib import Path
from .config import load, archive_path, NAMES
from benchmark.paths import PROJECT_ROOT, use_dataset, validate_release

def main():
    p = argparse.ArgumentParser(description="CamAct official multi-harness outer adapter")
    p.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/native.example.json")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("check-config")
    run = sub.add_parser("run", help="Execute one real task only after providers are configured")
    for option in ("harness", "user", "task", "output"):
        run.add_argument("--" + option, required=True, **({"choices": NAMES} if option == "harness" else {}))
    run.add_argument("--save-artifacts", action="store_true", help="Retain complete raw evidence after Unified Evaluator finishes")
    run.add_argument("--benchmark-root", help="Verified Benchmark snapshot")
    run.add_argument("--evaluation-python", help="Explicit Python 3.13 evaluator executable")
    run.add_argument("--token-tracking", action=argparse.BooleanOptionalAction, default=None,
                     help="Collect Agent model usage; default off")
    args = p.parse_args()
    config = load(args.config, benchmark_root=getattr(args, "benchmark_root", None))
    if args.command == "run" and args.token_tracking is not None:
        config = {**config, "token_tracking": {"enabled": args.token_tracking}}
    if args.command == "check-config":
        from .config import provider_ready
        from .coordinator import execution_limits
        from harness.common.roles import role_provider
        ready = {}
        for name, entry in config["harnesses"].items():
            installed = Path(entry["executable"]).is_file()
            try:
                provider_ready(name, entry["provider"])
                ready[name] = {"ready": True, "installed": installed,
                    "effective_limits": execution_limits(config, entry, name=name)}
            except ValueError as exc:
                ready[name] = {"ready": False, "installed": installed, "reason": str(exc)}
        roles = {}
        for role in ("simulator", "judge"):
            try:
                role_provider(config.get(role, {}), role=role, protocol="openai-chat")
                roles[role] = {"ready": True}
            except ValueError as exc:
                roles[role] = {"ready": False, "reason": str(exc)}
        result = {"schema": "valid", "harnesses": list(config["harnesses"]), "providers": ready, "roles": roles,
                  "evaluation": config.get("evaluation", {})}
    else:
        if args.harness not in config["harnesses"]:
            p.error(f"Missing harness configuration for {args.harness}")
        config["benchmark_root"] = str(validate_release(config["benchmark_root"]))
        executable = Path(config["harnesses"][args.harness]["executable"])
        if not executable.is_file():
            p.error(f"Install {args.harness} using scripts/install_runtimes.sh or set its executable")
        if args.harness == "openclaw":
            import os
            import subprocess
            import sys

            entry = config["harnesses"]["openclaw"]
            if "openclaw_home_backend" not in entry:
                home_parent = os.environ.get("CAMACT_OPENCLAW_TMPDIR", "/tmp")
                filesystem = subprocess.check_output(["stat", "-f", "-c", "%T", home_parent], text=True).strip()
                entry["openclaw_home_backend"] = "ext4" if filesystem in {"ext2/ext3", "ext4"} else "tmpfs"
            if entry["openclaw_home_backend"] == "tmpfs":
                from .private_tmpfs import launch_if_needed
                code = launch_if_needed(archive_path(args.output), sys.argv[1:])
                if code is not None:
                    raise SystemExit(code)
        result = run_evaluated(config, args.harness, args.user, args.task, archive_path(args.output),
                               save_artifacts=args.save_artifacts, evaluation_python=args.evaluation_python)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 2 if result.get("summary", {}).get("infrastructure_failure_count") else 0

def run_evaluated(config, name, user, task, output, *, save_artifacts=False, evaluation_python=None):
    """Retention is applied after the same execution and formal scoring path."""
    import os
    from .coordinator import run, execution_limits
    from harness.common.roles import role_provider
    from harness.common.artifacts import RunArtifacts, evaluate_artifacts
    from evaluation.camact_eval.schema import StandardRunArtifact
    judge = role_provider(config.get("judge", {}), role="judge", protocol="openai-chat")
    secrets = [os.environ.get(entry.get("provider", {}).get("api_key_env") or "", "")
               for entry in config.get("harnesses", {}).values()]
    secrets.extend(os.environ.get(config.get(role, {}).get("api_key_env") or "", "") for role in ("simulator", "judge"))
    with RunArtifacts(output, save_artifacts=save_artifacts, secrets=secrets) as storage:
        from harness.common.usage.collector import enabled
        from harness.common.usage.report import safe_report
        tracking = enabled(config)
        execution_config = {**config, "_token_run_id": str(storage.output)} if tracking else config
        try:
            with use_dataset(config["benchmark_root"]):
                execution = run(execution_config, name, user, task, storage.work_dir / "execution")
        finally:
            if tracking:
                safe_report([storage.work_dir / "execution"], storage.output / "token_usage")
        artifact_path = execution.get("artifact") or execution.get("artifact_path")
        if not artifact_path:
            raise ValueError("Native execution did not export a StandardRunArtifact")
        source = storage.work_dir / "standard_run_artifacts.jsonl"
        artifact = StandardRunArtifact.read(Path(artifact_path))
        source.write_text(json.dumps(artifact.document_for_path(source), ensure_ascii=False) + "\n", encoding="utf-8")
        document = evaluate_artifacts(source, Path(config["benchmark_root"]), judge_role=judge,
            judge_mode="env", output=storage.work_dir / "evaluation" / "result.json",
            scoring_policy=config.get("evaluation", {}).get("scoring_policy", "camact.scoring.legacy.v1"),
            evaluation_python=evaluation_python or config.get("evaluation", {}).get("python_windows" if os.name == "nt" else "python"))
        snapshot = {**config, "selected_harness": name,
                    "effective_execution_limits": execution_limits(config, config["harnesses"][name], name=name)}
        storage.finish(document, config=snapshot, summary=document.get("summary", {}))
    return {"result": str(output / "result.json"), "summary": document.get("summary", {}),
            "save_artifacts": save_artifacts,
            **({"token_usage_report": str(output / "token_usage/summary.json")} if tracking else {})}

if __name__ == "__main__":
    raise SystemExit(main())
