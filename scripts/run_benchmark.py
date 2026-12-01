#!/usr/bin/env python3
"""Select tasks from the published index and run their existing Harness CLIs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark.paths import PROJECT_ROOT, dataset_revision, project_path, validate_release
from benchmark.scoring.adapter import CONTRACT, invalid_task, summarize_tasks
from evaluation.camact_eval.aggregation import _exclusion_reason
from evaluation.camact_eval.schema import validate_evaluation_result_document

NATIVE = {"claude-code": "claude", "codex": "codex", "dsh": "deepseek", "openclaw": "openclaw"}
HARNESS = ("canonical", "clar", "camroll", "hipporag2", *NATIVE)


def run_plan(args, selected, dataset, output):
    config = str(project_path(args.config))
    python = args.python or sys.executable
    if args.python and "/" in python:
        python = str(PROJECT_ROOT / Path(python).expanduser())
    groups = {}
    for row in selected:
        groups.setdefault(row["user_id"], []).append(row["task_folder"])
    commands = []
    results = []
    for user, tasks in groups.items():
        group = output / user
        if args.harness in {"canonical", "clar"}:
            module = "camact_harness" if args.harness == "canonical" else "harness.clar"
            commands.append([python, "-B", "-m", module, "run", "--config", config,
                             "--user-id", user, "--tasks", *tasks, "--parallel", str(args.parallel),
                             "--run-dir", str(group), "--save-artifacts", "--benchmark-root", str(dataset)])
            results.append(group / "result.json")
        elif args.harness == "camroll":
            commands.append([python, "-B", "-m", "harness.camroll", "--config", config,
                             "--benchmark-root", str(dataset), "run", "--user", user, "--tasks", *tasks,
                             "--archive", str(group), "--user-parallel", "1",
                             "--task-parallel", str(args.parallel)])
            results.extend(group / "runs" / user / task / "result.json" for task in tasks)
        else:
            for task in tasks:
                target = group / task
                if args.harness == "hipporag2":
                    module, tail = "harness.hipporag2", ["task"]
                else:
                    module, tail = "harness.native_harness.cli", ["run"]
                prefix = [python, "-B", "-m", module, "--config", config]
                benchmark_flag = ["--benchmark-root", str(dataset)]
                if args.harness == "hipporag2":
                    prefix += benchmark_flag
                else:
                    tail += [*benchmark_flag, "--harness", NATIVE[args.harness], "--save-artifacts"]
                commands.append(prefix + tail + ["--user", user, "--task", task, "--output", str(target)])
                results.append(target / "result.json")
    return commands, results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--harness", choices=HARNESS, required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--benchmark-root", help="Verified Benchmark snapshot")
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument("--users", nargs="+")
    scope.add_argument("--all-users", action="store_true")
    parser.add_argument("--tasks", nargs="+", help="Task folders or canonical task IDs")
    parser.add_argument("--parallel", type=int, default=1)
    parser.add_argument("--output", required=True, help="New run directory")
    parser.add_argument("--python", help="Alternative interpreter, typically for HippoRAG2")
    parser.add_argument("--dry-run", action="store_true", help="Print the resolved plan without running models")
    args = parser.parse_args()
    if args.parallel < 1:
        parser.error("--parallel must be positive")
    try:
        config = project_path(args.config)
        if not config.is_file():
            raise ValueError(f"Missing configuration: {config}")
        settings = json.loads(config.read_text())
        data_path = settings.get("benchmark_root")
        if args.harness in {"camroll", "hipporag2"} and not (args.benchmark_root or os.environ.get("CAMACT_BENCHMARK_ROOT")):
            formal_path = os.environ.get("CAMACT_CONFIG") or settings.get("camact_config")
            if formal_path:
                data_path = json.loads(project_path(formal_path).read_text()).get("benchmark_root")
        dataset = validate_release(args.benchmark_root or os.environ.get("CAMACT_BENCHMARK_ROOT") or data_path)
        output = project_path(args.output)
        rows = [json.loads(line) for line in (dataset / "tasks.jsonl").read_text(encoding="utf-8").splitlines() if line]
        scoped = [row for row in rows if not args.users or row["user_id"] in args.users]
        missing_users = set(args.users or ()) - {row["user_id"] for row in scoped}
        if missing_users:
            raise ValueError(f"Unknown users: {', '.join(sorted(missing_users))}")
        def matches(row, task):
            return task in (row["task_id"], row["task_folder"])
        missing_tasks = [task for task in args.tasks or () if not any(matches(row, task) for row in scoped)]
        if missing_tasks:
            raise ValueError(f"Unknown tasks in selected users: {', '.join(missing_tasks)}")
        selected = [row for row in scoped if not args.tasks or any(matches(row, task) for task in args.tasks)]
        commands, result_paths = run_plan(args, selected, dataset, output)
        plan = {"harness": args.harness, "dataset_revision": dataset_revision(dataset),
                "tasks": [{"user_id": row["user_id"], "task_id": row["task_id"],
                           "task": row["task_folder"]} for row in selected],
                "commands": commands, "result_paths": [str(path.relative_to(output)) for path in result_paths]}
        if args.dry_run:
            print(json.dumps(plan, indent=2))
            return 0
        output.mkdir(parents=True, exist_ok=False)
        (output / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
        # Existing Canonical/CLAR and CamRoll launchers manage the task budget
        # within each group. Single-task launchers share this outer pool.
        workers = 1 if args.harness in {"canonical", "clar", "camroll"} else args.parallel
        def execute(item):
            index, command = item
            with (output / f"launcher-{index:04d}.log").open("w") as log:
                return subprocess.run(command, cwd=PROJECT_ROOT, stdout=log, stderr=subprocess.STDOUT,
                                      env={**os.environ, "CAMACT_BENCHMARK_ROOT": str(dataset)}).returncode
        with ThreadPoolExecutor(max_workers=workers) as pool:
            codes = list(pool.map(execute, enumerate(commands, 1)))
        expected = {(row["user_id"], row["task_id"]) for row in selected}
        scored = {}
        for path in result_paths:
            if path.is_file():
                result = validate_evaluation_result_document(json.loads(path.read_text()))
                for row in result["evaluations"]:
                    key = (row["user_id"], row["task_id"])
                    if key not in expected or key in scored:
                        raise ValueError(f"Unexpected or duplicate task result in {path}")
                    if row.get("rubric_contract") != CONTRACT:
                        raise ValueError(f"Unexpected scoring contract in {path}")
                    if _exclusion_reason(row) is not None:
                        row = invalid_task(key[1])
                    scored[key] = row
        missing = sorted(expected - scored.keys())
        summary = summarize_tasks([*scored.values(), *(invalid_task(key[1]) for key in missing)])
        summary.update(task_count=len(expected), missing_tasks=[list(key) for key in missing], launcher_exit_codes=codes)
        (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary, indent=2))
        return 2 if summary["infrastructure_failure_count"] else 0
    except (OSError, ValueError) as exc:
        parser.exit(2, str(exc) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
