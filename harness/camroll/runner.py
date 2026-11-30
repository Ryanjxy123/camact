"""Reuse Baseline scheduling/normalization and formal evaluation in a dedicated process."""
from __future__ import annotations
import json
import os
from pathlib import Path
import sys
from .common import HERE, ROOT, bootstrap, read, write, sha, implementation_provenance, now


def task_run(config_path, user, task, memory, output, judge='env', expected_memory_manifest_sha256=None):
    import fcntl
    output = Path(output).resolve()
    path = output.parents[2] / 'locks' / (user + '-' + task + '.lock')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _task_run(config_path, user, task, memory, output, judge, expected_memory_manifest_sha256)


def _task_run(config_path, user, task, memory, output, judge='env', expected_memory_manifest_sha256=None):
    bootstrap()
    from harness.baseline import cli
    from .config import load, require_credentials
    from .memory import check, check_manifest_binding
    config = load(config_path)
    os.environ.setdefault('CAMROLL_PROVIDER_HEALTH_DIR', str(Path(output).parents[2] / 'manifest/provider_health'))
    require_credentials(config, ('agent', 'simulator', 'judge', 'memory_vlm', 'embedding'))
    manifest = (check(memory, config, user) if expected_memory_manifest_sha256 is None else
                check_manifest_binding(memory, config, user, expected_memory_manifest_sha256))
    cli.BENCHMARK_ROOT = Path(config['formal']['benchmark_root']).resolve()
    # All mutations are confined to this single-task launcher process.
    cli.OBSERVED_RUNNER = HERE / 'worker.py'
    original_normalize = cli._normalise_artifact
    from .evidence import install
    install()
    def normalize(*args, **kwargs):
        artifact, target = original_normalize(*args, **kwargs)
        artifact.method = 'camroll'
        artifact.diagnostics.update(harness='camroll', memory_build_id=manifest['build_id'],
                                    camroll_commit=manifest['camroll_commit'],
                                    memory_manifest_sha256=sha(Path(memory) / 'build_manifest.json'))
        artifact.write(target)
        artifact.write(Path(args[0]) / 'standard_run_artifact.json')
        return artifact, target
    cli._normalise_artifact = normalize
    original_result = cli._task_result
    def task_result(*args, **kwargs):
        result = original_result(*args, **kwargs)
        result['method'] = 'camroll'
        return result
    cli._task_result = task_result
    original_document = cli._run_document
    def run_document(*args, **kwargs):
        cfg, doc = original_document(*args, **kwargs)
        cfg['canonical_baseline'].update(prompt_history_tools_modified=True,
            adaptation='CamRoll memory tools + verified image ID conversion; canonical loop retained')
        cfg.update(harness='camroll', memory_build_id=manifest['build_id'], roles=config['roles'],
                   effective_budget=config['effective_budget'])
        doc.update(method='camroll', experiment_type='camroll_action', memory_build_id=manifest['build_id'])
        return cfg, doc
    cli._run_document = run_document
    original_execute = cli._execute_run
    def execute(*args, **kwargs):
        write(Path(output) / 'launcher_identity.json', process_identity(os.getpid()))
        results, summary = original_execute(*args, **kwargs)
        summary['method'] = 'camroll'
        return results, summary
    cli._execute_run = execute
    # Select the configured benchmark snapshot through the existing evaluator API.
    from harness.common import artifacts as artifacts_module
    from .evaluation import evaluate_artifacts as original_evaluate
    def evaluate(source, benchmark_root, **kwargs):
        return original_evaluate(source, cli.BENCHMARK_ROOT, **kwargs)
    artifacts_module.evaluate_artifacts = evaluate
    os.environ['CAMROLL_CONFIG'] = str(Path(config_path).resolve())
    os.environ['CAMROLL_MEMORY'] = str(Path(memory).resolve())
    args = cli.build_parser().parse_args(['run', '--config', config['camact_config'],
        '--benchmark-root', str(cli.BENCHMARK_ROOT), '--user-id', user, '--tasks', task, '--parallel', '1', '--judge', judge,
        '--task-retry-attempts', str(config['limits']['infrastructure_attempts']),
        '--run-dir', str(output), '--token-tracking', '--save-artifacts'])
    try:
        code = cli.cmd_run(args)
    finally:
        from .accounting import collect
        collect(output, Path(output) / 'token_usage/five_role_usage.json')
    from .completion import result_class
    classification = result_class(output, user=user, benchmark_root=cli.BENCHMARK_ROOT)
    write(Path(output) / 'task_completion.json', {'classification': classification, 'valid_completed': classification == 'scored'})
    return code if classification == 'scored' else 3


def recover_terminal(output, config, user, task):
    """Normalize a saved terminal Episode after a launcher died before indexing it."""
    from .evidence import install
    install()
    from evaluation.camact_eval.adapters import BaselineAdapter
    from benchmark.services.episode import episode_error
    from evaluation.camact_eval.evaluator import _submission
    candidates = []
    for submission in sorted(output.glob('runs/execution/trials/**/submission.json')):
        artifacts = BaselineAdapter(Path(config['formal']['benchmark_root'])).adapt(
            submission.parent, user_id=user, task=task)
        for artifact in artifacts:
            short_task = artifact.task.rsplit('/', 1)[-1] if artifact.task else artifact.task_id
            if (artifact.user_id == user and short_task == task
                    and artifact.trajectory_class in {'finished', 'agent_failure'}
                    and episode_error(_submission(artifact), artifact.final_state) is None):
                candidates.append(artifact)
    if not candidates:
        return None
    # The earliest valid terminal is authoritative; never rerun it.
    artifact = candidates[0]
    artifact.method = 'camroll'
    index = output / 'runs/execution/standard_run_artifacts.jsonl'
    index.parent.mkdir(parents=True, exist_ok=True)
    index.write_text(json.dumps(artifact.document_for_path(index), ensure_ascii=False) + '\n')
    return index


def inventory(config, users=None, tasks=None):
    root = Path(config['formal']['benchmark_root']) / 'tasks'
    users = users or sorted(p.name for p in root.iterdir() if p.is_dir())
    from .common import safe_id
    slots = []
    for user in users:
        safe_id(user)
        selected = tasks or sorted(p.parent.name for p in (root / user).glob('task_*/task.yaml'))
        if not selected:
            raise ValueError('No tasks for user ' + user)
        for task in selected:
            safe_id(task)
            if not (root / user / task / 'task.yaml').is_file():
                raise ValueError('Unknown task')
            task_root = root / user / task
            slots.append({'user_id': user, 'task': task, 'task_sha256': sha(task_root / 'task.yaml'),
                'benchmark_files_sha256': {str(p.relative_to(task_root)): sha(p)
                    for p in sorted(task_root.rglob('*')) if p.is_file()
                    and p.suffix in {'.json', '.yaml', '.yml', '.py', '.csv'}}})
    return slots


def batch(config_path, archive, users=None, tasks=None, *, resume=False, dry_run=False,
          user_parallel=4, task_parallel=6):
    import fcntl
    import subprocess
    from .config import load, require_credentials
    from .memory import select
    from .report import report
    config = load(config_path)
    if min(user_parallel, task_parallel) < 1:
        raise ValueError('Concurrency must be positive')
    bootstrap()
    from harness.native_harness.config import archive_path
    archive = archive_path(str(archive))
    slots = inventory(config, users, tasks)
    if dry_run:
        from .adapter import tool_manifest
        from services.task_definition import load_task
        for slot in slots:
            task = load_task(Path(config['formal']['benchmark_root']) / 'tasks' / slot['user_id'] / slot['task'])
            slot['tool_names'] = [t['function']['name'] for t in tool_manifest({t.name: t.model_dump(exclude={'name'}) for t in task.tools})]
            slot['task_type'] = task.task_type
        return {'harness': 'camroll', 'dry_run': True, 'slots': slots, 'total_tasks': len(slots),
                'limits': config['limits'], 'roles': config['roles']}
    os.environ.setdefault('CAMROLL_PROVIDER_HEALTH_DIR', str(archive / 'manifest/provider_health'))
    require_credentials(config)
    from .preflight import require_protocol
    require_protocol(config)
    memories = {user: str(select(config, user)) for user in sorted({slot['user_id'] for slot in slots})}
    plan = {'harness': 'camroll', 'slots': slots, 'memories': memories,
            'config': config['roles'], 'limits': config['limits'], 'effective_budget': config['effective_budget'],
            'camact_config_hash': sha(config['camact_config']),
            'provider_health': {'state_directory': os.environ['CAMROLL_PROVIDER_HEALTH_DIR'],
                                'failure_threshold': 6, 'cooldown_seconds': 60},
            'implementation': implementation_provenance(),
            'scheduling': {'user_parallel': user_parallel, 'task_parallel': task_parallel,
                           'total_task_limit': user_parallel * task_parallel},
            'memory_manifest_sha256': {u: sha(Path(p) / 'build_manifest.json') for u, p in memories.items()}}
    if archive.exists() and not resume:
        raise ValueError('Archive exists; choose a new archive or --resume')
    archive.mkdir(parents=True, exist_ok=True)
    from .archive import register
    register(archive, 'CamRoll Action benchmark')
    with (archive / '.scheduler.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = archive / 'manifest/plan.json'
        if path.exists() and read(path) != plan:
            raise ValueError('Resume plan/configuration differs')
        for slot in slots:
            output = archive / 'runs' / slot['user_id'] / slot['task']
            for filename in ('launcher_identity.json', 'worker_identity.json'):
                identity_path = output / filename
                identity = read(identity_path) if identity_path.is_file() else None
                if identity and process_identity(identity['pid']) == identity:
                    raise ValueError('Task process is live; inspect its existing handle before resuming')
        write(path, plan)
        write(archive / 'manifest/benchmark_scheduler_identity.json', process_identity(os.getpid()))
        def execute_slot(slot):
            output = archive / 'runs' / slot['user_id'] / slot['task']
            task_lock = archive / 'locks' / (slot['user_id'] + '-' + slot['task'] + '.lock')
            task_lock.parent.mkdir(parents=True, exist_ok=True)
            with task_lock.open('a') as active:
                fcntl.flock(active, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if output.exists():
                for filename in ('launcher_identity.json', 'worker_identity.json'):
                    identity = read(output / filename) if (output / filename).is_file() else None
                    if identity and process_identity(identity['pid']) == identity:
                        raise ValueError('Task process is live; resume after it terminates')
            if (output / 'result.json').is_file():
                from evaluation.camact_eval.schema import validate_evaluation_result_document
                doc = read(output / 'result.json')
                validate_evaluation_result_document(doc)
                rows = doc['evaluations']
                spec = read(Path(config['formal']['benchmark_root']) / 'tasks' / slot['user_id'] / slot['task'] / 'task_spec.json')
                if len(rows) != 1 or rows[0]['user_id'] != slot['user_id'] or rows[0]['task_id'] != spec['task_id'] or rows[0]['method'] != 'camroll':
                    raise ValueError('Resume result identity mismatch')
                from .completion import result_class
                classification = result_class(output, user=slot['user_id'], task_id=spec['task_id'],
                                              benchmark_root=config['formal']['benchmark_root'])
                if classification == 'scored':
                    return  # Includes low scores and normal Agent failures.
            if output.exists():
                # Never rerun an Agent whose terminal Episode was saved before scoring stopped.
                index = output / 'runs/execution/standard_run_artifacts.jsonl'
                if not index.is_file():
                    recovered = recover_terminal(output, config, slot['user_id'], slot['task'])
                    if recovered:
                        index = recovered
                from .completion import terminal_artifacts, require_completed
                if index.is_file() and terminal_artifacts(index, config['formal']['benchmark_root']):
                    if (output / 'result.json').is_file():
                        from uuid import uuid4
                        import shutil
                        retained_score = output / 'scoring_attempts' / uuid4().hex
                        retained_score.mkdir(parents=True)
                        shutil.copy2(output / 'result.json', retained_score / 'result.json')
                    rescore(config, output, index)
                    require_completed(output, user=slot['user_id'], benchmark_root=config['formal']['benchmark_root'])
                    return
                # Re-execution is permitted only after proving the owned worker is gone.
                identity = read(output / 'worker_identity.json') if (output / 'worker_identity.json').is_file() else None
                if identity and process_identity(identity['pid']) == identity:
                    raise ValueError('Task worker is still live; resume after it terminates')
                from uuid import uuid4
                retained = archive / 'interrupted' / slot['user_id'] / (slot['task'] + '-' + uuid4().hex)
                retained.parent.mkdir(parents=True, exist_ok=True)
                output.rename(retained)
            command = [sys.executable, '-B', '-m', 'harness.camroll', '--config', str(config_path),
                       '_task', '--user', slot['user_id'], '--task', slot['task'],
                       '--memory', memories[slot['user_id']], '--archive', str(output),
                       '--memory-manifest-sha256', plan['memory_manifest_sha256'][slot['user_id']]]
            log = archive / 'runs/task_launchers' / slot['user_id'] / (slot['task'] + '.log')
            log.parent.mkdir(parents=True, exist_ok=True)
            with log.open('a') as handle:
                completed = subprocess.run(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT)
            if not (output / 'result.json').is_file():
                raise RuntimeError('Task/evaluation failed; raw run retained, exit=' + str(completed.returncode))
            from .completion import require_completed
            require_completed(output, user=slot['user_id'], benchmark_root=config['formal']['benchmark_root'])
        from .scheduling import rolling_tasks, append
        active, completed_count, failed_count = {}, 0, 0
        def event(row):
            nonlocal completed_count, failed_count
            user = row['user_id']
            if row['event'] == 'user_started':
                active[user] = 0
            elif row['event'] == 'task_started':
                active[user] += 1
            elif row['event'] in {'task_finished', 'task_failed'}:
                active[user] -= 1
                completed_count += row['event'] == 'task_finished'
                failed_count += row['event'] == 'task_failed'
            elif row['event'] == 'user_finished':
                del active[user]
            append(archive / 'runs/benchmark_scheduler.jsonl', row)
            write(archive / 'manifest/benchmark_scheduler_state.json',
                  {'active_users': active, 'completed_tasks': completed_count, 'failed_tasks': failed_count,
                   'planned_tasks': len(slots), 'updated_at': now()})
        failures = rolling_tasks(slots, execute_slot, user_parallel=user_parallel,
                                 task_parallel=task_parallel, event=event, failure_threshold=3)
        write(archive / 'manifest/benchmark_scheduler_failures.json', failures)
        result = report(archive)
        if failures:
            raise RuntimeError('Task/evaluation infrastructure failures retained; resume this same archive')
        return result


def rescore(config, output, index):
    from .evaluation import evaluate_artifacts
    from harness.common.roles import role_provider
    role = role_provider(config['roles']['judge'], role='judge', protocol='openai-chat')
    result = evaluate_artifacts(index, Path(config['formal']['benchmark_root']), judge_role=role, judge_mode='env', output=output / 'result.json',
                evaluation_python=config['formal'].get('evaluation', {}).get('python'))
    from harness.common.usage.report import safe_report
    safe_report([output], output / 'token_usage')
    from .accounting import collect
    collect(output, output / 'token_usage/five_role_usage.json')
    return result


def process_identity(pid):
    try:
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        if fields[0] == 'Z':
            return None
        return {'pid': int(pid), 'start_ticks': int(fields[19]),
                'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip()}
    except (OSError, ValueError, IndexError):
        return None
