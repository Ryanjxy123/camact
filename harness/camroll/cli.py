from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
from .common import bootstrap, verify_source, write
from benchmark.paths import PROJECT_ROOT, validate_release


def main(argv=None):
    p = argparse.ArgumentParser(description='CamRoll Original memory + CamAct actions')
    p.add_argument('--config', type=Path, default=PROJECT_ROOT / 'configs/camroll.example.json')
    p.add_argument('--benchmark-root', help='Verified Benchmark snapshot')
    sub = p.add_subparsers(dest='command', required=True)
    sub.add_parser('config')
    sub.add_parser('verify-source')
    pf = sub.add_parser('preflight')
    pf.add_argument('--online', action='store_true')
    pf.add_argument('--archive', type=Path)
    pf.add_argument('--user')
    pf.add_argument('--roles', nargs='+', choices=('agent', 'simulator', 'judge', 'memory_vlm', 'embedding'))
    for name in ('memory-build', 'memory-check', 'memory-input'):
        q = sub.add_parser(name)
        g = q.add_mutually_exclusive_group(required=True)
        g.add_argument('--user')
        g.add_argument('--all-users', action='store_true')
        if name == 'memory-build':
            q.add_argument('--resume', action='store_true')
            q.add_argument('--rebuild', action='store_true')
            q.add_argument('--parallel-users', type=int, choices=(1, 5, 10), default=1)
        q.add_argument('--archive', type=Path)
    freeze = sub.add_parser('memory-freeze')
    freeze.add_argument('--directory', type=Path, required=True)
    run = sub.add_parser('run')
    g = run.add_mutually_exclusive_group(required=True)
    g.add_argument('--user', nargs='+')
    g.add_argument('--all-users', action='store_true')
    run.add_argument('--tasks', nargs='+')
    run.add_argument('--archive', type=Path, required=True)
    run.add_argument('--resume', action='store_true')
    run.add_argument('--dry-run', action='store_true')
    run.add_argument('--user-parallel', type=int, default=4)
    run.add_argument('--task-parallel', type=int, default=6)
    rep = sub.add_parser('report')
    rep.add_argument('--archive', type=Path, required=True)
    memory_rep = sub.add_parser('memory-report')
    memory_rep.add_argument('--archive', type=Path, required=True)
    worker = sub.add_parser('_task')
    for flag in ('user', 'task', 'memory', 'archive'):
        worker.add_argument('--' + flag, required=True)
    worker.add_argument('--memory-manifest-sha256')
    args = p.parse_args(argv)
    bootstrap()
    try:
        if args.benchmark_root:
            os.environ["CAMACT_BENCHMARK_ROOT"] = str(validate_release(args.benchmark_root))
        if getattr(args, 'archive', None) and args.command != '_task':
            from harness.native_harness.config import archive_path
            args.archive = archive_path(str(args.archive))
        if args.command == 'verify-source':
            value = verify_source()
        else:
            from .config import load, missing_credentials
            config = load(args.config, allow_incomplete=args.command in {'config', 'preflight', 'memory-input'})
            if args.command in {'memory-input', 'memory-build', 'memory-check', 'run', '_task'}:
                validate_release(config['formal']['benchmark_root'])
            if args.command == 'config':
                value = {k: v for k, v in config.items() if k != 'formal'}
            elif args.command == 'preflight':
                verify_source()
                if args.online:
                    if not args.archive:
                        raise ValueError('--online requires an independent --archive')
                    from .preflight import online
                    value = online(config, args.archive, args.user, args.roles)
                else:
                    value = {'ready': not missing_credentials(config), 'missing': missing_credentials(config),
                             'source_verified': True, 'paid_calls': 0}
            elif args.command in {'memory-input', 'memory-build', 'memory-check'}:
                from .memory import source_input, build, check, select
                users = [args.user] if args.user else sorted(p.name for p in (Path(config['formal']['benchmark_root']) / 'users').iterdir() if p.is_dir())
                if args.command == 'memory-build' and args.parallel_users > 1:
                    if args.rebuild:
                        raise ValueError('Use a single user for an explicit rebuild')
                    from .scheduling import memory_batch
                    archive = args.archive or Path(config['memory_root']).parent
                    value = memory_batch(args.config, users, archive, parallel=args.parallel_users, resume=args.resume)
                    print(json.dumps(value, ensure_ascii=False, indent=2))
                    return 2 if value['failed'] else 0
                value = {}
                for user in users:
                    if args.command == 'memory-input':
                        conversation, source = source_input(user, config['formal']['benchmark_root'])
                        value[user] = source
                        if args.archive:
                            write(args.archive / 'manifest' / user / 'conversation.json', conversation)
                            write(args.archive / 'manifest' / user / 'source.json', source)
                    elif args.command == 'memory-build':
                        import signal
                        from .checkpoints import request_pause
                        signal.signal(signal.SIGUSR1, request_pause)
                        from .config import require_credentials
                        from .preflight import require_protocol
                        require_credentials(config, ('memory_vlm', 'embedding'))
                        require_protocol(config, scope='memory')
                        from .archive import register
                        from harness.native_harness.config import archive_path
                        bank = archive_path(str(Path(config['memory_root']).parent))
                        register(bank, 'CamRoll frozen memory bank')
                        value[user] = str(build(config, user, rebuild=args.rebuild, resume=args.resume))
                    else:
                        d = select(config, user)
                        value[user] = check(d, config, user)
            elif args.command == 'memory-freeze':
                from .memory import freeze_existing
                value = str(freeze_existing(config, args.directory))
            elif args.command == 'run':
                from .runner import batch
                value = batch(args.config, args.archive, args.user, args.tasks, resume=args.resume, dry_run=args.dry_run,
                              user_parallel=args.user_parallel, task_parallel=args.task_parallel)
                if args.dry_run:
                    write(args.archive / 'manifest/dry_run.json', value)
            elif args.command == '_task':
                from .runner import task_run
                return task_run(args.config, args.user, args.task, args.memory, args.archive,
                                expected_memory_manifest_sha256=args.memory_manifest_sha256)
            elif args.command == 'memory-report':
                from .report import memory_report
                value = memory_report(config, args.archive)
            else:
                from .report import report
                value = report(args.archive)
        print(json.dumps(value, ensure_ascii=False, indent=2))
        return 2 if isinstance(value, dict) and value.get('ready') is False else 0
    except Exception as e:
        # Config/transport exceptions can contain secrets. Save only safe exception classes here.
        print(json.dumps({'status': 'BLOCKED', 'error_type': type(e).__name__,
                          'detail': str(e) if isinstance(e, (ValueError, FileNotFoundError)) else 'Inspect retained artifacts'}, ensure_ascii=False))
        return 2
