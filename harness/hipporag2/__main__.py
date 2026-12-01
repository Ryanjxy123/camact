"""Run or check a frozen HippoRAG2 MM-RAG configuration."""
import argparse
import json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--benchmark-root', help='Verified Benchmark snapshot')
    commands = parser.add_subparsers(dest='command', required=True)
    check = commands.add_parser('index-check')
    check.add_argument('--user', required=True)
    task = commands.add_parser('task')
    task.add_argument('--user', required=True)
    task.add_argument('--task', required=True)
    task.add_argument('--output', required=True)
    args = parser.parse_args()
    if args.command == 'task':
        from .runner import task_run
        return task_run(args.config, args.user, args.task, args.output, args.benchmark_root)
    from benchmark.paths import validate_release
    from harness.camroll.common import safe_id
    from .config import frozen_index_config, load
    from .frozen import check_index
    from .upstream import verify
    verify()
    config = load(args.config, credentials=False, benchmark_root=args.benchmark_root)
    validate_release(config['formal']['benchmark_root'])
    manifest = check_index(frozen_index_config(config), safe_id(args.user))
    print(json.dumps({'user_id': manifest['user_id'], 'complete': manifest['complete'],
                      'official_commit': manifest['official_commit']}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
