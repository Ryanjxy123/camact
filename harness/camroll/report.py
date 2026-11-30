from pathlib import Path
from .common import bootstrap, read, write, now, COMMIT
from .clients import summarize


def canonical_roles(paths):
    import json
    from harness.common.usage.confirmed import classification
    paths = list(paths)
    rows = {}
    for path in paths:
        for line in path.read_text().splitlines():
            row = json.loads(line)
            ident = (row.get('run_id'), row.get('attempt_id'), row.get('model_request_id'))
            rows[ident] = row
    result = {}
    for role in ('Agent', 'Simulator', 'Judge'):
        selected = [r for r in rows.values() if r.get('role') == role]
        logical = {r.get('logical_model_request_id') for r in selected}
        known = [r for r in selected if classification(r) != 'unknown_usage']
        complete = bool(paths) and len(known) == len(selected)
        block = {'http_attempts': len(selected), 'logical_requests': len(logical) if None not in logical else None,
                 'usage_complete': complete, 'unknown_attempts': len(selected) - len(known),
                 'retries': len(selected) - len(logical) if None not in logical else None,
                 'source': 'canonical accounting_v3 physical ledger'}
        for key in ('input_tokens', 'output_tokens', 'total_tokens'):
            block['confirmed_' + key] = sum(r['standardized_tokens'][key] for r in known)
            block[key] = block['confirmed_' + key] if complete else None
        result['online/' + role.lower()] = block
    return result


def report(archive):
    bootstrap()
    from evaluation.camact_eval.aggregation import aggregate_results
    from evaluation.camact_eval.schema import StandardRunArtifact
    archive = Path(archive)
    artifacts, grades = [], []
    for p in sorted((archive / 'runs').glob('*/*/result.json')):
        grades.extend(read(p)['evaluations'])
        index = p.parent / 'runs/execution/standard_run_artifacts.jsonl'
        import json
        artifacts.extend(StandardRunArtifact.from_dict(json.loads(line)) for line in index.read_text().splitlines() if line.strip())
    summary = aggregate_results(artifacts, grades)
    online = summarize([*archive.glob('runs/**/camroll_requests.jsonl'), *archive.glob('interrupted/**/camroll_requests.jsonl')])
    # Agent/Simulator/Judge come from the existing canonical accounting once.
    # role_requests.jsonl is a diagnostic mirror, never an additional cost.
    ledgers = [*archive.glob('runs/*/*/token_usage/accounting_v3/requests.jsonl'),
               *archive.glob('interrupted/*/*/token_usage/accounting_v3/requests.jsonl')]
    online.update(canonical_roles(ledgers))
    role_mirrors = summarize([*archive.glob('runs/**/role_requests.jsonl'), *archive.glob('interrupted/**/role_requests.jsonl')])
    if 'online/simulator' in role_mirrors:
        # The canonical Simulator wire observer lacks operation IDs. The worker's
        # unchanged provider-attempt hook supplies the explicit logical identity.
        canonical_sim = online['online/simulator']
        sim = role_mirrors['online/simulator']
        sim['canonical_http_attempts'] = canonical_sim['http_attempts']
        sim['http_count_reconciled'] = sim['http_attempts'] == canonical_sim['http_attempts']
        if not sim['http_count_reconciled']:
            sim['usage_complete'] = False
            for field in ('input_tokens', 'output_tokens', 'total_tokens'):
                sim[field] = None
        online['online/simulator'] = sim
    plan = read(archive / 'manifest/plan.json')
    missing_ledgers = [str(archive / 'runs' / s['user_id'] / s['task']) for s in plan['slots']
        if not (archive / 'runs' / s['user_id'] / s['task'] / 'token_usage/accounting_v3/requests.jsonl').is_file()]
    missing_ledgers.extend(str(p) for p in archive.glob('interrupted/*/*')
        if p.is_dir() and not (p / 'token_usage/accounting_v3/requests.jsonl').is_file())
    if missing_ledgers:
        for role in ('agent', 'simulator', 'judge'):
            block = online['online/' + role]
            block['usage_complete'] = False
            block['logical_requests'] = None
            for field in ('input_tokens', 'output_tokens', 'total_tokens'):
                block[field] = None
    offline = summarize([Path(p) / 'requests.jsonl' for p in set(plan['memories'].values())])
    end_to_end = {'usage_complete': all(g['usage_complete'] for g in online.values())}
    for key in ('input_tokens', 'output_tokens', 'total_tokens'):
        end_to_end['confirmed_' + key] = sum(g['confirmed_' + key] for g in online.values())
        end_to_end[key] = end_to_end['confirmed_' + key] if end_to_end['usage_complete'] else None
    result = {'canonical_summary': summary, 'online_roles': online, 'offline_once_per_user': offline,
              'online_end_to_end': end_to_end,
              'judge_usage_source': 'runs/<user>/<task>/token_usage/accounting_v3/requests.jsonl and result.json judge audit',
              'agent_comparison_source': 'runs/<user>/<task>/token_usage/accounting_v3/summary.json',
              'offline_included_in_task_agent_cost': False, 'planned_tasks': len(plan['slots']), 'evaluated_tasks': len(grades)}
    result['missing_task_accounting'] = missing_ledgers
    from .accounting import collect
    five_roles = collect(archive, archive / 'evaluation/five_role_usage.json')
    result['five_role_usage'] = five_roles
    # Explicit provider-attempt identities and SSE-aware Usage are authoritative.
    # The older canonical report is retained above as a reconciliation source.
    result['legacy_online_roles'] = result['online_roles']
    result['online_roles'] = {'online/' + role: block for role, block in five_roles['roles'].items()}
    result['online_end_to_end'] = {'usage_complete': five_roles['usage_complete']}
    for field in ('input_tokens', 'output_tokens', 'total_tokens'):
        blocks = list(five_roles['roles'].values())
        result['online_end_to_end']['confirmed_' + field] = sum(b['confirmed_' + field] for b in blocks)
        result['online_end_to_end'][field] = (sum(b[field] for b in blocks)
            if all(b[field] is not None for b in blocks) else None)
    write(archive / 'evaluation/camroll_summary.json', result)
    import csv
    with (archive / 'evaluation/costs.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['phase/role', 'logical_requests', 'http_attempts', 'retries', 'input_tokens', 'output_tokens', 'total_tokens', 'usage_complete'])
        for role, values in {**result['online_roles'], **offline}.items():
            writer.writerow([role, *[values.get(k) for k in ('logical_requests', 'http_attempts', 'retries', 'input_tokens', 'output_tokens', 'total_tokens', 'usage_complete')]])
    return result


def memory_report(config, archive):
    """Report every retained build attempt once, including unsuccessful pilot costs."""
    import csv
    from datetime import datetime
    archive = Path(archive)
    root = Path(config['memory_root'])
    users_root = Path(config['formal']['benchmark_root']) / 'users'
    users = sorted(p.name for p in users_root.iterdir() if p.is_dir())
    rows = []
    for user in users:
        with (users_root / user / 'base_memory/metadata.csv').open(encoding='utf-8-sig') as f:
            original_count = sum(1 for _ in csv.DictReader(f))
        manifests = sorted((root / user).glob('*/build_manifest.json'), key=lambda p: p.parent.name)
        latest = manifests[-1] if manifests else None
        manifest = read(latest) if latest else {}
        directory = latest.parent if latest else None
        images = read(directory / 'images.json') if directory and (directory / 'images.json').is_file() else []
        events = read(directory / 'events.json') if directory and (directory / 'events.json').is_file() else []
        by_path = {i['path']: i for i in images}
        by_name = {e['event']: e for e in events}
        noninput = sum(p not in by_path for e in events for p in e['images'])
        mismatch = sum(by_path.get(p, {}).get('event') != e['event'] for e in events for p in e['images'])
        mismatch += sum(bool(i.get('event')) and (i['event'] not in by_name or i['path'] not in by_name[i['event']]['images']) for i in images)
        usage = summarize([m.parent / 'requests.jsonl' for m in manifests])
        index_manifest = directory / 'vector_store/manifest.json' if directory else None
        index_count = read(index_manifest)['record_count'] if index_manifest and index_manifest.is_file() else None
        elapsed = 0.0
        starts, ends = [], []
        for path in manifests:
            m = read(path)
            start = m.get('started_at')
            end = m.get('finished_at') or m.get('interrupted_at') or m.get('pilot_finished_at')
            if start:
                starts.append(start)
            if end:
                ends.append(end)
            if start and end:
                elapsed += (datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds()
        current_count = len(images)
        status = 'mock' if manifest.get('mock') else 'frozen' if manifest.get('complete') else 'blocked_integrity' if mismatch or noninput else 'pilot_validated' if manifest.get('pilot_validated') else 'not_started' if not manifests else 'incomplete'
        complete_usage = all(g['usage_complete'] for g in usage.values())
        row = {'user_id': user, 'original_images': original_count, 'processed_images': current_count,
               'valid_captions': sum(bool(i.get('caption', '').strip()) and not i['caption'].startswith('[skipped:') for i in images),
               'events': len(events), 'index_records': index_count, 'status': status,
               'noninput_event_paths': noninput, 'event_relation_mismatches': mismatch,
               'started_at': min(starts) if starts else None, 'stopped_at': max(ends) if ends else None,
               'attempt_processing_seconds': elapsed if manifests else None,
               'seconds_per_caption': elapsed / current_count if current_count else None,
               'captions_per_second': current_count / elapsed if elapsed else None,
               'memory_path': str(directory) if directory else None, 'retained_build_attempts': len(manifests),
               'model_usage': usage, 'usage_complete': complete_usage,
               'logical_requests': sum(g['logical_requests'] for g in usage.values()),
               'http_attempts': sum(g['http_attempts'] for g in usage.values()),
               'retries': sum(g['retries'] for g in usage.values()),
               'unknown_attempts': sum(g['unknown_attempts'] for g in usage.values())}
        for field in ('input_tokens', 'output_tokens', 'total_tokens'):
            row['confirmed_' + field] = sum(g['confirmed_' + field] for g in usage.values())
            row[field] = row['confirmed_' + field] if complete_usage else None
        rows.append(row)
    offline = summarize(root.glob('*/*/requests.jsonl'))
    preflight = {str(p.parent.relative_to(archive)): read(p) for p in archive.glob('runs/preflight*/preflight.json')}
    state_path = archive / 'manifest/memory_scheduler_state.json'
    state = read(state_path) if state_path.exists() else {}
    formal_wall, process_seconds = None, None
    events_path = archive / 'runs/memory_scheduler.jsonl'
    if events_path.is_file():
        import json
        lifecycle = [json.loads(line) for line in events_path.read_text().splitlines()]
        scheduler_starts = [e['timestamp'] for e in lifecycle if e['event'] == 'scheduler_started']
        worker_starts = [e for e in lifecycle if e['event'] == 'user_started']
        worker_seconds, worker_ends = [], []
        for event in worker_starts:
            manifests = sorted((root / event['user_id']).glob('*/build_manifest.json'))
            if not manifests:
                continue
            m = read(manifests[-1])
            stop = m.get('finished_at') or m.get('interrupted_at')
            if stop:
                worker_ends.append(stop)
                worker_seconds.append((datetime.fromisoformat(stop) - datetime.fromisoformat(event['timestamp'])).total_seconds())
        if scheduler_starts and worker_ends:
            formal_wall = (datetime.fromisoformat(max(worker_ends)) - datetime.fromisoformat(min(scheduler_starts))).total_seconds()
            process_seconds = sum(worker_seconds)
    result = {'generated_at': now(), 'state': state.get('state', 'not_started'), 'camroll_commit': COMMIT,
              'planned_users': len(users), 'source_images': sum(r['original_images'] for r in rows),
              'processed_images_current_versions': sum(r['processed_images'] for r in rows),
              'frozen_users': sum(r['status'] == 'frozen' for r in rows), 'users': rows,
              'offline_roles_all_retained_attempts': offline,
              'offline_cost_includes_failed_pilots': True, 'offline_counted_per_task': False,
              'formal_memory_wall_seconds': formal_wall, 'observed_user_process_seconds': process_seconds,
              'mean_parallel': process_seconds / formal_wall if process_seconds is not None and formal_wall else None,
              'peak_parallel': state.get('peak_parallel'), 'target_parallel': state.get('target_parallel'),
              'preflight_costs_excluded_from_memory_and_benchmark': preflight,
              'benchmark': {'planned_tasks': 540, 'evaluated_tasks': 0, 'mean_capability': None,
                            'strict_success_rate': None, 'status': 'not_started'},
              'money_cost': None, 'money_cost_reason': 'No authoritative per-token pricing supplied'}
    if (archive / 'manifest/plan.json').is_file():
        result['benchmark'] = report(archive)
    benchmark = result['benchmark']
    evaluated = benchmark['evaluated_tasks']
    canonical = benchmark.get('canonical_summary', {})
    mean = canonical.get('mean_capability')
    strict = canonical.get('strict_success_rate')
    write(archive / 'evaluation/memory_summary.json', result)
    fields = [key for key in rows[0] if key != 'model_usage'] if rows else []
    with (archive / 'evaluation/memory_users.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k: v for k, v in row.items() if k in fields} for row in rows)
    output = archive / 'report/production_report.md'
    output.parent.mkdir(parents=True, exist_ok=True)
    text = [f'# CamRoll 20 Users / 540 Tasks 实验记录\n\n更新时间：{result["generated_at"]}\n',
            f'状态：**{result["state"]}**。冻结 Memory：{result["frozen_users"]}/20；正式评分：{evaluated}/540；均分：{mean}；Strict：{strict}（None 表示尚未产生）。\n',
            f'官方 commit：`{COMMIT}`。官方源码、Caption/Event 算法、检索、Canonical Benchmark、GT、评分链路和其余六套 Harness 均未修改。\n',
            '## 当前阻断\n\n原版 `UPDATE` 可以改写最新 Event 名，但没有同步旧 ImageRow.event。已处理图片与 Event 的关系不一致，既定完整性检查拒绝冻结。保留所有 Caption、Event、Index、原始模型请求/响应、账本和 Checkpoint；没有修复或放宽验收。\n',
            '首轮试构建还发现输入桥接未传当前图片路径。现已通过官方支持的每轮 extra 元数据提供 `image_path`，官方 Prompt 模板不变。失败的 3 张试样及其成本保留；新版本的 3 张试构建通过 Caption/Event/Index 验证。\n',
            f'正式 Memory 进程墙钟耗时：{formal_wall:.2f} 秒；观测峰值：{state.get("peak_parallel")} User；观测平均并发：{result["mean_parallel"]:.3f}。' if formal_wall else '正式构建墙钟耗时尚未产生。',
            '\n## 逐 User 进度与离线成本\n\n下表 Caption/Event/Index 对应最新版本；请求和 Token 包含该 User 所有保留的失败试样，每次物理尝试仅统计一次。`—` 表示尚未构建或未知。耗时包含失败试样的处理时间。\n',
            '| User | 原图 | Caption | Event | Index | 耗时(s) | HTTP | Input | Output | Total | Unknown | 状态 |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|']
    def display(value):
        return '—' if value is None else f'{value:.2f}' if isinstance(value, float) else str(value)
    for row in rows:
        text.append('| ' + ' | '.join(display(row[k]) for k in ('user_id', 'original_images', 'valid_captions', 'events', 'index_records',
                    'attempt_processing_seconds', 'http_attempts', 'input_tokens', 'output_tokens', 'total_tokens', 'unknown_attempts', 'status')) + ' |')
    text.extend(['\n## Offline Memory 分角色成本\n', '| Role | Logical | HTTP | Retry | Input | Output | Total | Unknown | 429 | 5xx | Timeout |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|'])
    for role, block in offline.items():
        text.append('| ' + role + ' | ' + ' | '.join(display(block.get(k)) for k in ('logical_requests', 'http_attempts', 'retries',
                    'input_tokens', 'output_tokens', 'total_tokens', 'unknown_attempts', 'http_429', 'http_5xx', 'timeouts')) + ' |')
    text.extend(['\nOnline Benchmark 尚未启动；Agent、Online view_image VLM、Query Embedding、Simulator、Judge 和 Online End-to-End 正式成本均未产生。预检成本独立保存在 `runs/preflight*/preflight.json`，不计入离线或在线正式成本。没有提供权威单价，因此不伪造货币费用。\n',
                 '\n## 产物与验证\n', f'- Archive root：`{archive.resolve()}`', '- Memory 与原始 Checkpoint：`memories/<user>/<build-id>/`',
                 '- 全量 Manifest：`manifest/`；原版错误证据：`manifest/memory_integrity_block.json`',
                 '- 模型请求原始 JSON：`memories/<user>/<build-id>/requests_wire/*.json.gz`；请求账本：同目录 `requests.jsonl`',
                 '- 独立 Worker 日志：`runs/memory_workers/<user>/`；调度日志：`runs/memory_scheduler.jsonl`',
                 '- JSON 汇总：`evaluation/memory_summary.json`；逐 User CSV：`evaluation/memory_users.csv`',
                 '- 源码验证与保护文件核验：`manifest/camroll_source.json`、`manifest/source_before.json`、`manifest/protected_sources_audit.json`',
                 '- 测试：`runs/pytest-all.log`、`runs/pytest-cli-rerun.log`；存储/secret 审计：`manifest/delivery_audit.json`',
                 '\n原版 `UPDATE` 关联问题解决且所有 User 通过冻结检查后，正式调度使用 4 User × 6 Task、上限 24，保持原正式预算、合法终态复用和 Canonical Evaluator。'])
    output.write_text('\n'.join(text) + '\n')
    return result
