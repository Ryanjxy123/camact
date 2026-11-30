"""Five-role physical accounting from exact provider Usage, including failed SSE."""
import json
from pathlib import Path

from .common import write
from .responses import usage

ROLES = {'agent': 'agent', 'simulator': 'simulator', 'judge': 'judge',
         'online_view_image_vlm': 'online_vlm', 'online_query_embedding': 'embedding'}


def collect(root, output=None):
    root = Path(root)
    attempts, logicals = {}, set()
    sources = []
    for name in ('role_requests.jsonl', 'camroll_requests.jsonl', 'judge_requests.jsonl'):
        for path in sorted(root.rglob(name)):
            if 'scoring_attempts' in path.parts:
                continue
            sources.append(str(path))
            for line in path.read_text().splitlines():
                row = json.loads(line)
                role = ROLES.get(row.get('model_role'))
                if not role:
                    continue
                if row.get('logical_request_id'):
                    logicals.add((role, row['logical_request_id']))
                if row.get('http_attempt_id'):
                    attempts[(role, row['http_attempt_id'])] = {**row, 'source_ledger': str(path)}
    expected = {role: set() for role in ROLES.values()}
    for path in root.rglob('provider_attempts.jsonl'):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            role = 'simulator' if row.get('component') == 'simulator_model' else 'agent'
            expected[role].add((row['request_id'], row['attempt_index']))
    recovered_wire = []
    known_judge_wire = {r.get('source_wire_request_id') for (role, _), r in attempts.items() if role == 'judge'}
    for path in root.rglob('judge_wire.jsonl'):
        captures = {}
        for line in path.read_text().splitlines():
            row = json.loads(line)
            expected['judge'].add(row['request_id'])
            captures[row['request_id']] = row
        for ident, row in captures.items():
            if ident in known_judge_wire:
                continue
            known_judge_wire.add(ident)
            key = 'wire:' + str(path) + ':' + ident
            attempts[('judge', key)] = {'model_role': 'judge', 'http_attempt_id': key,
                'logical_request_id': None, 'status': 'interrupted',
                'http_status': row.get('http_status'), 'source_wire': str(path),
                'source_wire_request_id': ident, **usage(row.get('response_body', ''))}
            recovered_wire.append({'role': 'judge', 'source_wire': str(path), 'request_id': ident})
    groups, unknown, gaps = {}, [], []
    for role in ROLES.values():
        rows = [r for (r_role, _), r in attempts.items() if r_role == role]
        reconciled = not expected[role] or len(expected[role]) == len(rows)
        group = {'logical_requests': sum(r_role == role for r_role, _ in logicals),
                 'http_attempts': len(rows), 'not_called': not rows,
                 'expected_http_attempts': len(expected[role]) if expected[role] else len(rows),
                 'request_count_reconciled': reconciled,
                 'unknown_attempts': sum(r.get('usage_completeness') != 'complete' for r in rows),
                 'failed_attempts': sum(r.get('status') not in ('success', 'succeeded') for r in rows),
                 'usage_complete': reconciled and all(r.get('usage_completeness') == 'complete' for r in rows)}
        group['confirmed_logical_requests'] = group['logical_requests']
        group['unknown_logical_attempts'] = sum(not r.get('logical_request_id') for r in rows)
        group['confirmed_retries'] = sum(max(0, sum(r.get('logical_request_id') == logical for r in rows) - 1)
                                         for r_role, logical in logicals if r_role == role)
        group['retries'] = group['confirmed_retries'] if not group['unknown_logical_attempts'] and reconciled else None
        if group['unknown_logical_attempts']:
            group['logical_requests'] = None
        for field in ('input_tokens', 'output_tokens', 'total_tokens'):
            known = [r[field] for r in rows if type(r.get(field)) is int]
            group['confirmed_' + field] = sum(known)
            group[field] = sum(known) if reconciled and len(known) == len(rows) else None
        if not reconciled:
            gaps.append({'role': role, 'expected': len(expected[role]), 'recorded': len(rows)})
        groups[role] = group
        unknown.extend({'role': role, **r} for r in rows if r.get('usage_completeness') != 'complete')
    result = {'schema_version': 'camroll.five_role_usage.v1', 'source_ledgers': sources,
              'roles': groups, 'physical_requests': len(attempts), 'usage_complete': not unknown and not gaps,
              'request_count_gaps': gaps,
              'attempts_recovered_from_wire': recovered_wire,
              'unknown_usage_requests': unknown, 'policy': 'provider-reported fields only; physical retries counted once; no estimates'}
    if output:
        write(output, result)
    return result
