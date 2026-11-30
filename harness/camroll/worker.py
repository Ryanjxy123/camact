"""Dedicated task process: reuse the canonical loop with external memory bindings."""
from __future__ import annotations
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys

if __package__ in {None, ''}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from harness.camroll.common import bootstrap, read, write
bootstrap()


def main(argv=None):
    from harness.camroll.config import load
    from harness.camroll.memory import check
    from harness.camroll.clients import make_clients, Ledger, usage_from_payload
    from harness.camroll.adapter import ImageMapping, MemoryTools, runtime_class
    from benchmark_runner import run_model, mllm_adapter as provider
    from benchmark_runner import run_task
    from harness.baseline.visual_wire import capture_json_http
    from harness.common.usage import integration
    from harness.common.usage.integration import task_scope
    argv = list(sys.argv[1:] if argv is None else argv)
    def arg(flag):
        return argv[argv.index(flag) + 1]
    config = load(os.environ['CAMROLL_CONFIG'])
    run_task.ROOT = Path(config['formal']['benchmark_root']).resolve()
    memory = Path(os.environ['CAMROLL_MEMORY'])
    user_id, task_id, session = arg('--user-id'), arg('--task'), Path(arg('--session-dir'))
    manifest = check(memory, config, user_id)
    if os.environ.get('CAMACT_TOKEN_RUN_ID'):
        from harness.camroll.runner import process_identity
        write(Path(os.environ['CAMACT_TOKEN_RUN_ID']) / 'worker_identity.json', process_identity(os.getpid()))
    vlm, embedding = make_clients(config, session / 'camroll_requests.jsonl', phase='online',
                     user_id=user_id, task_id=task_id, session_id=str(session),
                     experiment_id=os.environ.get('CAMACT_TOKEN_RUN_ID', str(session)))
    memory_tools = MemoryTools(memory, vlm, embedding)
    run_model.RuntimeEnvironment = runtime_class(run_model.RuntimeEnvironment, memory_tools,
                ImageMapping(read(memory / 'image_mapping.json'), user_id), manifest)
    original_prompt = run_model.system_prompt
    def system_prompt(*args, **kwargs):
        text = original_prompt(*args, **kwargs)
        text += ('\n\nCamRoll memory tools return img_… identifiers. For business image fields and finish evidence, '
                 'use the IDs you selected; the adapter verifies and converts them to original filenames. '
                 'view_image sends photos to the configured CamRoll VLM and returns its text analysis. '
                 'Complete the requested business operations through the listed Task tools.')
        write(session / 'agent_system_prompt.json', {'system_prompt': text})
        return text
    run_model.system_prompt = system_prompt
    from harness.camroll.provider import json_request
    from harness.camroll.finalize import execution_only
    # Execution persists a validated terminal snapshot. Only the external
    # canonical evaluator performs scoring and invokes the configured Judge.
    run_model.finalize = execution_only
    original_request = json_request
    original_record = provider._record_provider_attempt
    secrets = [os.environ.get(v.get('api_key_env', ''), '') for v in config['roles'].values()]
    ledger = Ledger(session / 'role_requests.jsonl', {'phase': 'online', 'user_id': user_id,
                    'task_id': task_id, 'session_id': str(session), 'attempt_id': str(session),
                    'experiment_id': os.environ.get('CAMACT_TOKEN_RUN_ID', str(session))}, secrets)
    seen, request_files = set(), {}
    def started(cfg, event, request_body):
        rid, idx = event['request_id'], event['attempt_index']
        role = 'simulator' if event['component'] == 'simulator_model' else 'agent'
        identity = {'logical_request_id': rid, 'model_role': role, 'model_name': cfg.model}
        if rid not in seen:
            seen.add(rid)
            ledger.append({**identity, 'event': 'logical_started', 'timestamp': event['started_at']})
        request_files[(rid, idx)] = ledger.raw(rid + '-' + str(idx), 'request', request_body)
        ledger.append({**identity, **usage_from_payload(b''), 'event': 'http_attempt',
            'http_attempt_id': rid + ':' + str(idx), 'retry_of': rid + ':' + str(idx - 1) if idx > 1 else None,
            'timestamp': event['started_at'], 'status': 'in_flight',
            'request_body_file': request_files[(rid, idx)]})
    def record(cfg, event, request_body, response_body):
        original_record(cfg, event, request_body, response_body)
        rid = event['request_id']
        role = 'simulator' if event['component'] == 'simulator_model' else 'agent'
        identity = {'logical_request_id': rid, 'model_role': role, 'model_name': cfg.model}
        if rid not in seen:
            seen.add(rid)
            ledger.append({**identity, 'event': 'logical_started', 'timestamp': event['started_at']})
        idx = event['attempt_index']
        attempt_id = rid + '-' + str(idx)
        ledger.append({**identity, **usage_from_payload(response_body), 'event': 'http_attempt',
                       'http_attempt_id': rid + ':' + str(idx), 'retry_of': rid + ':' + str(idx - 1) if idx > 1 else None,
                       'timestamp': event['started_at'], 'latency_seconds': event['latency_seconds'],
                       'completed_at': event['ended_at'],
                       'request_body_file': request_files.pop((rid, idx), None) or ledger.raw(attempt_id, 'request', request_body),
                       'response_body_file': ledger.raw(attempt_id, 'response', response_body),
                       'status': event['status'], 'http_status': event['http_status'],
                       'provider_request_id': event.get('upstream_request_id'), 'error': event.get('exception_type')})
    provider._record_provider_attempt = record
    def observed_request(url, body, headers, cfg, **kwargs):
        component = kwargs.get('component', 'agent_model')
        if component == 'agent_model':
            body = {**body, **config['roles']['agent'].get('parameters', {})}
        filename = 'simulator_provider_wire.jsonl' if component == 'simulator_model' else 'visual_wire.jsonl'
        with capture_json_http(session / filename, url, cfg.api_key, component=component):
            return original_request(url, body, headers, cfg, attempt_observer=started, **kwargs)
    provider._json_request = observed_request
    @contextmanager
    def camroll_scope(args, session_dir):
        with task_scope(session_dir, True, run_id=os.environ.get('CAMACT_TOKEN_RUN_ID', str(session)),
                        harness_id='camroll', user_id=user_id, task_id=task_id,
                        provider=args.provider, model_id=args.model, secrets=secrets) as collector:
            yield collector
        from harness.common.usage.report import safe_report
        safe_report([session_dir / 'token_usage'], session_dir / 'token_usage')
    integration.baseline_scope = camroll_scope
    previous = sys.argv
    try:
        sys.argv = [str(Path(run_model.__file__)), *argv]
        return run_model.main()
    finally:
        sys.argv = previous
        memory_tools.close()


if __name__ == '__main__':
    raise SystemExit(main())
