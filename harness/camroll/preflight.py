from pathlib import Path
from .common import bootstrap, write, now, fingerprint, read, COMMIT
from .config import require_credentials


def online(config, archive, user=None, roles=None):
    """Explicit small paid protocol probes; never run implicitly on missing keys."""
    bootstrap()
    all_roles = ('agent', 'simulator', 'judge', 'memory_vlm', 'embedding')
    selected = tuple(roles or all_roles)
    if not set(selected) <= set(all_roles):
        raise ValueError('Unknown preflight role')
    require_credentials(config, selected)
    from harness.native_harness.config import archive_path
    from benchmark_runner.mllm_adapter import ProviderConfig, create_adapter, complete_text
    from PIL import Image
    from .clients import make_clients, summarize
    archive = archive_path(str(archive))
    archive.mkdir(parents=True, exist_ok=False)
    from .archive import register
    register(archive, 'CamRoll model protocol preflight')
    picture = archive / 'probe.jpg'
    Image.new('RGB', (24, 24), (220, 10, 10)).save(picture, format='JPEG', quality=95)
    counter_picture = archive / 'probe-counter.jpg'
    Image.new('RGB', (24, 24), (10, 10, 220)).save(counter_picture, format='JPEG', quality=95)
    rows = []
    tools = [{'type': 'function', 'function': {'name': 'ping', 'description': 'Connectivity acknowledgement',
              'parameters': {'type': 'object', 'properties': {}, 'additionalProperties': False}}}]
    for role in ('agent', 'simulator', 'judge'):
        if role not in selected:
            continue
        r = config['roles'][role]
        import os
        protocol = r['protocol']
        provider = {'openai-chat': 'relay', 'anthropic-messages': 'anthropic', 'google-generative-language': 'gemini'}.get(protocol)
        if provider is None:
            raise ValueError('Unsupported canonical protocol: ' + protocol)
        cfg = ProviderConfig(provider=provider, model=r['model'], api_base=r['base_url'],
              api_key=os.environ[r['api_key_env']], timeout_seconds=r['timeout_seconds'],
              max_output_tokens=r['max_output_tokens'], retry_attempts=r['retry_attempts'],
              telemetry_path=str(archive / (role + '_attempts.jsonl')),
              wire_path=str(archive / (role + '_wire.jsonl')))
        try:
            if role == 'agent':
                turn = create_adapter(cfg).complete(system_prompt='Connectivity probe.',
                       history=[{'role': 'user', 'content': [{'type': 'text', 'text': 'Call ping once.'}]}], tools=tools)
                ok = len(turn.tool_calls) == 1 and turn.tool_calls[0].name == 'ping'
            else:
                text = complete_text(cfg, system_prompt='Connectivity probe.', user_prompt='Reply OK.', seed=0)
                ok = bool(text.strip())
            rows.append({'role': role, 'ok': ok})
        except Exception as e:
            rows.append({'role': role, 'ok': False, 'error': type(e).__name__})
    vlm, embedding = make_clients(config, archive / 'requests.jsonl', phase='preflight',
                                  selected_roles=selected, user_id=user, task_id=None,
                                  session_id=archive.name, experiment_id=archive.name)
    for role, call in [('memory_vlm', lambda: vlm.generate('Describe the color.', [str(picture)])),
                       ('embedding', lambda: embedding.embed_many(['connectivity probe', 'another input']))]:
        if role not in selected:
            continue
        try:
            result = call()
            row = {'role': role, 'ok': bool(result)}
            if role == 'memory_vlm':
                row['response_text'] = result
                counter = vlm.generate('Describe the color.', [str(counter_picture)])
                import re
                red = set(re.findall(r'[a-z]+', result.lower()))
                blue = set(re.findall(r'[a-z]+', counter.lower()))
                row['counter_response_text'] = counter
                row['vision_discrimination_verified'] = 'red' in red and 'blue' not in red and 'blue' in blue and 'red' not in blue
                row['ok'] = row['ok'] and row['vision_discrimination_verified']
            rows.append(row)
        except Exception as e:
            rows.append({'role': role, 'ok': False, 'error': type(e).__name__})
    usage = summarize([archive / 'requests.jsonl'])
    # Missing usage is reported honestly and blocks exact-cost readiness.
    for role in ('agent', 'simulator', 'judge'):
        if role not in selected:
            continue
        from .clients import usage_from_payload
        from .common import read
        import json
        p = archive / (role + '_wire.jsonl')
        usage[role] = [usage_from_payload(json.loads(line).get('response_body', '')) for line in p.read_text().splitlines()] if p.exists() else []
    ready = set(selected) == set(all_roles) and all(r['ok'] for r in rows)
    document = {'ready': ready, 'timestamp': now(), 'probes': rows, 'usage': usage,
                'selected_roles_ready': all(r['ok'] for r in rows),
                'pending_roles': [role for role in all_roles if role not in selected],
                'roles': config['roles'], 'exact_usage_ready': all(
                    bool(v) and all(r['usage_completeness'] == 'complete' for r in v) if isinstance(v, list)
                    else v['usage_complete'] for v in usage.values())}
    write(archive / 'preflight.json', document)
    scopes = []
    if ready:
        scopes.append('benchmark')
    passed = {row['role'] for row in rows if row['ok']}
    if {'memory_vlm', 'embedding'} <= passed:
        scopes.append('memory')
    for scope in scopes:
        receipt = receipt_path(config, scope=scope)
        bank = archive_path(str(receipt.parents[1]))
        register(bank, 'CamRoll frozen memory bank')
        write(receipt, {'roles': protocol_roles(config, scope), 'camroll_commit': COMMIT,
                       'archive': str(archive), 'ready': True, 'timestamp': document['timestamp']})
    return document


def protocol_roles(config, scope):
    if scope not in {'memory', 'benchmark'}:
        raise ValueError('Unknown protocol scope')
    names = ('memory_vlm', 'embedding') if scope == 'memory' else tuple(config['roles'])
    return {name: config['roles'][name] for name in names}


def receipt_path(config, scope='benchmark'):
    identity = fingerprint({'roles': protocol_roles(config, scope), 'commit': COMMIT})
    return Path(config['memory_root']).parent / 'manifest' / ('protocol-' + identity + '.json')


def require_protocol(config, scope='benchmark'):
    path = receipt_path(config, scope)
    if not path.is_file():
        raise ValueError('Run preflight --online --archive <new run directory> for the ' + scope + ' model roles before live build/run')
    receipt = read(path)
    if not receipt.get('ready') or receipt.get('roles') != protocol_roles(config, scope) or receipt.get('camroll_commit') != COMMIT:
        raise ValueError('Protocol receipt does not match configured models')
