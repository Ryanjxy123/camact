from __future__ import annotations
import os
from pathlib import Path
from .common import read, bootstrap
from benchmark.paths import dataset_root, project_path


def load(path, *, allow_incomplete=False, benchmark_root=None):
    bootstrap()
    from harness.common.roles import role_provider, public_role
    path = project_path(path)
    raw = read(path)
    base = project_path(os.environ.get('CAMACT_CONFIG') or raw.get('camact_config') or 'configs/canonical.example.json')
    formal = read(base)
    formal['benchmark_root'] = str(dataset_root(benchmark_root or os.environ.get('CAMACT_BENCHMARK_ROOT') or formal.get('benchmark_root')))
    roles = {}
    source = formal.get('roles', formal)
    for role in ('agent', 'simulator', 'judge'):
        cfg = source.get(role) or (formal['harnesses']['baseline']['provider'] if role == 'agent' else {})
        if 'api_key' in cfg:
            raise ValueError('Inline keys are forbidden; use api_key_env')
        roles[role] = public_role(role_provider(cfg, role=role, require_key=False))
    for role in ('memory_vlm', 'embedding'):
        cfg = dict(raw.get(role, {}))
        if 'api_key' in cfg:
            raise ValueError('Inline keys are forbidden; use api_key_env')
        if cfg.get('backend') != 'openai-compatible':
            raise ValueError(role + ': supported backend is openai-compatible; no provider fallback')
        if allow_incomplete and role == 'embedding' and cfg.get('base_url') == '':
            # Keep an intentionally unconfigured endpoint blank; never invent a fallback.
            normalized = dict(cfg)
        else:
            normalized = public_role(role_provider(cfg, role='agent', protocol='openai-chat', require_key=False))
        # Official VLM has no temperature/output cap overrides. Do not silently apply CamAct defaults.
        normalized['max_output_tokens'] = cfg.get('max_output_tokens')
        if normalized['parameters'] or normalized['max_output_tokens'] is not None:
            raise ValueError(role + ': official default generation/preprocessing must be preserved')
        if role == 'embedding' and (type(cfg.get('dimension')) is not int or cfg['dimension'] < 1):
            raise ValueError('embedding.dimension must declare the provider default output dimension')
        roles[role] = normalized
    return {'camact_config': str(base.resolve()), 'formal': formal, 'roles': roles,
            'memory_root': str(project_path(raw['memory_root'])),
            'limits': formal['limits'], 'effective_budget': {
                'max_agent_turns': formal['limits']['max_agent_turns'],
                'max_simulator_rounds': formal['limits']['max_simulator_rounds'],
                'effective_max_model_requests': None,
                'requested_max_model_requests': formal['limits'].get('max_model_requests'),
                'model_request_limit_policy': 'successful generation cap; HTTP requests are audit-only',
                'source': 'baseline run_model.py / harness.native_harness.coordinator.execution_limits'},
            'config_path': str(Path(path).resolve())}


def compatibility(config):
    # Credentials may rotate without invalidating an index. Every semantic/API setting remains bound.
    return {r: {k: v for k, v in config['roles'][r].items() if k != 'api_key_env'}
            for r in ('memory_vlm', 'embedding')}


def missing_credentials(config, roles=None):
    errors = []
    for name in (roles or config['roles']):
        role = config['roles'][name]
        if not role.get('base_url'):
            errors.append(name + ': missing base_url')
        if not os.environ.get(role.get('api_key_env') or ''):
            errors.append(name + ': missing ' + str(role.get('api_key_env')))
    return errors


def require_credentials(config, roles=None):
    errors = missing_credentials(config, roles)
    for role in (roles or config['roles']):
        r = config['roles'][role]
        if 'REPLACE_WITH_' in r['model'] or '.invalid' in r['base_url']:
            errors.append(role + ': replace template model/base URL before live calls')
    if errors:
        raise ValueError('; '.join(errors))
