"""Opt-in wire caps without changing the canonical Judge's grading or retries."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path


def configure_output_caps(source: Path) -> dict:
    """Use the owning archive's explicit cap policy for its evaluator child."""
    value = os.environ.get('ARCHIVE_ROOT')
    if not value:
        return {}
    archive = Path(value).resolve()
    if not Path(source).resolve().is_relative_to(archive):
        return {}
    path = archive / 'formal_config.json'
    if not path.is_file():
        return {}
    raw = path.read_bytes()
    config = json.loads(raw)
    if config.get('enforce_role_output_caps') is not True:
        return {}
    role = config['judge']
    cap = role['max_output_tokens']
    if type(cap) is not int or cap < 1:
        raise ValueError('Fixed Judge output cap must be a positive integer')
    install_judge_output_cap(cap, role['model'], role['base_url'])
    return dict(policy='camact.role-output-caps.v1', judge_max_output_tokens=cap,
                config_sha256=hashlib.sha256(raw).hexdigest(),
                retry_count_and_grading_unchanged=True)


def install_judge_output_cap(cap: int, model: str, base_url: str) -> None:
    """Clamp the shared mutable request before each original HTTP attempt."""
    from benchmark.evaluator.judge import SemanticJudge
    original = SemanticJudge._request

    def request(judge, body):
        if (judge.settings.model != model or body.get('model') != model
                or judge.settings.api_base.rstrip('/') != base_url.rstrip('/')
                or judge.settings.max_output_tokens != cap):
            raise ValueError('Fixed-cap Judge settings differ from the owning formal config')
        # The canonical length retry can grow this field. Reset it at the
        # physical request boundary; its saved request/audit see the same cap.
        body['max_tokens'] = cap
        from .qwen_requests import configure_request
        body = configure_request(body, model=judge.settings.model,
                                 base_url=judge.settings.api_base)
        return original(judge, body)

    SemanticJudge._request = request
