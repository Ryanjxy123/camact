"""Opt-in Qwen chat-template settings at the provider request boundary."""
from __future__ import annotations

import json
import os


def configure_request(body, *, model, base_url):
    value = os.environ.get('CAMACT_QWEN_NO_THINKING')
    if not value:
        return body
    target = json.loads(value)
    if set(target) != {'model', 'base_url'}:
        raise ValueError('Qwen request compatibility requires an explicit model and URL')
    if (model != target['model'] or body.get('model') != target['model']
            or base_url.rstrip('/') != target['base_url'].rstrip('/')):
        return body
    options = body.get('chat_template_kwargs', {})
    if not isinstance(options, dict):
        raise ValueError('chat_template_kwargs must be an object')
    return {**body, 'chat_template_kwargs': {**options, 'enable_thinking': False}}
