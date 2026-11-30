"""Decode CamRoll's ID and tool-result representations before canonical evidence checks.

Only parsed facts change representation. Original HTTP bytes, Episode, actions,
hashes, call IDs, timestamps and canonical visual decision rules remain intact.
"""
from __future__ import annotations

import copy
import ast
from functools import lru_cache
import gzip
import hashlib
import importlib
import json
from pathlib import Path
import sys

from .common import ROOT, UPSTREAM, bootstrap, read, sha
from .adapter import IMAGE_FIELDS
from .responses import decode, valid_chat, InvalidModelOutput


@lru_cache(maxsize=1)
def official_helpers():
    """Load only unchanged pure helpers, without CamRoll's Agent/NumPy imports.

    The formal scorer does not run retrieval. Execute the original helper ASTs
    so ID hashing, truncation and limits remain those of the pinned source.
    """
    from typing import Any
    namespace = {'Any': Any, 'hashlib': hashlib}
    directory = UPSTREAM / 'camroll-agent/camroll_agent'
    for filename, names in (('store.py', {'image_id_for'}),
                            ('prompts.py', {'_MAX_FIELD_CHARS', '_MAX_VIEW_IMAGE_ANALYSIS_CHARS', '_trunc'})):
        path = directory / filename
        nodes = []
        found = set()
        for node in ast.parse(path.read_text()).body:
            targets = ({node.name} if isinstance(node, ast.FunctionDef) else
                       {t.id for t in node.targets if isinstance(t, ast.Name)} if isinstance(node, ast.Assign) else set())
            if targets & names:
                nodes.append(node)
                found.update(targets & names)
        if found != names:
            raise ValueError('Pinned CamRoll evidence helper missing')
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace


def mapping_for(root):
    reference = read(root / 'memory_reference.json')
    if reference.get('complete') is not True or reference.get('mock'):
        raise ValueError('unaccepted CamRoll memory reference')
    image_id_for = official_helpers()['image_id_for']
    mapping = {}
    album = Path(reference['source_dataset']) / 'images'
    for relative, digest in reference['input_files'].items():
        path = Path(reference['source_dataset']) / relative
        if path.parent != album:
            continue
        identity = image_id_for(str(path))
        if identity in mapping:
            raise ValueError('ambiguous CamRoll image ID')
        mapping[identity] = {'canonical_id': path.name, 'original_path': str(path), 'sha256': digest,
                             'user_id': reference['user_id']}
    return mapping


def translate(value, mapping, key=None):
    if key in IMAGE_FIELDS:
        if isinstance(value, list):
            return [translate(v, mapping, key) for v in value]
        if isinstance(value, str) and value in mapping:
            row = mapping[value]
            if sha(row['original_path']) != row['sha256']:
                raise ValueError('CamRoll mapped original hash mismatch')
            return row['canonical_id']
        return value  # Invalid IDs stay invalid; no guessing.
    if isinstance(value, dict):
        return {k: translate(v, mapping, k) for k, v in value.items()}
    if isinstance(value, list):
        return [translate(v, mapping) for v in value]
    return value


def tool_results(document):
    """Decode the actual Chat tool-result envelope, including JSON string escaping."""
    document = copy.deepcopy(document)
    for message in document.get('messages', []):
        if message.get('role') != 'tool' or not message.get('tool_call_id'):
            continue
        text = message.get('content')
        texts = [text] if isinstance(text, str) else []
        try:
            value = json.loads(text)
        except (ValueError, TypeError):
            value = {}
        if isinstance(value, dict) and isinstance(value.get('observation'), str):
            texts.append(value['observation'])
        message['content'] = [{'type': 'tool_result', 'tool_use_id': message['tool_call_id'],
                               'content': [{'type': 'text', 'text': text} for text in texts]}]
    return document


def extend_requests(root, requests, issues, reader):
    mapping = mapping_for(root)
    episode = read(root / 'episode.json')
    # Every converted business decision must also have the runner's exact audit proof.
    proofs = [e for e in episode['execution_trace'] if e.get('kind') == 'image_id_mapping'
              and e.get('status') == 'succeeded'
              and e.get('name', '').removeprefix('camroll.image_id_mapping:') != 'finish']
    for request in requests:
        request['document'] = tool_results(request['document'])
        for tool in request['response']['tools']:
            original = tool.get('input')
            converted = translate(original, mapping)
            if converted != original and tool.get('name') != 'view_image':
                proof = [p for p in proofs if p.get('name', '').removeprefix('camroll.image_id_mapping:') == tool.get('name') and p.get('request') == original
                         and p.get('response', {}).get('runtime_arguments') == converted
                         and reader._precedes(request.get('completed_at'), p.get('timestamp')) is True]
                if not proof:
                    continue
                for p in proof:
                    for row in p['response'].get('evidence', []):
                        if mapping.get(row['selected_id'], row) != {k: v for k, v in row.items() if k != 'selected_id'}:
                            raise ValueError('CamRoll mapping audit disagrees with frozen source')
            tool['camroll_original_input'] = original
            tool['input'] = converted
    path = root / 'camroll_requests.jsonl'
    if not path.is_file():
        issues.append('missing CamRoll auxiliary request ledger')
        return requests, issues
    ledger = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    starts, ends = {}, {}
    for row in ledger:
        if row.get('model_role') != 'online_view_image_vlm' or row.get('event') != 'http_attempt':
            continue
        (ends if row.get('completed_at') else starts)[row['http_attempt_id']] = row
    if starts.keys() != ends.keys():
        issues.append('incomplete CamRoll auxiliary HTTP capture')
    helpers = official_helpers()
    _trunc, _MAX_VIEW_IMAGE_ANALYSIS_CHARS = helpers['_trunc'], helpers['_MAX_VIEW_IMAGE_ANALYSIS_CHARS']
    for ident, row in ends.items():
        try:
            if starts.get(ident, {}).get('request_sha256') != row['request_sha256']:
                raise ValueError('CamRoll auxiliary capture start/end mismatch')
            raw = gzip.decompress((root / row['request_body_file']).read_bytes())
            if hashlib.sha256(raw).hexdigest() != row['request_sha256']:
                raise ValueError('CamRoll auxiliary request hash mismatch')
            response_file = row.get('response_body_file')
            if response_file:
                reply = gzip.decompress((root / response_file).read_bytes())
                if hashlib.sha256(reply).hexdigest() != row.get('response_sha256'):
                    raise ValueError('CamRoll auxiliary response hash mismatch')
                parsed = reader.response(reply)
            else:
                if row.get('status') in {'success', 'succeeded'} or row.get('http_status') == 200:
                    raise ValueError('successful CamRoll auxiliary attempt has no response body')
                reply = None
                parsed = {'completion_observed': False, 'failure_observed': True,
                          'message_ids': [], 'models': [], 'tools': [], 'text': ''}
            success = bool(reply is not None and row.get('http_status') == 200
                           and parsed['completion_observed'] and not parsed['failure_observed'])
            if success and parsed.get('text'):
                # This is exactly the official formatter's visible VLM answer,
                # including its original truncation and indentation, not hidden text.
                text = parsed['text']
                parsed['raw_analysis_sha256'] = hashlib.sha256(text.encode()).hexdigest()
                parsed['text'] = '  ' + _trunc(text, _MAX_VIEW_IMAGE_ANALYSIS_CHARS).replace('\n', '\n  ')
            requests.append({'id': ident, 'sequence': 0, 'request_sha256': row['request_sha256'],
                'response_sha256': row.get('response_sha256'), 'source_request': str(root / row['request_body_file']),
                'source_response': str(root / response_file) if response_file else None, 'model': row.get('model_name'),
                'document': json.loads(raw), 'response': parsed, 'success': success,
                'started_at': row['timestamp'], 'completed_at': row['completed_at'],
                'component': 'camroll_auxiliary_vlm',
                'upstream_status': row.get('status'), 'http_status': row.get('http_status'),
                'failure_reason': row.get('error') or row.get('exception_type'),
                'latency_seconds': row.get('latency_seconds'), 'retry_index': row.get('retry_index'),
                'camroll_adapter': 'official-view-image-format-and-json-tool-result-v1'})
        except (OSError, ValueError, KeyError) as exc:
            issues.append('CamRoll auxiliary capture invalid: ' + type(exc).__name__)
    requests.sort(key=lambda r: (reader._timestamp(r['started_at']), r['id']))
    for i, request in enumerate(requests, 1):
        request['sequence'] = i
    return requests, issues


def install():
    """Install only the wire/ID decoder in this dedicated CamRoll process."""
    bootstrap()
    sys.path.insert(0, str(ROOT / 'evaluation'))
    for name in ('evaluation.camact_eval.visual_capture', 'camact_eval.visual_capture',
                 'evaluation.camact_eval.visual_capture_compat', 'camact_eval.visual_capture_compat'):
        module = importlib.import_module(name)
        if getattr(module, '_camroll_decoder_installed', False):
            continue
        original_load, original_response = module.load_requests, module.response
        def response(raw, original=original_response):
            parsed = original(raw)
            try:
                data = valid_chat(decode(raw))
            except InvalidModelOutput:
                if b'choices' in raw:
                    parsed.update(completion_observed=False, failure_observed=True)
            else:
                if raw.lstrip().startswith(b'data:'):
                    parsed = original(json.dumps(data).encode())
            return parsed
        def load(root, original=original_load, reader=module):
            requests, issues = original(root)
            root = Path(root)
            if (root / 'memory_reference.json').is_file():
                return extend_requests(root, requests, issues, reader)
            return requests, issues
        module.response, module.load_requests = response, load
        module._camroll_decoder_installed = True
