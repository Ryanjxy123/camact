"""Prove the exact canonical Runtime original behind transmitted image bytes.

Different raw album files may have identical bytes. The Runtime's source-bound
receipt resolves only the original actually opened, after proving page aliases,
the model-issued call, its forwarded receipt and the unchanged wire image.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re


def original_payloads(requests, submission, originals_root, *, episode_bound):
    if not episode_bound:
        return {}
    from .adapters import _task_dir
    from .visual_capture import _precedes, extract_images
    from benchmark.evaluator.grader_projection import project_grader_inputs
    from benchmark.services import api

    from benchmark.paths import dataset_root
    task_dir = _task_dir(dataset_root(), user_id=None, task=None, task_id=submission.get('task_id'))
    if task_dir is None or (api.raw_root(task_dir) / 'images').resolve() != Path(originals_root).resolve():
        return {}
    try:
        projected, _ = project_grader_inputs(task_dir, submission, submission.get('final_environment'))
    except (OSError, ValueError, TypeError, KeyError):
        return {}
    proven = {}
    for event, canonical in zip(submission['execution_trace'], projected['execution_trace']):
        if (event.get('kind'), event.get('name'), event.get('status')) != ('tool_call', 'image_view', 'succeeded'):
            continue
        identity = canonical.get('request', {}).get('image_id')
        if not isinstance(identity, str):
            continue
        try:
            source = api.image_path(task_dir, identity)
            data = source.read_bytes()
            receipt = api.inspect_image(task_dir, identity)
        except (OSError, ValueError, TypeError, KeyError):
            continue
        if source.resolve().parent != Path(originals_root).resolve():
            continue
        digest = hashlib.sha256(data).hexdigest()
        if event['request']['image_id'] != identity:
            receipt = {**receipt, 'image_ref': event['request']['image_id']}
        observation = dict(image_id=identity, media_type=receipt['media_type'], bytes=len(data), sha256=digest)
        if event.get('response') != receipt or event.get('image_observation') != observation:
            continue
        producers = [(request, tool) for request in requests if request['success']
            and _precedes(request.get('completed_at'), event.get('timestamp')) is True
            for tool in request['response']['tools']
            if tool.get('name') == 'image_view' and tool.get('input') == event['request']]
        if producers:
            latest = max(request['sequence'] for request, _ in producers)
            producers = [(request, tool) for request, tool in producers if request['sequence'] == latest]
        if len(producers) != 1 or not producers[0][1].get('id'):
            continue
        producer, tool = producers[0]
        expected = dict(ok=True, tool='image_view', result=receipt)
        for request in requests:
            if (request['sequence'] <= producer['sequence']
                    or _precedes(event.get('timestamp'), request.get('started_at')) is not True):
                continue
            items = request['document'].get('input')
            if not isinstance(items, list):
                continue  # Other protocols retain their existing readers.
            outputs = []
            for index, item in enumerate(items):
                if not isinstance(item, dict) or item.get('type') != 'function_call_output' or item.get('call_id') != tool['id']:
                    continue
                try:
                    output = json.loads(item['output'])
                except (ValueError, TypeError, KeyError):
                    continue
                if output == expected:
                    outputs.append(index)
            if len(outputs) != 1:
                continue
            output_index = outputs[0]
            replay = [item for item in items[:output_index] if isinstance(item, dict)
                      and item.get('type') == 'function_call' and item.get('call_id') == tool['id']]
            if len(replay) != 1 or replay[0].get('name') != tool['name']:
                continue
            try:
                arguments = json.loads(replay[0]['arguments'])
            except (ValueError, TypeError, KeyError):
                continue
            if arguments != tool['input']:
                continue
            for path, _, actual, _ in extract_images(request['document']):
                match = re.fullmatch(r'\$\.input\[(\d+)\]\.content\[\d+\]', path)
                if actual != data or match is None:
                    continue
                image_index = int(match[1])
                if image_index <= output_index or items[image_index].get('role') != 'user':
                    continue
                # The canonical Runtime supplies this two-block observation;
                # Responses preserves each observation in a separate user
                # item after the call results. Bind the source label AND the
                # exact pixels to the already proven receipt. This separates
                # two independently opened originals with identical bytes.
                # A label without all the source/call/byte proofs above earns
                # nothing, and cannot award unopened same-byte aliases.
                content = items[image_index].get('content')
                if (path != f'$.input[{image_index}].content[1]'
                        or not isinstance(content, list) or len(content) != 2
                        or content[0] != dict(type='input_text',
                            text=f'Raw runtime image observation for {identity}.')
                        or content[1].get('type') != 'input_image'
                        or content[1].get('detail') != 'auto'):
                    continue
                proof = dict(image_ids=[identity], identity_route='byte_identical',
                    transformation=dict(verification='source_bound_original_sha256_exact',
                        source_binding='canonical_runtime_image_view_exact',
                        payload_sha256=digest, original_sha256=digest, original_image_id=identity,
                        runtime_sequence=event['sequence'], runtime_timestamp=event['timestamp'],
                        producer_request_id=producer['id'], producer_tool_id=tool['id'],
                        producer_response_sha256=producer['response_sha256'],
                        forwarded_request_id=request['id'], forwarded_request_sha256=request['request_sha256'],
                        forwarded_receipt_json_path=f'$.input[{output_index}]',
                        forwarded_source_label_json_path=f'$.input[{image_index}].content[0]',
                        forwarded_source_label=content[0]['text']))
                key = (request['id'], path)
                # Multiple indistinguishable receipts must never choose a
                # filename by iteration order. A conflict remains unresolved.
                if key in proven and proven[key].get('image_ids') != [identity]:
                    proven[key] = {}
                elif key not in proven:
                    proven[key] = proof
    return {key: proof for key, proof in proven.items() if proof}
