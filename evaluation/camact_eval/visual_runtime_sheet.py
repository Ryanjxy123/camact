"""Exact negative proofs for canonical Runtime album thumbnails.

Reproduce the public Runtime renderer and bind its page to the captured model
call and forwarded receipt. This identifies an ordinary thumbnail sheet only:
it makes no individual-original identity claim and awards no image-view credit.
"""
from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
import re


def _digest(value):
    return hashlib.sha256(value).hexdigest()


def negative_sheet_payloads(requests, submission, originals_root, *, episode_bound):
    if not episode_bound:
        return {}
    from .adapters import _task_dir
    from .visual_capture import _precedes, extract_images
    from benchmark.evaluator.grader_projection import _issued_page
    from benchmark.services import api

    from benchmark.paths import dataset_root
    task_dir = _task_dir(dataset_root(), user_id=None, task=None, task_id=submission.get('task_id'))
    if task_dir is None or (api.raw_root(task_dir) / 'images').resolve() != Path(originals_root).resolve():
        return {}
    proven = {}
    page_number = 0
    for event in submission.get('execution_trace', []):
        if (event.get('kind'), event.get('name'), event.get('status')) != ('tool_call', 'album_browse', 'succeeded'):
            continue
        page_number += 1
        try:
            _issued_page(task_dir, event, page_number, api.photo_search_page)
        except (OSError, ValueError, TypeError, KeyError):
            continue
        photos = event['response']['photos']
        if not photos:
            continue
        producers = [(request, tool) for request in requests if request['success']
            and _precedes(request.get('completed_at'), event.get('timestamp')) is True
            for tool in request['response']['tools']
            if tool.get('name') == 'album_browse' and tool.get('input') == event['request']]
        if producers:
            latest = max(request['sequence'] for request, _ in producers)
            producers = [(request, tool) for request, tool in producers if request['sequence'] == latest]
        if len(producers) != 1 or not producers[0][1].get('id'):
            continue
        producer, tool = producers[0]
        # Bypass the Runtime's immutable-page cache while checking source bytes.
        url = api._album_contact_sheet_data_url.__wrapped__(str(api.raw_root(task_dir).resolve()),
            tuple(photo['image'] for photo in photos), tuple(photo['image_ref'] for photo in photos))
        data = base64.b64decode(url.split(',', 1)[1], validate=True)
        payload_hash = _digest(data)
        expected_output = {'ok': True, 'tool': 'album_browse', 'result': event['response']}
        source_hashes = {photo['image']: _digest(api.image_path(task_dir, photo['image']).read_bytes())
                         for photo in photos}
        for request in requests:
            if (request['sequence'] <= producer['sequence']
                    or _precedes(event.get('timestamp'), request.get('started_at')) is not True):
                continue
            items = request['document'].get('input')
            if not isinstance(items, list):
                continue  # Other wire protocols retain their existing readers.
            outputs = []
            for index, item in enumerate(items):
                if not isinstance(item, dict) or item.get('type') != 'function_call_output' or item.get('call_id') != tool['id']:
                    continue
                try:
                    output = json.loads(item['output'])
                except (ValueError, TypeError, KeyError):
                    continue
                if output == expected_output:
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
                proven[(request['id'], path)] = dict(image_ids=[],
                    identity_route='verified_non_original_contact_sheet',
                    provenance_reason='ordinary_thumbnail_grid_is_not_individual_original_view',
                    transformation=dict(verification='encoded_sha256_exact_negative_observation',
                        payload_sha256=payload_hash, replayed_sha256=payload_hash,
                        renderer='benchmark.services.api._album_contact_sheet_data_url',
                        renderer_sha256=_digest(Path(api.__file__).read_bytes()),
                        columns=8, cell_dimensions=[164, 132], thumbnail_max_dimensions=[150, 104],
                        tile_count=len(photos), page_ref=event['response']['page_ref'],
                        source_image_sha256=source_hashes,
                        runtime_sequence=event['sequence'], runtime_timestamp=event['timestamp'],
                        producer_request_id=producer['id'], producer_tool_id=tool['id'],
                        producer_response_sha256=producer['response_sha256'],
                        forwarded_request_id=request['id'], forwarded_request_sha256=request['request_sha256'],
                        forwarded_receipt_json_path=f'$.input[{output_index}]',
                        original_image_view_credit=False))
    return proven
