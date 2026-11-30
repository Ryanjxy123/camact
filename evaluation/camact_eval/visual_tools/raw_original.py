"""Exact raw inputs with native receipts, including same-byte album aliases."""
from __future__ import annotations

import base64
import copy
from collections import defaultdict
import json
from pathlib import Path
from benchmark.paths import dataset_root
import re
import subprocess

from evaluation.camact_eval.visual_provenance import digest
from evaluation.camact_eval.visual_native_exact import _content_identity

_NORMALIZED = {}


def normalized_attachment(source, target):
    """Exact, pinned replay for an explicit native read_image receipt.

    This is a causal source proof. The generic converted-image matcher still
    rejects ambiguous album candidates; no perceptual tolerance is changed.
    """
    root = Path(__file__).resolve().parents[2]
    registry = Path(__file__).with_name('deepseek_normalize_pins.json')
    pins = json.loads(registry.read_text())
    identities = {name: _content_identity(root / name) for name in pins}
    if any(identities[name][1] != expected for name, expected in pins.items()):
        return None
    source_identity = _content_identity(source)
    helper = Path(__file__).with_name('deepseek_normalize.cjs')
    helper_identity = _content_identity(helper)
    key = (source_identity, target, tuple(identities.items()), helper_identity)
    if key not in _NORMALIZED:
        try:
            process = subprocess.run([str(root / '.tools/node/bin/node'), str(helper)],
                input=json.dumps(dict(source=str(source.resolve()), target_sha256=target)),
                text=True, capture_output=True, check=True, timeout=45)
            proof = json.loads(process.stdout)
        except (OSError, ValueError, subprocess.SubprocessError):
            return None
        if (_content_identity(source) != source_identity or _content_identity(helper) != helper_identity
                or any(_content_identity(root / name) != before for name, before in identities.items())):
            return None
        if proof and (proof.get('verification') != 'encoded_sha256_exact'
                or proof.get('original_sha256') != source_identity[1]
                or proof.get('replayed_sha256') != target):
            return None
        if proof:
            proof.update(codec_pins=pins, replay_helper_sha256=helper_identity[1])
        _NORMALIZED[key] = proof
    return copy.deepcopy(_NORMALIZED[key])


def completed_transport_tail(root, requests):
    """Prove an intact Anthropic completion despite a trailing chunk EOF.

    A terminal provider stream, exact native assistant reception, and an ordered
    successful tool receipt must all agree. The retained HTTP error stays in
    the proof and Usage journal. Missing/failed/truncated completions never pass.
    """
    from evaluation.camact_eval.visual_capture import documents, _precedes
    import gzip
    root = Path(root)
    launch = root / 'launch.json'
    index = root / 'capture/requests.json'
    native = root / 'native-session-events.jsonl'
    if not all(p.is_file() for p in (launch, index, native)):
        return requests
    metadata = json.loads(launch.read_text())
    if Path(metadata.get('executable', '')).name != 'openclaw' or not metadata.get('version'):
        return requests
    records = json.loads(index.read_text())
    events = [json.loads(line) for line in native.read_text().splitlines()]
    output = list(requests)
    for position, request in enumerate(requests):
        if request.get('success') or not request['response'].get('completion_observed') or request['response'].get('failure_observed'):
            continue
        rows = [r for r in records if str(r.get('sequence')) == request['id']]
        if len(rows) != 1:
            continue
        row = rows[0]
        if (row.get('protocol') != 'anthropic-messages' or row.get('status') != 'error'
                or row.get('http_status') != 200 or row.get('generation_completed') is not True
                or row.get('transport_phase') != 'upstream'
                or row.get('error') != 'IncompleteRead: IncompleteRead(0 bytes read)'):
            continue
        docs = documents(gzip.open(request['source_response'], 'rb').read())
        starts = [d for d in docs if d.get('type') == 'message_start']
        stops = [d for d in docs if d.get('type') == 'message_stop']
        deltas = [d for d in docs if d.get('type') == 'message_delta']
        blocks = [d.get('index') for d in docs if d.get('type') == 'content_block_start']
        ends = [d.get('index') for d in docs if d.get('type') == 'content_block_stop']
        if (len(starts) != 1 or len(stops) != 1 or not docs or docs[-1] != stops[0]
                or len(deltas) != 1 or deltas[0].get('delta', {}).get('stop_reason') != 'tool_use'
                or not blocks or len(set(blocks)) != len(blocks) or sorted(blocks) != sorted(ends)
                or not request['response'].get('tools')):
            continue
        tentative = copy.deepcopy(request)
        tentative['success'] = True
        inputs = requests[:position] + [tentative] + requests[position + 1:]
        receipts = list(pairs(root, inputs, 'openclaw'))
        matching = [item for item in receipts if item[0]['id'] == request['id']]
        if {item[1] for item in matching} != {t['id'] for t in request['response']['tools']}:
            continue
        call_lines = {item[3]['native_call_line'] for item in matching}
        if len(call_lines) != 1:
            continue
        native_event = events[next(iter(call_lines)) - 1]['native_event']
        message = native_event['message']
        native_tools = [dict(id=t.get('id'), name=t.get('name'), input=t.get('arguments'))
            for t in message.get('content', []) if t.get('type') == 'toolCall']
        if (native_tools != request['response']['tools'] or message.get('stopReason') != 'toolUse'
                or request['response']['message_ids'] != [message.get('responseId')]
                or request['response']['models'] != [message.get('responseModel')]
                or _precedes(request.get('completed_at'), native_event.get('timestamp')) is not True):
            continue
        tentative['completed_transport_tail_proof'] = dict(
            verification='terminal_provider_stream_and_native_reception_exact',
            original_capture_status=row['status'], original_capture_error=row['error'],
            capture_index_sha256=_content_identity(index)[1],
            native_events_sha256=_content_identity(native)[1], native_call_line=next(iter(call_lines)),
            native_receipts=[item[3] for item in matching],
            request_sha256=request['request_sha256'], response_sha256=request['response_sha256'])
        output[position] = tentative
    return output


def pairs(root, requests, family):
    from evaluation.camact_eval.visual_tools.reader import _paired, _wire_match
    path = root / 'native-session-events.jsonl'
    if not path.is_file():
        return
    raw = path.read_bytes()
    events = [json.loads(line) for line in raw.decode().splitlines()]
    if family == 'deepseek':
        for path, raw, request, identity, ci, ri, output, timestamp in _paired(root, requests):
            if path.name != 'native-session-events.jsonl':
                continue
            content = events[ri - 1]['native_event']['data']['message'].get('content', [])
            yield request, identity, content, dict(native_events_path=str(path), native_events_sha256=digest(raw),
                native_call_line=ci, native_result_line=ri, native_result_timestamp=timestamp)
        return
    calls, results = defaultdict(list), defaultdict(list)
    for index, row in enumerate(events, 1):
        if row.get('type') != 'openclaw.native_session_event':
            continue
        event = row.get('native_event', {})
        message = event.get('message', {})
        if event.get('type') != 'message':
            continue
        if message.get('role') == 'assistant':
            for tool in message.get('content', []):
                if tool.get('type') == 'toolCall':
                    calls[tool.get('id')].append((index, row, tool))
        elif message.get('role') == 'toolResult':
            results[message.get('toolCallId')].append((index, row, message))
    for identity, group in calls.items():
        replies = results.get(identity, [])
        if len(group) != 1 or len(replies) != 1:
            continue
        ci, call, tool = group[0]; ri, result, message = replies[0]
        if (ci >= ri or call.get('source_file') != result.get('source_file')
                or call.get('source_version') != result.get('source_version')
                or not call.get('source_file') or message.get('isError') is not False
                or message.get('toolName') != tool.get('name')
                or call.get('source_offset_bytes', 10**20) >= result.get('source_offset_bytes', -1)):
            continue
        matched = _wire_match(requests, identity, tool.get('name'), tool.get('arguments'))
        if matched:
            yield matched[0], identity, message.get('content', []), dict(
                native_events_path=str(path), native_events_sha256=digest(raw), native_call_line=ci,
                native_result_line=ri, native_result_timestamp=result['native_event'].get('timestamp'),
                native_call_event_id=call['native_event'].get('id'), native_result_event_id=result['native_event'].get('id'))


def original_payloads(requests, submission, originals_root, *, episode_bound, previous):
    from evaluation.camact_eval.visual_capture import _precedes, extract_images, _input_content_blocks
    from evaluation.camact_eval.adapters import _task_dir
    from benchmark.services.api import raw_root
    proven = previous(requests, submission, originals_root, episode_bound=episode_bound)
    if not episode_bound or not requests:
        return proven
    roots = {Path(r['source_request']).parent.parent for r in requests
        if Path(r['source_request']).parent.name == 'capture'}
    if len(roots) != 1:
        return proven
    root = next(iter(roots)); launch = root / 'launch.json'
    if not launch.is_file():
        return proven
    metadata = json.loads(launch.read_text())
    executable = Path(metadata.get('executable', '')).name
    family = {'dsh': 'deepseek', 'openclaw': 'openclaw'}.get(executable)
    if family is None or not metadata.get('version'):
        return proven
    task = _task_dir(dataset_root(), user_id=None, task=None, task_id=submission.get('task_id'))
    if task is None or (raw_root(task) / 'images').resolve() != Path(originals_root).resolve():
        return proven
    episodes = []
    for path in (root / 'episode.json', root / 'session/episode.json'):
        if path.is_file():
            document = json.loads(path.read_text())
            if (all(document.get(field) == submission.get(field) for field in ('task_id', 'execution_trace', 'final_environment'))
                    and document.get('runtime_metadata', {}).get('session_id') == submission.get('runtime_metadata', {}).get('session_id')):
                episodes.append(path)
    if len(episodes) != 1:
        return proven
    for producer, identity, content, receipt in pairs(root, requests, family):
        tool = next(t for t in producer['response']['tools'] if t.get('id') == identity)
        expected_tool, argument = ('read_image', 'file_path') if family == 'deepseek' else ('read', 'path')
        if tool.get('name') != expected_tool:
            continue
        value = tool.get('input', {}).get(argument)
        if not isinstance(value, str):
            continue
        name = Path(value).name; source = Path(originals_root) / name
        if not source.is_file() or source.is_symlink() or source.resolve().parent != Path(originals_root).resolve():
            continue
        if value != '/tmp/album/images/' + name and value != str(source.resolve()):
            continue
        copy = root / 'workspace/album/images' / name
        if not copy.is_file() or copy.is_symlink():
            continue
        original = source.read_bytes(); sha = digest(original)
        if copy.read_bytes() != original:
            continue
        normalization = None
        payload_sha = sha
        if family == 'deepseek':
            observations = [block.get('attachment', {}) for block in content if block.get('type') == 'image']
            if not any(a.get('attachmentId') == 'sha256:' + sha and a.get('bytes') == len(original) for a in observations):
                if metadata['version'] != '0.2.1-rc.2' or len(observations) != 1:
                    continue
                observation = observations[0]
                reference = observation.get('attachmentId', '')
                if (observation.get('name') != name or observation.get('mediaType') != 'image/jpeg'
                        or re.fullmatch(r'sha256:[a-f0-9]{64}', reference) is None):
                    continue
                normalization = normalized_attachment(source, reference[7:])
                if not normalization or any(observation.get(k) != normalization.get(k) for k in ('width', 'height', 'bytes')):
                    continue
                payload_sha = normalization['replayed_sha256']
        else:
            observations = []
            for block in content:
                if block.get('type') == 'image' and isinstance(block.get('data'), str):
                    try:
                        observations.append(base64.b64decode(block['data'], validate=True))
                    except ValueError:
                        pass
            if original not in observations:
                continue
        for request in requests:
            if (not request.get('success') or request['sequence'] <= producer['sequence']
                    or _precedes(receipt.get('native_result_timestamp'), request.get('started_at')) is not True):
                continue
            parents = [path for path, block in _input_content_blocks(request['document'])
                if block.get('type') == 'tool_result' and block.get('tool_use_id') == identity]
            if len(parents) != 1:
                continue
            for path, mime, data, ref in extract_images(request['document']):
                if (not data or digest(data) != payload_sha or not path.startswith(parents[0] + '.')
                        or (normalization is None and data != original)):
                    continue
                proof = dict(image_ids=[name], identity_route='transformed' if normalization else 'byte_identical', transformation=dict(
                    schema_version='camact.image_provenance.v1', verification='source_bound_original_sha256_exact',
                    source_binding='native_tool_success_and_canonical_normalization_exact' if normalization
                        else 'native_tool_success_and_canonical_raw_bytes_exact', source_image_id=name,
                    original_sha256=sha, payload_sha256=payload_sha, visible_source_fraction=1.0, original_image_view_credit=True,
                    normalization=normalization,
                    producer_family=family, producer_version=metadata['version'], metadata_sha256=_content_identity(launch)[1],
                    episode_sha256=_content_identity(episodes[0])[1], workspace_source_sha256=_content_identity(copy)[1],
                    producer_request_id=producer['id'], producer_request_sha256=producer['request_sha256'],
                    producer_response_sha256=producer['response_sha256'], producer_tool_id=identity,
                    forwarded_request_id=request['id'], forwarded_request_sha256=request['request_sha256'],
                    native_receipt=receipt))
                key = (request['id'], path)
                if key in proven and proven[key].get('image_ids') != [name]:
                    proven[key] = {}
                elif key not in proven:
                    proven[key] = proof
    return {key: value for key, value in proven.items() if value}


def native_results(root, requests, *, previous):
    """Expose only exact, unique successful OpenClaw wire/native tool pairs."""
    from evaluation.camact_eval.visual_capture import _text
    root = Path(root)
    rows = previous(root, requests)
    rows.extend(claude_absolute_scale_receipts(root, requests))
    launch = root / 'launch.json'
    if not launch.is_file():
        return rows
    metadata = json.loads(launch.read_text())
    if Path(metadata.get('executable', '')).name != 'openclaw' or not metadata.get('version'):
        return rows
    for request, identity, content, receipt in pairs(root, requests, 'openclaw'):
        tool = next(t for t in request['response']['tools'] if t.get('id') == identity)
        rows.append(dict(request_id=request['id'], native_tool_id=identity,
            command_sha256=digest(json.dumps(tool['input'], sort_keys=True).encode()),
            output=_text(content), **receipt))
    return rows


def claude_absolute_scale_receipts(root, requests):
    """Exact absolute-path FFmpeg calls whose native log strips a cwd prefix."""
    path = root / 'claude.stream.jsonl'
    if not path.is_file():
        return []
    events = [json.loads(line) for line in path.read_text().splitlines()]
    calls, results = defaultdict(list), defaultdict(list)
    for line, event in enumerate(events, 1):
        if event.get('type') not in {'assistant', 'user'}:
            continue
        for node in event.get('message', {}).get('content', []):
            if not isinstance(node, dict):
                continue
            if event['type'] == 'assistant' and node.get('type') == 'tool_use':
                calls[node.get('id')].append((line, event, node))
            elif event['type'] == 'user' and node.get('type') == 'tool_result':
                results[node.get('tool_use_id')].append((line, event, node))
    pattern = (r'LD_LIBRARY_PATH=/tmp/libs ffmpeg -y -loglevel error -i /tmp/album/images/'
        r'[0-9]+\.jpg -vf scale=[0-9]+:-1 /tmp/sheets/[A-Za-z0-9_-]+\.jpg')
    proven = []
    for identity, group in calls.items():
        replies = results.get(identity, [])
        wire = [(r, t) for r in requests for t in r['response']['tools'] if t.get('id') == identity]
        if len(group) != 1 or len(replies) != 1 or len(wire) != 1:
            continue
        ci, call, tool = group[0]; ri, result, node = replies[0]; request, emitted = wire[0]
        command = tool.get('input', {}).get('command')
        parts = command.split(' && ') if isinstance(command, str) else []
        details = result.get('tool_use_result', {})
        if (not request.get('success') or ci >= ri or tool.get('name') != 'Bash'
                or emitted.get('name') != 'Bash' or len(parts) != 3 or parts[-1] != 'echo ok'
                or not all(re.fullmatch(pattern, part) for part in parts[:-1])
                or {**tool['input'], 'command': 'cd /tmp && ' + command} != emitted.get('input')
                or node.get('is_error') is not False or node.get('content') != 'ok'
                or details.get('stdout') != 'ok' or details.get('stderr') != ''
                or details.get('interrupted') is not False
                or not call.get('session_id') or call.get('session_id') != result.get('session_id')):
            continue
        proven.append(dict(request_id=request['id'], native_tool_id=identity,
            native_events_path=str(path.resolve()), native_events_sha256=_content_identity(path)[1],
            native_call_line=ci, native_result_line=ri, native_result_timestamp=result.get('timestamp'),
            command_sha256=digest(emitted['input']['command'].encode()),
            native_command_sha256=digest(command.encode()),
            command_binding='exact_absolute_ffmpeg_pair_native_cwd_prefix', output='ok'))
    return proven
