"""Source-bound additions to the existing visual reader, in this process only.

Chat image observations require the same exact Runtime proof as Responses.
Converted images retain existing uniqueness rules. CLI receipts pair a native call with a
successful wire response and the exact committed service receipt.
"""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
from benchmark.paths import dataset_root

from evaluation.camact_eval import visual_recovery as recovery
from evaluation.camact_eval import visual_runtime_original as runtime_original
from evaluation.camact_eval.visual_provenance import digest

_original_results = recovery.terminal_native_results
_original_payloads = runtime_original.original_payloads
_installed = False


def chat_original_payloads(requests, submission, originals_root, *, episode_bound):
    from evaluation.camact_eval.visual_capture import _precedes, extract_images
    from evaluation.camact_eval.adapters import _task_dir
    from benchmark.services import api
    proven = _original_payloads(requests, submission, originals_root, episode_bound=episode_bound)
    if not episode_bound:
        return proven
    task_dir = _task_dir(dataset_root(), user_id=None, task=None,
                         task_id=submission.get('task_id'))
    if task_dir is None or (api.raw_root(task_dir)/'images').resolve() != Path(originals_root).resolve():
        return proven
    for event in submission['execution_trace']:
        if (event.get('kind'),event.get('name'),event.get('status')) != ('tool_call','image_view','succeeded'):
            continue
        identity = event.get('response',{}).get('image_id')
        if not isinstance(identity,str):
            continue
        try:
            source = api.image_path(task_dir,identity)
            data = source.read_bytes()
            receipt = api.inspect_image(task_dir,identity)
        except (OSError,ValueError,KeyError,TypeError):
            continue
        if source.resolve().parent != Path(originals_root).resolve():
            continue
        if event['request'].get('image_id') != identity:
            receipt = {**receipt,'image_ref':event['request'].get('image_id')}
        observation=dict(image_id=identity,media_type=receipt['media_type'],bytes=len(data),sha256=digest(data))
        if event.get('response') != receipt or event.get('image_observation') != observation:
            continue
        producers=[(r,t) for r in requests if r['success']
            and _precedes(r.get('completed_at'),event.get('timestamp')) is True
            for t in r['response']['tools'] if t.get('name')=='image_view' and t.get('input')==event['request']]
        if producers:
            latest=max(r['sequence'] for r,t in producers)
            producers=[(r,t) for r,t in producers if r['sequence']==latest]
        if len(producers)!=1:
            continue
        producer,tool=producers[0]
        expected=dict(ok=True,tool='image_view',result=receipt)
        for request in requests:
            if (request['sequence']<=producer['sequence']
                    or _precedes(event.get('timestamp'),request.get('started_at')) is not True):
                continue
            messages=request['document'].get('messages',[])
            outputs=[]
            for index,message in enumerate(messages):
                if message.get('role')!='tool' or message.get('tool_call_id')!=tool.get('id'):
                    continue
                try:
                    if json.loads(message.get('content',''))==expected:
                        outputs.append(index)
                except (ValueError,TypeError):
                    pass
            if len(outputs)!=1:
                continue
            oi=outputs[0]
            replay=[t for m in messages[:oi] if m.get('role')=='assistant'
                    for t in m.get('tool_calls',[]) if t.get('id')==tool.get('id')]
            if len(replay)!=1 or replay[0].get('function',{}).get('name')!=tool['name']:
                continue
            try:
                if json.loads(replay[0]['function']['arguments'])!=tool['input']:
                    continue
            except (ValueError,TypeError,KeyError):
                continue
            for index,message in enumerate(messages[oi+1:],oi+1):
                content=message.get('content')
                if (message.get('role')!='user' or not isinstance(content,list) or len(content)!=2
                        or content[0]!=dict(type='text',text=f'Raw runtime image observation for {identity}.')
                        or content[1].get('type')!='image_url'):
                    continue
                path=f'$.messages[{index}].content[1]'
                if not any(p==path and actual==data for p,_,actual,_ in extract_images(request['document'])):
                    continue
                proof=dict(image_ids=[identity],identity_route='byte_identical',transformation=dict(
                    verification='source_bound_original_sha256_exact',source_binding='canonical_runtime_chat_image_view_exact',
                    payload_sha256=digest(data),original_sha256=digest(data),original_image_id=identity,
                    runtime_sequence=event['sequence'],runtime_timestamp=event['timestamp'],
                    producer_request_id=producer['id'],producer_tool_id=tool['id'],
                    producer_response_sha256=producer['response_sha256'],forwarded_request_id=request['id'],
                    forwarded_request_sha256=request['request_sha256'],forwarded_receipt_json_path=f'$.messages[{oi}]',
                    forwarded_source_label_json_path=f'$.messages[{index}].content[0]'))
                key=(request['id'],path)
                if key in proven and proven[key].get('image_ids')!=[identity]:
                    proven[key]={}
                elif key not in proven:
                    proven[key]=proof
    return {k:v for k,v in proven.items() if v}


def _wire_match(requests, identity, name, arguments):
    matches = [(r, t) for r in requests for t in r['response']['tools']
               if t.get('id') == identity]
    if len(matches) != 1:
        return None
    request, tool = matches[0]
    if (not request['success'] or tool.get('name') != name
            or tool.get('input') != arguments):
        return None
    return request, tool


def _paired(root, requests):
    """Yield only ordered and unique call/result pairs in runner-owned logs."""
    root = Path(root)
    path = root / 'claude.stream.jsonl'
    if path.is_file():
        raw = path.read_bytes()
        calls, replies = defaultdict(list), defaultdict(list)
        for index, line in enumerate(raw.decode().splitlines(), 1):
            event = json.loads(line)
            if event.get('type') not in {'assistant', 'user'}:
                continue
            for node in event.get('message', {}).get('content', []):
                if not isinstance(node, dict):
                    continue
                if event['type'] == 'assistant' and node.get('type') == 'tool_use':
                    calls[node.get('id')].append((index, event, node))
                if event['type'] == 'user' and node.get('type') == 'tool_result':
                    replies[node.get('tool_use_id')].append((index, event, node))
        for identity, group in calls.items():
            results = replies.get(identity, [])
            if len(group) != 1 or len(results) != 1:
                continue
            ci, call, tool = group[0]
            ri, result, node = results[0]
            if (ci >= ri or not call.get('session_id')
                    or call['session_id'] != result.get('session_id')
                    or node.get('is_error') is True
                    or result.get('tool_use_result', {}).get('interrupted') is True):
                continue
            matched = _wire_match(requests, identity, tool.get('name'), tool.get('input'))
            if matched:
                yield path, raw, matched[0], identity, ci, ri, node.get('content', ''), result.get('timestamp')
    path = root / 'native-session-events.jsonl'
    if path.is_file():
        raw = path.read_bytes()
        calls, replies = defaultdict(list), defaultdict(list)
        for index, line in enumerate(raw.decode().splitlines(), 1):
            wrapper = json.loads(line)
            if wrapper.get('type') != 'deepseek.native_session_event':
                continue
            event = wrapper.get('native_event', {})
            data = event.get('data', {})
            if event.get('type') == 'tool/call':
                calls[data.get('callId')].append((index, wrapper, event))
            if event.get('type') == 'tool/result':
                message = data.get('message', {})
                replies[message.get('toolCallId')].append((index, wrapper, event))
        for identity, group in calls.items():
            results = replies.get(identity, [])
            if len(group) != 1 or len(results) != 1:
                continue
            ci, cw, call = group[0]
            ri, rw, result = results[0]
            cd, rd = call['data'], result['data']
            message = rd['message']
            if (ci >= ri or cw.get('source_file') != rw.get('source_file')
                    or call.get('seq') not in result.get('sourceEventSeqs', [])
                    or message.get('isError') is True
                    or message.get('source', {}).get('callId') != identity
                    or cd.get('step') != rd.get('step') or cd.get('turn') != rd.get('turn')):
                continue
            try:
                arguments = json.loads(cd['arguments'])
            except (ValueError, TypeError, KeyError):
                continue
            matched = _wire_match(requests, identity, cd.get('name'), arguments)
            if matched:
                yield path, raw, matched[0], identity, ci, ri, message.get('content', []), result['time'] / 1000


def native_results(root, requests):
    from evaluation.camact_eval.visual_capture import _text
    rows = _original_results(root, requests)
    for path, raw, request, identity, ci, ri, output, timestamp in _paired(root, requests):
        rows.append(dict(request_id=request['id'], native_tool_id=identity,
            native_events_path=str(path.resolve()), native_events_sha256=digest(raw),
            native_call_line=ci, native_result_line=ri, native_result_timestamp=timestamp,
            command_sha256=digest(json.dumps(next(t['input'] for t in request['response']['tools']
                if t['id'] == identity), sort_keys=True).encode()),
            output=_text(output)))
    return rows


def install():
    global _installed
    if not _installed:
        runtime_original.original_payloads = chat_original_payloads
        recovery.terminal_native_results = native_results
        _installed = True
