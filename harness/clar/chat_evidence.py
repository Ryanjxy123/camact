"""Chat source binding; no GT, model calls, wire conversion, or hash-only alias selection.

The canonical Responses reader is preserved. This additional reader proves the
same Runtime -> model call -> forwarded receipt -> labeled exact-pixel chain for
Chat messages. Existing capture integrity and episode gates remain authoritative.
"""
import hashlib
import json
from pathlib import Path
import re

RULE_VERSION = 'camact.chat-runtime-original.v1'


def _forwarded(request, tool, expected, identity, data):
    from evaluation.camact_eval.visual_capture import extract_images
    messages = request['document'].get('messages')
    if not request.get('success') or not isinstance(messages, list):
        return []
    outputs = [(i,m) for i,m in enumerate(messages) if isinstance(m,dict)
               and m.get('role') == 'tool' and m.get('tool_call_id') == tool['id']]
    if len(outputs) != 1:
        return []
    output_index, output = outputs[0]
    try:
        if json.loads(output['content']) != expected:
            return []
    except (ValueError, TypeError, KeyError):
        return []
    calls = [(i,c) for i,m in enumerate(messages) if isinstance(m,dict) and m.get('role') == 'assistant'
             for c in m.get('tool_calls',[]) if isinstance(c,dict) and c.get('id') == tool['id']]
    if len(calls) != 1 or calls[0][0] >= output_index:
        return []
    call = calls[0][1]
    if call.get('type') != 'function' or call.get('function',{}).get('name') != tool['name']:
        return []
    try:
        if json.loads(call['function']['arguments']) != tool['input']:
            return []
    except (ValueError,TypeError,KeyError):
        return []
    result = []
    for path,_,actual,_ in extract_images(request['document']):
        match = re.fullmatch(r'\$\.messages\[(\d+)\]\.content\[1\]',path)
        if actual != data or match is None:
            continue
        index = int(match[1])
        if index <= output_index or any(m.get('role') == 'assistant' for m in messages[output_index+1:index]):
            continue
        message = messages[index]
        content = message.get('content')
        if (message.get('role') != 'user' or not isinstance(content,list) or len(content) != 2
                or content[0] != {'type':'text','text':f'Raw runtime image observation for {identity}.'}
                or content[1].get('type') != 'image_url'
                or not isinstance(content[1].get('image_url'),dict)
                or content[1]['image_url'].get('detail') != 'auto'):
            continue
        result.append((path,output_index,index,content[0]['text']))
    return result


def chat_original_payloads(requests, submission, originals_root, *, episode_bound):
    if not episode_bound:
        return {}
    from evaluation.camact_eval.adapters import _task_dir
    from evaluation.camact_eval.visual_capture import _precedes
    from benchmark.evaluator.grader_projection import project_grader_inputs
    from benchmark.services import api
    from benchmark.paths import dataset_root
    task_dir = _task_dir(dataset_root(),user_id=None,task=None,task_id=submission.get('task_id'))
    originals_root = Path(originals_root).resolve()
    if task_dir is None or (api.raw_root(task_dir)/'images').resolve() != originals_root:
        return {}
    try:
        projected,_ = project_grader_inputs(task_dir,submission,submission.get('final_environment'))
    except (OSError,ValueError,TypeError,KeyError):
        return {}
    proven = {}
    for event,canonical in zip(submission['execution_trace'],projected['execution_trace']):
        if (event.get('kind'),event.get('name'),event.get('status')) != ('tool_call','image_view','succeeded'):
            continue
        identity = canonical.get('request',{}).get('image_id')
        if not isinstance(identity,str):
            continue
        try:
            source = api.image_path(task_dir,identity)
            data = source.read_bytes()
            receipt = api.inspect_image(task_dir,identity)
        except (OSError,ValueError,TypeError,KeyError):
            continue
        if source.resolve().parent != originals_root:
            continue
        digest = hashlib.sha256(data).hexdigest()
        if event['request']['image_id'] != identity:
            receipt = {**receipt,'image_ref':event['request']['image_id']}
        observation = {'image_id':identity,'media_type':receipt['media_type'],'bytes':len(data),'sha256':digest}
        if event.get('response') != receipt or event.get('image_observation') != observation:
            continue
        producers = [(r,t) for r in requests if r['success'] and
            _precedes(r.get('completed_at'),event.get('timestamp')) is True
            for t in r['response']['tools'] if t.get('name')=='image_view' and t.get('input')==event['request']]
        if producers:
            latest = max(r['sequence'] for r,_ in producers)
            producers = [(r,t) for r,t in producers if r['sequence']==latest]
        if len(producers)!=1 or not producers[0][1].get('id'):
            continue
        producer,tool=producers[0]
        expected={'ok':True,'tool':'image_view','result':receipt}
        for request in requests:
            if request['sequence']<=producer['sequence'] or _precedes(event.get('timestamp'),request.get('started_at')) is not True:
                continue
            for path,output_index,image_index,label in _forwarded(request,tool,expected,identity,data):
                proof={'image_ids':[identity],'identity_route':'byte_identical','transformation':{
                    'verification':'source_bound_original_sha256_exact',
                    'source_binding':'canonical_runtime_image_view_exact','evidence_rule_version':RULE_VERSION,
                    'payload_sha256':digest,'original_sha256':digest,'original_image_id':identity,
                    'runtime_sequence':event['sequence'],'runtime_timestamp':event['timestamp'],
                    'producer_request_id':producer['id'],'producer_tool_id':tool['id'],
                    'producer_response_sha256':producer['response_sha256'],
                    'forwarded_request_id':request['id'],'forwarded_request_sha256':request['request_sha256'],
                    'forwarded_receipt_json_path':f'$.messages[{output_index}]',
                    'forwarded_source_label_json_path':f'$.messages[{image_index}].content[0]',
                    'forwarded_source_label':label}}
                key=(request['id'],path)
                if key in proven and proven[key].get('image_ids')!=[identity]:
                    proven[key]={}
                elif key not in proven:
                    proven[key]=proof
    return {k:v for k,v in proven.items() if v}


def install():
    from evaluation.camact_eval import visual_runtime_original as original
    previous=original.original_payloads
    def combined(requests,submission,originals_root,*,episode_bound):
        result=previous(requests,submission,originals_root,episode_bound=episode_bound)
        extra=chat_original_payloads(requests,submission,originals_root,episode_bound=episode_bound)
        for key,proof in extra.items():
            if key in result and result[key]!=proof:
                result.pop(key)
            else:
                result[key]=proof
        return result
    original.original_payloads=combined
