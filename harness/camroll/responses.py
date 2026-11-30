"""External OpenAI JSON/SSE decoding. Never manufacture missing model output."""
from __future__ import annotations

import json


class InvalidModelOutput(ValueError):
    pass


def documents(payload):
    if isinstance(payload, str):
        payload = payload.encode()
    try:
        value = json.loads(payload)
        return [value] if isinstance(value, dict) else []
    except (ValueError, TypeError, UnicodeDecodeError):
        result = []
        for line in (payload or b'').decode(errors='replace').splitlines():
            if line.startswith('data:') and line[5:].strip() != '[DONE]':
                try:
                    value = json.loads(line[5:])
                except ValueError:
                    continue
                if isinstance(value, dict):
                    result.append(value)
        return result


def decode(payload):
    """Join cumulative SSE deltas once, preserving the last reported Usage."""
    docs = documents(payload)
    if not docs:
        raise InvalidModelOutput('invalid_json_or_sse')
    raw = payload.encode() if isinstance(payload, str) else payload
    is_sse = any(line.startswith(b'data:') for line in raw.splitlines())
    if not is_sse:
        return docs[0]
    for line in raw.splitlines():
        if line.startswith(b'data:') and line[5:].strip() not in (b'', b'[DONE]'):
            try:
                json.loads(line[5:])
            except ValueError:
                raise InvalidModelOutput('malformed_sse_frame') from None
    result, choices = {}, {}
    for doc in docs:
        if doc.get('error'):
            raise InvalidModelOutput('upstream_stream_error')
        for key in ('id', 'model', 'created', 'usage'):
            if doc.get(key) is not None:
                result[key] = doc[key]
        for choice in doc.get('choices', []):
            index = choice.get('index', 0)
            row = choices.setdefault(index, {'index': index, 'message': {'role': 'assistant', 'content': ''},
                                              'finish_reason': None, '_calls': {}})
            message = choice.get('message') or choice.get('delta') or {}
            if isinstance(message.get('content'), str):
                row['message']['content'] += message['content']
            for call in message.get('tool_calls') or []:
                item = row['_calls'].setdefault(call.get('index', 0),
                    {'id': '', 'type': 'function', 'function': {'name': '', 'arguments': ''}})
                if call.get('id'):
                    item['id'] = call['id']
                for key in ('name', 'arguments'):
                    value = (call.get('function') or {}).get(key)
                    if isinstance(value, str):
                        item['function'][key] += value
            if choice.get('finish_reason'):
                row['finish_reason'] = choice['finish_reason']
    for row in choices.values():
        calls = row.pop('_calls')
        if calls:
            row['message']['tool_calls'] = [calls[i] for i in sorted(calls)]
    return {**result, 'object': 'chat.completion', 'choices': [choices[i] for i in sorted(choices)]}


def valid_chat(data):
    choices = data.get('choices')
    if not isinstance(choices, list) or not choices:
        raise InvalidModelOutput('empty_choices_no_model_output')
    for choice in choices:
        message = choice.get('message') or {}
        text = message.get('content')
        calls = message.get('tool_calls') or []
        if not ((isinstance(text, str) and text.strip()) or calls):
            raise InvalidModelOutput('empty_message_no_model_output')
        if not choice.get('finish_reason'):
            raise InvalidModelOutput('incomplete_model_output')
    return data


def usage(payload, embedding=False):
    docs = documents(payload)
    data = next((d for d in reversed(docs) if isinstance(d.get('usage'), dict) and d['usage']), {})
    value = data.get('usage') or {}
    def count(key):
        n = value.get(key)
        return n if type(n) is int and n >= 0 else None
    inp, out, total = count('prompt_tokens'), count('completion_tokens'), count('total_tokens')
    if embedding and inp is not None and total == inp:
        out = 0  # The embedding API explicitly reports all tokens as input.
    complete = all(n is not None for n in (inp, out, total)) and total == inp + out
    return {'input_tokens': inp, 'output_tokens': out, 'total_tokens': total,
            'usage_source': 'provider_response' if value else 'missing',
            'usage_completeness': 'complete' if complete else 'incomplete',
            'confirmed_usage': bool(value),
            'provider_response_id': next((d.get('id') for d in reversed(docs) if d.get('id')), None)}
