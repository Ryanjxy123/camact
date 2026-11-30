"""Responses transport for the canonical loop's existing transcript and tools.

The loop still owns turns, tools, simulator interaction and completion. This
adapter changes only the provider representation at the HTTP boundary.
"""
from __future__ import annotations

import copy
import json

from benchmark_runner import mllm_adapter as provider


def input_content(blocks):
    if isinstance(blocks, str):
        return [{'type': 'input_text', 'text': blocks}]
    output = []
    for block in blocks:
        if block.get('type') == 'text':
            output.append({'type': 'input_text', 'text': str(block.get('text', ''))})
        elif block.get('type') == 'image_url':
            image = block['image_url']
            output.append({'type': 'input_image', 'image_url': image['url'],
                           **({'detail': image['detail']} if 'detail' in image else {})})
        else:
            raise ValueError('Unsupported canonical content block: ' + str(block.get('type')))
    return output


def parse_response(response):
    if (not isinstance(response, dict) or response.get('error')
            or response.get('status') not in {'completed', 'incomplete'}
            or not isinstance(response.get('output'), list)):
        raise provider.ProviderInfrastructureError('Invalid or failed Responses generation')
    if response['status'] == 'incomplete' and response.get('incomplete_details', {}).get('reason') != 'max_output_tokens':
        raise provider.ProviderInfrastructureError('Responses generation was interrupted')
    text, calls = [], []
    try:
        for item in response['output']:
            if item.get('type') == 'message':
                for block in item.get('content', []):
                    if block.get('type') in {'output_text', 'refusal'}:
                        value = block.get('text') if block['type'] == 'output_text' else block.get('refusal')
                        if not isinstance(value, str):
                            raise ValueError('Invalid response text')
                        text.append(value)
            elif item.get('type') == 'function_call':
                arguments = item['arguments']
                arguments = json.loads(arguments) if isinstance(arguments, str) else arguments
                if (not isinstance(arguments, dict) or not isinstance(item.get('call_id'), str)
                        or not item['call_id'] or not isinstance(item.get('name'), str) or not item['name']):
                    raise ValueError('Invalid tool call')
                calls.append(provider.ToolCall(id=item['call_id'], name=item['name'], arguments=arguments))
    except (KeyError, TypeError, ValueError, AttributeError):
        raise provider.ProviderInfrastructureError('Malformed Responses message or function call') from None
    return provider.ModelTurn(text='\n'.join(text), tool_calls=calls, usage=response.get('usage', {}),
        raw_finish_reason='length' if response['status'] == 'incomplete' else ('tool_calls' if calls else 'stop'))


def signature(text, calls):
    return (text, [(call['id'], call['name'], call['arguments']) for call in calls])


class ResponsesAdapter(provider.BaseAdapter):
    def __init__(self, config):
        super().__init__(config)
        self.outputs = []

    def build_payload(self, system_prompt, history, tools):
        items, assistant_index = [], 0
        index = 0
        while index < len(history):
            item = history[index]
            if item['role'] == 'user':
                items.append({'role': 'user', 'content': input_content(item['content'])})
            elif item['role'] == 'assistant':
                text = provider._history_assistant_text(item)
                calls = item.get('tool_calls', [])
                cached = self.outputs[assistant_index] if assistant_index < len(self.outputs) else None
                if cached and cached['signature'] == signature(text, calls):
                    # Keep provider reasoning/encrypted items alongside their
                    # original function calls, without exposing them as tools.
                    items.extend(copy.deepcopy(cached['output']))
                else:
                    if text:
                        items.append({'role': 'assistant', 'content': [{'type': 'output_text', 'text': text}]})
                    items.extend({'type': 'function_call', 'call_id': call['id'], 'name': call['name'],
                                  'arguments': json.dumps(call['arguments'], ensure_ascii=False)} for call in calls)
                assistant_index += 1
            elif item['role'] == 'tool':
                visuals = []
                while index < len(history) and history[index]['role'] == 'tool':
                    tool = history[index]
                    items.append({'type': 'function_call_output', 'call_id': tool['tool_call_id'],
                                  'output': json.dumps(tool['result'], ensure_ascii=False)})
                    if tool.get('content'):
                        visuals.append(input_content(tool['content']))
                    index += 1
                # All call results precede visual user messages, as in the
                # canonical Chat adapter. Image bytes remain native images.
                items.extend({'role': 'user', 'content': visual} for visual in visuals)
                continue
            else:
                raise ValueError('Unsupported canonical history role: ' + str(item['role']))
            index += 1
        body = {'model': self.config.model, 'instructions': system_prompt, 'input': items,
                'tools': [{'type': 'function', **tool['function'], 'strict': False} for tool in tools],
                'tool_choice': 'auto', 'store': False, 'include': ['reasoning.encrypted_content']}
        if self.config.max_output_tokens is not None:
            body['max_output_tokens'] = self.config.max_output_tokens
        return body

    def complete(self, *, system_prompt, history, tools):
        response = provider._json_request(self.config.api_base + '/responses',
            self.build_payload(system_prompt, history, tools),
            {'Authorization': 'Bearer ' + self.config.api_key}, self.config,
            component='agent_model', model_turn=1 + sum(x.get('role') == 'assistant' for x in history),
            validate_response=parse_response)
        turn = parse_response(response)
        calls = [{'id': c.id, 'name': c.name, 'arguments': c.arguments} for c in turn.tool_calls]
        self.outputs.append({'signature': signature(turn.text, calls), 'output': copy.deepcopy(response['output'])})
        return turn
