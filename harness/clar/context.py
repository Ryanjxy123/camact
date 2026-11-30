"""Append small guidance/feedback to the complete canonical history."""
import json

from harness.clar.history import validate_history, image_parts
from harness.clar.io import object_sha
from .config import GUIDANCE


class ActiveContext:
    def __init__(self, config, state, trace, initial_length):
        if config.compact:
            raise ValueError('CLAR keeps the full conversation')
        self.state, self.trace = state, trace
        self.initial_length = initial_length
        self.deliveries = set()

    def project(self, history, turn, max_turns):
        validate_history(history)
        active = list(history)
        active.insert(self.initial_length, {'role': 'user', 'content': [{'type': 'text', 'text': GUIDANCE}]})
        active.append({'role': 'user', 'content': [{'type': 'text',
            'text': 'CLAR internal observation/progress feedback; judgments remain fallible:\n' +
                    json.dumps(self.state.feedback(max_turns - turn + 1), ensure_ascii=False, separators=(',', ':'))}]})
        self.deliveries = {item.get('result', {}).get('result', {}).get('image_id') for item in history
            if item.get('role') == 'tool' and item.get('name') in {'image_view', 'inspect_image'}
            and item.get('result', {}).get('ok')
            and any(b.get('type') == 'image_url' for b in item.get('content', []) if isinstance(b, dict))}
        self.deliveries.discard(None)
        validate_history(active)
        self.trace.diagnostic('active_context', turn=turn, source_messages=len(history), active_messages=len(active),
            source_image_parts=image_parts(history), retained_image_parts=image_parts(active), removed_historical_image_parts=0,
            active_json_bytes=len(json.dumps(active, ensure_ascii=False).encode()),
            full_json_bytes=len(json.dumps(history, ensure_ascii=False).encode()),
            source_history_sha256=object_sha(history), active_history_sha256=object_sha(active), context_compression=False)
        return active

    def delivered(self, turn):
        self.state.delivered(self.deliveries, turn)
