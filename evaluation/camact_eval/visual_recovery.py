"""Additional exact proofs for unresolved captures; never repair model decisions.

The normal reader remains authoritative whenever its active gates resolve.
These proofs require original runner telemetry and exact bytes, not labels or
visual similarity. No captured Agent command is executed.
"""
from __future__ import annotations

import json
from pathlib import Path
import shlex

from .visual_provenance import ImageProvenance, digest, source_hash


def terminal_native_results(root, requests):
    """Bind final CLI receipts when no later inference can carry tool results."""
    path = Path(root) / 'native-events.json'
    if not path.is_file():
        return []
    events = json.loads(path.read_text())
    if not isinstance(events, list):
        return []
    starts = {}
    for i, event in enumerate(events):
        item = event.get('item', {})
        if event.get('type') == 'item.started' and item.get('type') == 'command_execution':
            starts.setdefault(item.get('id'), []).append((i, item))
    results = []
    for i, event in enumerate(events):
        item = event.get('item', {})
        if (event.get('type') != 'item.completed' or item.get('type') != 'command_execution'
                or item.get('exit_code') != 0 or item.get('status') != 'completed'):
            continue
        paired = starts.get(item.get('id'), [])
        if (len(paired) != 1 or paired[0][0] >= i
                or paired[0][1].get('command') != item.get('command')):
            continue
        try:
            wrapper = shlex.split(item['command'])
        except (ValueError, KeyError):
            continue
        if len(wrapper) != 3 or wrapper[:2] != ['/usr/bin/bash', '-lc']:
            continue
        matches = [(request, tool) for request in requests if request.get('success')
            for tool in request['response']['tools'] if tool.get('name') == 'exec_command'
            and tool.get('input', {}).get('cmd') == wrapper[2]]
        if len(matches) != 1:
            continue
        request, tool = matches[0]
        identity = tool.get('id')
        if not identity or sum(t.get('id') == identity for r in requests
                              for t in r['response']['tools']) != 1:
            continue
        results.append(dict(request_id=request['id'], native_tool_id=identity,
            command_sha256=digest(wrapper[2].encode()), event_index=i,
            native_item_id=item['id'], native_events_path=str(path.resolve()),
            native_events_sha256=digest(path.read_bytes()),
            output=item.get('aggregated_output', '')))
    return results


def terminal_receipt_link(requests, decision, tool, event):
    from .visual_capture import _precedes, _receipt_in_result
    if _precedes(decision.get('started_at'), event.get('timestamp')) is not True:
        return None
    matches = []
    for row in decision.get('_terminal_native_results', []):
        if row['request_id'] != decision['id'] or row['native_tool_id'] != tool.get('id'):
            continue
        receipt = _receipt_in_result({'output':row['output']}, event)
        if receipt is not None:
            matches.append({k:v for k,v in row.items() if k != 'output'} |
                {'route':'runner_native_terminal_receipt',
                 'receipt_sha256':digest(json.dumps(receipt, sort_keys=True).encode())})
    return matches[0] if len(matches) == 1 else None


class RecoveryImageProvenance(ImageProvenance):
    def __init__(self, originals, recipes=(), required=None, *, requests=(), reject_contact_sheets=False):
        super().__init__(originals, recipes, required)
        self.requests = requests
        self.reject_contact_sheets = reject_contact_sheets

    def _native_exact(self, data, context, bound_sources):
        if not bound_sources:
            import io
            from PIL import Image
            with Image.open(io.BytesIO(data)) as image:
                candidates = set(self.candidates(image.convert('RGB')))
            # A full-frame native conversion cannot explain an unrelated
            # canvas. Avoid replaying every source for such payloads; an
            # unsupported canvas stays unresolved until an exact proof exists.
            if not candidates or (self.required is not None and not candidates & self.required):
                return None
        return super()._native_exact(data, context, bound_sources)

    def resolve(self, data, *, bound_sources=(), native_context=None):
        from .visual_native_exact import _checked_context
        bound = set(bound_sources)
        if (len(bound) == 1 and native_context and _checked_context(native_context)):
            name = next(iter(bound))
            if name in self.keys and source_hash(self.keys[name]) == digest(data):
                return {'image_ids':[name], 'identity_route':'byte_identical',
                    'transformation':{'verification':'source_bound_original_sha256_exact',
                        'original_sha256':digest(data), 'payload_sha256':digest(data),
                        'source_image_id':name, 'source_binding':'native_tool_result_current_album_exact',
                        'capture_binding':native_context,
                        'same_byte_album_candidates':self.hashes[digest(data)]}}
        if native_context:
            if self.reject_contact_sheets:
                from .visual_ffmpeg_exact import reject_contact_sheet
                negative = reject_contact_sheet(data, native_context, self.requests)
                if negative:
                    return negative
            from .visual_ffmpeg_exact import prove
            try:
                proof = prove(data, native_context, self.requests, self.originals, self.required)
            except (OSError, ValueError):
                proof = None
            if proof:
                return proof
        # A truncated, unrelated generated grid must not discard a later valid
        # original input. Its own identity stays unknown; no lenient decode.
        try:
            result = super().resolve(data, bound_sources=bound_sources,
                                     native_context=native_context)
        except (OSError, ValueError) as exc:
            return {'image_ids':[], 'identity_route':'unresolved',
                    'provenance_reason':'image_payload_not_decodable',
                    'decode_error':f'{type(exc).__name__}: {exc}'}
        if result.get('image_ids'):
            return result
        # The existing native codec mechanism already permits a unique trusted
        # source despite same-byte album copies. Cover its no-encoding branch
        # with the exact original byte hash, under the same context checks.
        return result
