"""Observable progress only: no filesystem, private task, evaluator or GT access."""
from __future__ import annotations

import copy
from dataclasses import asdict
import json
import re

from harness.clar.frontier import EvidenceState as OriginalState, image_names, NOTES
from harness.clar.io import object_sha


def is_read_operation(name):
    """POST transport does not establish a write: use public operation semantics."""
    parts = set(name.split('_'))
    read = {'get', 'list', 'search', 'lookup', 'view', 'inspect', 'availability'}
    write = {'send', 'create', 'update', 'add', 'remove', 'delete', 'publish', 'book',
             'write', 'cancel', 'reserve', 'set', 'rename', 'reorder', 'move', 'replace', 'confirm'}
    return bool(parts & read) and not bool(parts & write)


def updates(text):
    """Return exact spans of explicit Agent deltas; ordinary JSON/prose is untouched."""
    found = []
    for match in NOTES.finditer(text):
        try:
            value = json.loads(match.group(1))
        except ValueError:
            continue
        if isinstance(value, dict):
            found.append((match.start(), match.end(), value))
    decoder = json.JSONDecoder()
    for match in re.finditer(r'\{\s*"evidence_update"\s*:', text):
        if any(start <= match.start() < end for start, end, _ in found):
            continue
        try:
            value, length = decoder.raw_decode(text[match.start():])
        except ValueError:
            continue
        if isinstance(value, dict) and isinstance(value.get('evidence_update'), dict):
            found.append((match.start(), match.start() + length, value['evidence_update']))
    return sorted(found)


def public_text(text):
    value = text
    for start, end, _ in reversed(updates(text)):
        value = value[:start] + value[end:]
    return value.strip() if value != text else text


def incomplete_working_note(text):
    stripped = text.lstrip()
    return (stripped.startswith('<clar>') and '</clar>' not in stripped
            or bool(re.match(r'\{\s*"evidence_update"\s*:', stripped)) and not updates(text))


class EvidenceState(OriginalState):
    def __init__(self, public_goal, trace):
        super().__init__(public_goal, trace)
        self.action_goal = public_goal
        self.conversation_constraints = []
        self.budget = {}
        self.last_tools = []
        self.recovery_events = []
        self.revision_turn = 0
        self.update_count = 0
        self.last_feedback_revision = -1
        self.duplicate_searches = 0
        self.reference_errors = []
        self.readback_receipts = []

    def candidate(self, image):
        fresh = image not in self.frontier
        candidate = super().candidate(image)
        if fresh:
            candidate.match_status = 'unseen'
        return candidate

    def observe_user(self, content, turn=0):
        turn = turn or self.budget.get('used_agent_turns', 0) + 1
        super().observe_user(content)
        if content.strip():
            self.conversation_constraints.append({'revision': self.public_context_revision,
                'turn': turn, 'content': content, 'source': 'actual_user_or_simulator'})
            self.revision_turn = turn
            self.readiness = 'review'
            # Evidence, judgments and persisted actions remain intact. They need review,
            # not a reset or a claim that the new request has already been fulfilled.
            self.update_count += 1

    def observe_tool(self, name, arguments, response, turn):
        super().observe_tool(name, arguments, response, turn)
        result = response.get('result', {})
        self.last_tools.append({'tool': name, 'turn': turn, 'ok': response.get('ok')})
        if name == 'album_search' and response.get('ok') and self.searches:
            event = self.searches[-1]
            signature = {k: arguments.get(k, '') for k in
                         ['query', 'location', 'start_date', 'end_date']}
            signature = {k: v.strip().casefold() if isinstance(v, str) else v for k, v in signature.items()}
            event.update(intent=signature, public_context_revision=self.public_context_revision,
                         offset=arguments.get('offset', 0))
            event['duplicate'] = any(s.get('intent') == signature and s.get('offset') == event['offset']
                and s.get('public_context_revision') == self.public_context_revision for s in self.searches[:-1])
            self.duplicate_searches += int(event['duplicate'])
        if name in {'image_view', 'inspect_image'} and not response.get('ok'):
            requested = arguments.get('image_id', arguments.get('image'))
            self.reference_errors.append({'requested': requested, 'known_mapping': self.aliases.get(requested),
                                          'turn': turn})
        # Only actual result mappings are retained. No dispatch argument is rewritten.
        if response.get('ok') and isinstance(result, dict):
            mapping = result.get('image_refs', {})
            for alias, image in mapping.items() if isinstance(mapping, dict) else []:
                if isinstance(alias, str) and isinstance(image, str):
                    self.aliases[alias] = image
        self.update_count += 1

    def delivered(self, images, turn):
        super().delivered(images, turn)
        for image in images:
            candidate = self.frontier.get(image)
            if candidate and candidate.inspected and candidate.match_status == 'unseen':
                candidate.match_status = 'inspected'

    def observe_action(self, name, arguments, response, turn):
        if is_read_operation(name):
            event = {'tool': name, 'turn': turn, 'ok': response.get('ok'),
                     'arguments': copy.deepcopy(arguments), 'result': copy.deepcopy(response.get('result'))}
            self.readback_receipts.append(event)
            self.trace.diagnostic('business_read_observation', **event)
            return
        super().observe_action(name, arguments, response, turn)
        event = self.actions[-1]
        result = copy.deepcopy(response.get('result'))
        event.update(arguments=copy.deepcopy(arguments), receipt=result,
            persisted=response.get('ok') is True, public_context_revision=self.public_context_revision,
            status='persisted' if response.get('ok') is True else 'failed',
            argument_sha256=object_sha(arguments))
        event['same_successful_write_previously_seen'] = any(a.get('ok') and a['tool'] == name
            and a.get('argument_sha256') == event['argument_sha256'] for a in self.actions[:-1])
        self.trace.diagnostic('action_progress', **event)
        self.update_count += 1

    def model_note(self, text, turn, *, retrieval=True):
        for _, _, note in updates(text):
            self.apply_update(note, turn)

    def apply_update(self, note, turn):
        if not isinstance(note, dict):
            return
        # Reuse v1's inspected-pixel guard and candidate transition implementation.
        candidate_note = {k: v for k, v in note.items() if k in {'candidates'}}
        if 'image_id' in note and 'candidates' not in candidate_note:
            candidate_note['candidates'] = [note]
        if candidate_note:
            super().model_note('<clar>' + json.dumps(candidate_note) + '</clar>', turn, retrieval=False)
        self._requirements(note, turn)
        self.update_count += 1

    def _requirements(self, note, turn):
        fields = {'requirements', 'action_goal', 'resolved_constraints', 'unresolved_constraints'}
        if fields.intersection(note):
            self.plan_context_revision = self.public_context_revision
        for key in ['action_goal', 'next_reason']:
            if isinstance(note.get(key), str):
                setattr(self, key, note[key])
        for key in ['resolved_constraints', 'unresolved_constraints', 'missing_evidence']:
            if isinstance(note.get(key), list):
                setattr(self, key, copy.deepcopy(note[key]))
        if isinstance(note.get('readiness'), str) and note['readiness'] in {'acquire', 'clarify', 'act', 'verify', 'done'}:
            self.readiness = note['readiness']
        entries = note.get('requirements', [])
        entries = [r for r in entries if isinstance(r, dict) and isinstance(r.get('role'), str)] if isinstance(entries, list) else []
        for item in entries:
            role = item['role']
            duplicate_role = sum(r['role'] == role for r in entries) > 1
            identifier = role + ':' + object_sha(item.get('description', ''))[:12] if duplicate_role else role
            previous = self.requirements.get(identifier, {})
            proposed = item.get('images', previous.get('images', []))
            images = [self.aliases.get(i, i) for i in proposed if isinstance(i, str)] if isinstance(proposed, list) else []
            observed = [i for i in images if i in self.frontier and self.frontier[i].inspected]
            kind = item.get('kind', previous.get('kind', 'visual' if images else 'constraint'))
            status = item.get('status', previous.get('status', 'uncertain'))
            # "matched" was emitted in real B1 requirements despite the old schema.
            if status == 'matched':
                status = 'satisfied'
            if not isinstance(status, str) or status not in {'missing', 'uncertain', 'satisfied'}:
                status = 'uncertain'
            if status == 'satisfied' and ((kind == 'visual' and not images) or len(observed) != len(images)):
                status = 'uncertain'
            self.requirements[identifier] = {'role': role, 'description': item.get('description', previous.get('description', '')),
                'kind': kind, 'images': observed, 'status': status, 'source': f'agent_judgment_turn_{turn}',
                'public_context_revision': self.public_context_revision,
                'epistemic_status': 'agent_judgment_not_ground_truth'}
        selected = note.get('selected_images')
        if isinstance(selected, list):
            selected = {self.aliases.get(i, i) for i in selected if isinstance(i, str)}
            for image, candidate in self.frontier.items():
                candidate.selected = image in selected
        self.trace.diagnostic('action_readiness', turn=turn, readiness=self.readiness,
            requirements=list(self.requirements.values()), missing=self.missing_evidence,
            unresolved_constraints=self.unresolved_constraints, enforcement='soft_guidance_only')

    def progress(self):
        successful = [a for a in self.actions if a.get('persisted')]
        if not self.actions:
            return 'not_yet_called'
        if not self.actions[-1].get('ok'):
            return 'last_call_failed'
        if successful and successful[-1]['public_context_revision'] < self.public_context_revision:
            return 'persisted_before_latest_user_constraints; review adjustment'
        return 'persisted; verify receipt and complete remaining requested steps'

    def feedback(self, remaining_turns):
        pending = [r for r in self.requirements.values() if r['status'] != 'satisfied']
        inspected = [i for i, c in self.frontier.items() if c.inspected]
        recent_inspected = sorted(inspected, key=lambda i: max(self.frontier[i].inspected_turns or [0]), reverse=True)
        signals = []
        if self.public_context_revision > self.last_feedback_revision and self.conversation_constraints:
            signals.append('New user constraints: update the current goal; preserve valid evidence and prior writes, correct only what changed.')
        if self.searches and self.searches[-1]['empty']:
            signals.append('Empty metadata search: visual synonyms are not new metadata; use an actual place/date clue or browse/inspect the retained frontier.')
        if self.searches and self.searches[-1].get('duplicate'):
            signals.append('This exact metadata page was already searched under the same user constraints; identify what new information another call would add.')
        if self.requirements and not pending and not self.unresolved_constraints:
            signals.append('Agent-reported requirements are satisfied: prioritize the requested business action or its read-only verification.')
        if inspected and not self.actions:
            signals.append('Pixels are available. Check the remaining roles and user choices; if sufficient, turn selected evidence into the requested action.')
        if self.actions:
            signals.append('Use actual action receipts below; a persisted write does not establish correctness under later corrections. Avoid an identical non-idempotent write.')
        if self.budget.get('remaining_task_seconds', 1800) < 600 or remaining_turns < 10:
            signals.append('Budget is getting tight: focus on missing essential roles/choices, required writes and verification; do not guess or lower evidence standards.')
        if self.reference_errors and self.reference_errors[-1]['turn'] >= self.budget.get('used_agent_turns', 0) - 1:
            signals.append('A view reference failed. Use an exact issued page-prefix label or returned raw filename from history; no references are auto-repaired.')
        self.last_feedback_revision = self.public_context_revision
        recent = []
        for image in recent_inspected[:12]:
            c = self.frontier[image]
            recent.append({'image': image, 'status': c.match_status, **({'roles': c.role_assignment} if c.role_assignment else {}),
                **({'fact': c.summary} if c.summary else {}), **({'selected': True} if c.selected else {})})
        # These are display windows only. The complete frontier, queries, receipts and
        # full original history remain available; no candidate is removed or gated.
        result = {'action_goal': self.action_goal, 'requirements': list(self.requirements.values()),
            'unresolved_requirements': [r['role'] for r in pending],
            'unresolved_constraints': self.unresolved_constraints,
            'latest_user_constraints': self.conversation_constraints[-1] if self.conversation_constraints else None,
            'required_action_status': self.progress(),
            'remaining_budget': {**self.budget, 'remaining_agent_turns': remaining_turns},
            'candidate_frontier': {'total': len(self.frontier), 'inspected': len(inspected),
                'uninspected': len(self.frontier) - len(inspected), 'recent_inspected': recent,
                'all_candidates_retained_in_full_history_and_state': True},
            'recent_searches': [{k: s[k] for k in ['arguments', 'empty', 'total', 'duplicate'] if k in s}
                                for s in self.searches[-3:]],
            'recent_action_receipts': [{k: a[k] for k in ['tool', 'turn', 'ok', 'images', 'receipt', 'public_context_revision']}
                                      for a in self.actions[-3:]],
            'signals': signals}
        if self.recovery_events:
            result['protocol_recovery'] = self.recovery_events[-1]
        self.trace.diagnostic('retrieval_strategy', **result)
        return result

    def document(self):
        return {**super().document(), 'conversation_constraints': self.conversation_constraints,
            'aliases': self.aliases, 'required_action_status': self.progress(), 'remaining_budget': self.budget,
            'public_context_revision': self.public_context_revision, 'plan_context_revision': self.plan_context_revision,
            'evidence_state_updates': self.update_count, 'protocol_recoveries': self.recovery_events,
            'business_read_observations': self.readback_receipts,
            'reference_errors': self.reference_errors, 'duplicate_searches': self.duplicate_searches,
            'context_compression': False}
