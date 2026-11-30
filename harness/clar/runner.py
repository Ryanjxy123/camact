"""CLAR-only hooks around the unchanged canonical Agent/tool/Simulator loop."""
from contextlib import contextmanager
from dataclasses import replace
import os
import time
from pathlib import Path
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from harness.clar import observer as original
from harness.clar.io import Trace, object_sha
from harness.clar.config import ClarConfig
from harness.clar.context import ActiveContext
from harness.clar.evidence import EvidenceState, incomplete_working_note, public_text


def adapt_turn(turn, state, trace, number, declared_names):
    """Do not let explicit internal data become a tool or a public final reply.

    Returning an empty no-call turn uses the canonical bounded stall handling.
    There are no hidden generations, added turns, synthetic tool calls or finish.
    """
    calls, reasons = [], []
    for call in turn.tool_calls:
        if call.name in {'clar', 'evidence_update'} and call.name not in declared_names:
            note = call.arguments.get('evidence_update', call.arguments)
            state.apply_update(note, number)
            reasons.append('undeclared_internal_note_call_removed')
            continue
        if call.name == 'finish':
            final = call.arguments.get('final_response', '')
            if isinstance(final, str):
                cleaned = public_text(final)
                if incomplete_working_note(final) or final.strip() and not cleaned.strip():
                    reasons.append('internal_note_is_not_a_finish')
                    continue
                if cleaned != final:
                    call = replace(call, arguments={**call.arguments, 'final_response': cleaned})
        calls.append(call)
    text = public_text(turn.text)
    if incomplete_working_note(text):
        text = ''
        reasons.append('incomplete_internal_note')
    elif turn.text.strip() and not text.strip() and not calls:
        reasons.append('internal_note_only')
    if not calls and not text.strip() and turn.raw_finish_reason == 'length':
        reasons.append('truncated_without_public_output_or_native_call')
    if text != turn.text or calls != turn.tool_calls or reasons:
        event = {'turn': number, 'reasons': reasons or ['working_delta_kept_internal'],
            'native_tool_calls_retained': [c.name for c in calls],
            'original_text_sha256': object_sha(turn.text),
            'recovery': 'canonical_next_turn_or_two_consecutive_stalls; all usage and turns count'}
        state.recovery_events.append(event)
        trace.diagnostic('protocol_recovery', **event)
        return replace(turn, text=text, tool_calls=calls)
    return turn


class ClarSession(original.ClarSession):
    def __init__(self, environment, config):
        self.environment, self.config = environment, config
        self.trace = Trace(environment.session_dir / 'clar')
        self.state = EvidenceState(environment.initial_message['content'], self.trace)
        self.context = ActiveContext(config, self.state, self.trace, len(environment.initial_messages()))
        self.seen_history, self.generated = 0, 0
        self.started = float(os.environ.get('CAMACT_CLAR_TASK_START_MONOTONIC', time.monotonic()))
        self.timeout = float(os.environ.get('CAMACT_CLAR_TASK_TIMEOUT_SECONDS', '1800'))
        self.latencies = []
        self.trace.event('initial_public_context', context=environment.agent_context(), config=config.document())

    def complete(self, adapter, *, system_prompt, history, tools):
        elapsed = time.monotonic() - self.started
        self.state.budget = {'used_agent_turns': self.environment.agent_turns,
            'max_agent_turns': self.environment.max_agent_turns, 'elapsed_task_seconds': round(elapsed, 1),
            'remaining_task_seconds': round(max(0, self.timeout - elapsed), 1),
            'task_timeout_seconds': self.timeout,
            'recent_request_mean_seconds': round(sum(self.latencies[-3:]) / len(self.latencies[-3:]), 2) if self.latencies else None}
        started = time.monotonic()
        turn = super().complete(adapter, system_prompt=system_prompt, history=history, tools=tools)
        latency = time.monotonic() - started
        self.latencies.append(latency)
        number = self.environment.agent_turns + 1
        result = adapt_turn(turn, self.state, self.trace, number,
                            {t['function']['name'] for t in tools})
        self.trace.event('loop_response', turn=number, text=result.text,
            tool_calls=[{'id': c.id, 'name': c.name, 'arguments': c.arguments} for c in result.tool_calls],
            original_finish_reason=turn.raw_finish_reason, request_elapsed_seconds=latency)
        self.save()
        return result


@contextmanager
def installed(config=None):
    config = config or ClarConfig()
    with original.installed(config, ClarSession) as sessions:
        from services.runtime_environment import RuntimeEnvironment
        record = RuntimeEnvironment.record_assistant_message

        def public_record(environment, content):
            text = public_text(content)
            if text.strip() and not incomplete_working_note(text):
                return record(environment, text)

        RuntimeEnvironment.record_assistant_message = public_record
        try:
            yield sessions
        finally:
            RuntimeEnvironment.record_assistant_message = record


def main(argv=None):
    from harness.baseline import observed_runner
    with installed():
        return observed_runner.main(argv)


if __name__ == '__main__':
    main()
