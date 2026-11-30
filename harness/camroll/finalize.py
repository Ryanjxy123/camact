"""Persist a terminal Episode for one authoritative external evaluation."""
from .common import write


def execution_only(task_dir, environment, final_response, evidence):
    from benchmark.services.episode import episode_error
    try:
        submission = environment.build_submission(final_response, evidence)
        state = environment.snapshot(terminal=True)
        error = episode_error(submission, state)
        if error:
            raise ValueError(error)
        for name, value in (('submission.json', submission), ('final_state.json', state),
                            ('messages.jsonl', submission['conversation_trace']),
                            ('tool_calls.jsonl', submission['tool_calls'])):
            write(environment.session_dir / name, value)
        pending = {'status': 'pending_formal_evaluation', 'scoring_deferred': True}
        write(environment.session_dir / 'scoring_handoff.json', {
            **pending, 'task_id': submission['task_id'],
            'session_id': submission['runtime_metadata']['session_id'],
            'internal_judge_calls': 0, 'episode_validated': True})
    finally:
        environment.close()
    return {'type': 'finished', 'trajectory': str(environment.session_dir), 'evaluation': pending,
            'episode': submission, 'final_state': {k: v for k, v in state.items() if k != 'user_simulator'}
            if environment.instruction_simulator else state}
