"""Physical Judge instrumentation around the unchanged canonical formal scorer."""
from pathlib import Path
import json
import os
import sys
import time
from uuid import uuid4

if __package__ in {None, ''}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from harness.camroll.common import bootstrap, now
bootstrap()


def main():
    from harness.camroll.clients import Ledger, usage_from_payload
    from harness.baseline.visual_wire import capture_json_http
    from benchmark.evaluator.judge import SemanticJudge, JudgeSettings
    from harness.camroll.provider import Circuit, CircuitOpen
    output = Path(sys.argv[sys.argv.index('--output') + 1])
    settings = JudgeSettings.from_environment()
    if settings:
        ledger = Ledger(output.parent / 'judge_requests.jsonl',
                        {'phase': 'online', 'session_id': str(output.parent), 'attempt_id': str(output.parent)},
                        (settings.api_key,))
        original_evaluate, original_request = SemanticJudge.evaluate, SemanticJudge._request
        def evaluate(self, **kwargs):
            self._camroll_logical = uuid4().hex
            self._hippo_judge_attempts = []
            identity = {'logical_request_id': self._camroll_logical, 'model_role': 'judge', 'model_name': self.settings.model}
            ledger.append({**identity, 'event': 'logical_started', 'timestamp': now()})
            try:
                value = original_evaluate(self, **kwargs)
            except BaseException:
                ledger.append({**identity, 'event': 'logical_finished', 'status': 'error', 'timestamp': now()})
                raise
            ledger.append({**identity, 'event': 'logical_finished', 'status': 'success', 'timestamp': now()})
            return value
        circuit = Circuit(settings.api_base + '/' + settings.model + '/judge')
        def request(self, body):
            from benchmark.evaluator.judge import JudgeInfrastructureError
            try:
                circuit.update()
            except CircuitOpen:
                raise JudgeInfrastructureError('provider_circuit_open') from None
            started, error = time.monotonic(), None
            ident = uuid4().hex
            wire = output.parent / 'judge_wire.jsonl'
            offset = wire.stat().st_size if wire.exists() else 0
            try:
                with capture_json_http(wire, self.settings.api_base + '/chat/completions',
                                       self.settings.api_key, component='judge_model'):
                    return original_request(self, body)
            except BaseException as exc:
                error = type(exc).__name__
                raise
            finally:
                circuit.update(success=error is None)
                rows = []
                if wire.exists():
                    with wire.open() as stream:
                        stream.seek(offset)
                        rows = [json.loads(line) for line in stream if line.strip()]
                completed = [r for r in rows if r.get('capture_stage') == 'completed']
                row = completed[-1] if completed else {}
                ledger.append({'event': 'http_attempt', 'logical_request_id': self._camroll_logical,
                    'model_role': 'judge', 'model_name': self.settings.model, 'http_attempt_id': ident,
                    'retry_of': self._hippo_judge_attempts[-1] if self._hippo_judge_attempts else None,
                    'retry_index': len(self._hippo_judge_attempts),
                    'status': 'error' if error else 'success', 'error': error,
                    'http_status': row.get('http_status'), 'timestamp': now(), 'completed_at': now(),
                    'request_sha256': row.get('request_sha256'), 'response_sha256': row.get('response_sha256'),
                    'source_wire_request_id': row.get('request_id'), 'source_wire': str(wire),
                    'latency_seconds': time.monotonic() - started, **usage_from_payload(row.get('response_body', ''))})
                self._hippo_judge_attempts.append(ident)
        from harness.hipporag2.admission import request_slot
        from harness.hipporag2.resources import DiskGuard
        from harness.hipporag2.config import load
        config = load(os.environ['HIPPO_RAG_CONFIG'], credentials=False)
        def admitted_request(self, body):
            if os.environ.get('CAMROLL_JUDGE_RESPONSE_SCHEMA') == '1':
                from harness.camroll.judge_schema import constrain
                body = constrain(body)
            DiskGuard(config).wait()
            with request_slot(config, 'qwen', output.parent):
                return request(self, body)
        SemanticJudge.evaluate, SemanticJudge._request = evaluate, admitted_request
    from harness.hipporag2.readonly import install
    install()
    from harness.common.score_run import main as canonical_main
    return canonical_main()


if __name__ == '__main__':
    raise SystemExit(main())
