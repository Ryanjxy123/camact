"""CamRoll-only request adapter; canonical callers and generation settings stay intact."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import time
import urllib.error
import urllib.request
from uuid import uuid4

from .common import now, read, write
from .responses import decode, valid_chat, InvalidModelOutput


class CircuitOpen(RuntimeError):
    pass


class Circuit:
    """A shared, bounded cooldown per endpoint/model/role; no background probes."""
    def __init__(self, key, directory=None, threshold=6, cooldown=60):
        self.directory = directory or os.environ.get('CAMROLL_PROVIDER_HEALTH_DIR')
        self.key = hashlib.sha256(key.encode()).hexdigest()
        self.threshold, self.cooldown = threshold, cooldown
        self.state = {'failures': 0, 'opened_until': 0}

    def update(self, success=None):
        import fcntl
        from contextlib import nullcontext
        path = Path(self.directory) / (self.key + '.json') if self.directory else None
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
        with (path.with_suffix('.lock').open('a') if path else nullcontext()) as handle:
            if handle:
                fcntl.flock(handle, fcntl.LOCK_EX)
                self.state = read(path) if path.is_file() else self.state
            if success is None:
                if self.state['opened_until'] > time.time():
                    raise CircuitOpen('provider_circuit_open')
            else:
                self.state['failures'] = 0 if success else self.state['failures'] + 1
                if success:
                    self.state['opened_until'] = 0
                elif self.state['failures'] >= self.threshold:
                    self.state['opened_until'] = time.time() + self.cooldown
                if path:
                    write(path, {**self.state, 'updated_at': now()})


def delay(attempt, deadline=None, retry_after=None):
    seconds = min(30, max(2 ** (attempt + 1), retry_after or 0))
    if deadline is not None:
        seconds = min(seconds, max(0, deadline - time.monotonic()))
    time.sleep(seconds)


def json_request(url, body, headers, config, *, component='agent_model', model_turn=None,
                 validate_response=None, attempt_observer=None):
    from benchmark_runner import mllm_adapter as canonical
    from benchmark.services.http_compression import compress_request
    from harness.common.usage.collector import current
    from harness.common.usage.http import observe_open
    from harness.baseline.visual_wire import capture_json_http
    collector = current() if component == 'agent_model' else None
    image_transport = None
    if component == 'agent_model':
        from benchmark.services.image_transport import prepare_request
        body, image_transport = prepare_request(body)
    request_id = 'req_' + uuid4().hex
    circuit = Circuit(url + '/' + config.model + '/' + component)
    last_error = 'no_attempt'
    for attempt in range(config.retry_attempts):
        try:
            circuit.update()
        except CircuitOpen as exc:
            raise canonical.ProviderInfrastructureError(str(exc)) from None
        remaining = config.deadline - time.monotonic() if config.deadline is not None else config.timeout_seconds
        if remaining <= 0:
            raise canonical.ProviderInfrastructureError('Task deadline expired before provider request')
        payload = json.dumps(body, ensure_ascii=False).encode()
        if image_transport and len(payload) > image_transport['max_request_bytes']:
            raise canonical.ProviderInfrastructureError('Complete image request exceeds its preflight byte limit')
        wire, wire_headers, metadata = compress_request(payload, {
            'Content-Type': 'application/json', 'Accept': 'application/json',
            'User-Agent': 'CamAct-Benchmark/1.0', **headers})
        if image_transport:
            metadata['image_transport'] = image_transport
        started, started_at = time.monotonic(), now()
        if attempt_observer:
            attempt_observer(config, {'request_id': request_id, 'component': component,
                'attempt_index': attempt + 1, 'started_at': started_at}, payload)
        raw, http_status, error, result, retryable = b'', None, None, None, True
        truncated = False
        upstream_request_id = None
        try:
            request = urllib.request.Request(url, data=wire, headers=wire_headers, method='POST')
            with observe_open(collector, urllib.request.urlopen, request,
                    timeout=min(config.timeout_seconds, remaining),
                    metadata={'operation_id': request_id, 'retry_attempt': attempt, 'agent_turn_id': model_turn}) as response:
                http_status = int(getattr(response, 'status', 200) or 200)
                upstream_request_id = response.headers.get('x-request-id')
                raw = response.read()
                result = valid_chat(decode(raw))
                if validate_response:
                    validate_response(result)
                if config.deadline is not None and time.monotonic() >= config.deadline:
                    raise canonical.ProviderInfrastructureError('Task deadline expired during provider response')
        except urllib.error.HTTPError as exc:
            raw, http_status, error = exc.read(), exc.code, 'http_' + str(exc.code)
            retryable = exc.code in {408, 409, 429, 500, 502, 503, 504, 524}
        except Exception as exc:
            if isinstance(getattr(exc, 'partial', None), bytes):
                raw = exc.partial
            error = str(exc) if isinstance(exc, InvalidModelOutput) else type(exc).__name__
            truncated = getattr(exc, 'finish_reason', None) == 'length'
        event = {**metadata, 'schema_version': 'camact.provider_attempt.v1', 'request_id': request_id,
                 'task': config.task_key or os.environ.get('CAMACT_TASK_KEY'), 'component': component,
                 'model_turn': model_turn, 'attempt_index': attempt + 1, 'retry_index': attempt,
                 'started_at': started_at, 'ended_at': now(), 'latency_seconds': time.monotonic() - started,
                 'status': 'error' if error else 'succeeded', 'http_status': http_status,
                 'exception_type': error, 'exception': error, 'timeout': 'timeout' in str(error).lower(),
                 'requested_model': config.model, 'configured_model': body.get('model'),
                 'upstream_model': result.get('model') if result else None,
                 'upstream_request_id': upstream_request_id, 'response_format': 'sse' if raw.lstrip().startswith(b'data:') else 'json'}
        canonical._record_provider_attempt(config, event, payload, raw)
        circuit.update(success=error is None)
        if error is None:
            return result
        last_error = error
        if not retryable:
            break
        if attempt + 1 < config.retry_attempts:
            if truncated and component == 'simulator_model' and isinstance(body.get('max_tokens'), int):
                body = {**body, 'max_tokens': max(body['max_tokens'], min(32768, max(4096, body['max_tokens'] * 2)))}
            delay(attempt, config.deadline)
    raise canonical.ProviderInfrastructureError('provider request exhausted bounded attempts: ' + last_error)
