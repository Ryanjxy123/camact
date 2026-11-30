"""Transport/configuration only. Official prompts, image encoding and embeddings are unchanged."""
from __future__ import annotations
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import gzip
import json
import os
from pathlib import Path
import threading
import time
from types import SimpleNamespace
from uuid import uuid4
import httpx
from .common import bootstrap, now
from .responses import usage as usage_from_payload, decode, valid_chat, InvalidModelOutput
from .provider import Circuit, delay

_logical = ContextVar('camroll_logical_request', default=None)


class Ledger:
    def __init__(self, path, identity, secrets=()):
        self.path, self.identity = Path(path), identity
        self.secrets = tuple(s for s in secrets if s)
        self.lock = threading.RLock()

    def raw(self, attempt, kind, payload):
        """Retain the exact body, with credentials redacted and no HTTP headers."""
        directory = self.path.with_name(self.path.stem + '_wire')
        directory.mkdir(parents=True, exist_ok=True)
        body = payload
        for secret in self.secrets:
            body = body.replace(secret.encode(), b'[REDACTED]')
        path = directory / (attempt + '.' + kind + '.json.gz')
        with path.open('xb') as f:
            f.write(gzip.compress(body))
        path.chmod(0o600)
        return str(path.relative_to(self.path.parent))

    def append(self, value):
        text = json.dumps({**self.identity, **value}, ensure_ascii=False)
        for s in self.secrets:
            text = text.replace(s, '[REDACTED]')
        with self.lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open('a') as f:
                f.write(text + '\n')
                f.flush()
                os.fsync(f.fileno())

    @contextmanager
    def logical(self, role, model):
        ctx = {'logical_request_id': uuid4().hex, 'model_role': role, 'model_name': model, 'attempts': []}
        token = _logical.set(ctx)
        self.append({**ctx, 'event': 'logical_started', 'timestamp': now()})
        try:
            yield ctx
        except Exception as e:
            self.append({**ctx, 'event': 'logical_finished', 'status': 'error', 'error': type(e).__name__, 'timestamp': now()})
            # Neither upstream exception bodies nor credentials may enter official operations.json.
            raise RuntimeError('model_request_failed:' + type(e).__name__) from None
        else:
            self.append({**ctx, 'event': 'logical_finished', 'status': 'success', 'timestamp': now()})
        finally:
            _logical.reset(token)


class ObservedTransport(httpx.BaseTransport):
    def __init__(self, ledger, inner=None):
        self.ledger = ledger
        self.inner = inner or httpx.HTTPTransport(retries=0)

    def handle_request(self, request):
        ctx = _logical.get()
        if ctx is None:
            raise RuntimeError('HTTP request outside explicit logical call')
        ident = uuid4().hex
        row = {k: v for k, v in ctx.items() if k != 'attempts'}
        row.update(event='http_attempt', http_attempt_id=ident, timestamp=now(),
                   retry_of=ctx['attempts'][-1] if ctx['attempts'] else None,
                   retry_index=len(ctx['attempts']), status='in_flight', input_tokens=None,
                   output_tokens=None, total_tokens=None, confirmed_usage=False, usage_completeness='unknown')
        ctx['attempts'].append(ident)
        body = request.read()
        row['request_sha256'] = hashlib.sha256(body).hexdigest()
        row['request_body_file'] = self.ledger.raw(ident, 'request', body)
        # Image hashes prove the actual wire content without logging base64 or headers.
        data = {}
        try:
            import base64
            data = json.loads(body)
            row['image_payload_sha256'] = [hashlib.sha256(base64.b64decode(part['image_url']['url'].split(',', 1)[1])).hexdigest()
                for m in data.get('messages', []) for part in (m.get('content') if isinstance(m.get('content'), list) else [])
                if part.get('type') == 'image_url' and part['image_url']['url'].startswith('data:')]
        except (ValueError, KeyError, TypeError):
            row['image_payload_sha256'] = []
        self.ledger.append(row)
        start = time.monotonic()
        chunks = []
        try:
            response = self.inner.handle_request(request)
            row.update(http_status=response.status_code, provider_request_id=response.headers.get('x-request-id'))
            for chunk in response.iter_bytes():
                chunks.append(chunk)
            payload = b''.join(chunks)
            response = httpx.Response(response.status_code,
                headers={k: v for k, v in response.headers.items() if k not in ('content-encoding', 'content-length')},
                content=payload, request=request)
            row['response_body_file'] = self.ledger.raw(ident, 'response', payload)
            row.update(usage_from_payload(payload, request.url.path.endswith('/embeddings')))
            row.update(http_status=response.status_code, status='success' if response.status_code < 400 else 'error',
                       provider_request_id=response.headers.get('x-request-id'),
                       response_sha256=hashlib.sha256(payload).hexdigest())
            if response.status_code < 400 and request.url.path.endswith('/chat/completions'):
                try:
                    normalized = valid_chat(decode(payload))
                    if not data.get('tools') and any(not isinstance(c.get('message', {}).get('content'), str)
                            or not c['message']['content'].strip() for c in normalized['choices']):
                        raise InvalidModelOutput('empty_text_no_model_output')
                except InvalidModelOutput as exc:
                    row.update(status='error', error=str(exc))
                    raise
                if payload.lstrip().startswith(b'data:'):
                    # SDK consumes JSON; the ledger above retains exact original SSE bytes.
                    row['response_format'] = 'sse'
                    response = httpx.Response(response.status_code, json=normalized,
                                              headers={'content-type': 'application/json'}, request=request)
            return response
        except Exception as e:
            if chunks and 'response_body_file' not in row:
                row['response_body_file'] = self.ledger.raw(ident, 'response', b''.join(chunks))
                row['response_partial'] = True
                row.update(usage_from_payload(b''.join(chunks), request.url.path.endswith('/embeddings')))
            if row.get('status') != 'error':
                row.update(status='interrupted', error=type(e).__name__)
            raise
        finally:
            row.update(latency_seconds=time.monotonic() - start, completed_at=now())
            self.ledger.append(row)

    def close(self):
        self.inner.close()


class Calls:
    def __init__(self, call, ledger, role, model, config):
        self.call, self.ledger, self.role, self.model = call, ledger, role, model
        self.config = config
        self.circuit = Circuit(config['base_url'] + '/' + model + '/' + role)

    def create(self, **kwargs):
        with self.ledger.logical(self.role, self.model):
            for attempt in range(self.config['retry_attempts']):
                self.circuit.update()
                try:
                    response = self.call(**kwargs)
                    serialized = response.model_dump_json() if hasattr(response, 'model_dump_json') else ''
                    if any(secret in serialized for secret in self.ledger.secrets):
                        raise ValueError('provider_response_contains_credential')
                except Exception as exc:
                    self.circuit.update(success=False)
                    status = getattr(exc, 'status_code', None)
                    retryable = ((isinstance(exc, InvalidModelOutput) or not isinstance(exc, ValueError)) and
                                 (status is None or status in {408, 409, 429, 500, 502, 503, 504, 524}))
                    if not retryable or attempt + 1 == self.config['retry_attempts']:
                        raise
                    delay(attempt)
                else:
                    self.circuit.update(success=True)
                    return response


def sdk(config, ledger, role, transport=None):
    from openai import OpenAI
    client = OpenAI(api_key=os.environ[config['api_key_env']], base_url=config['base_url'],
                    timeout=config['timeout_seconds'], max_retries=0,
                    http_client=httpx.Client(transport=ObservedTransport(ledger, transport)))
    return SimpleNamespace(
        chat=SimpleNamespace(completions=Calls(client.chat.completions.create, ledger, role, config['model'], config)),
        embeddings=Calls(client.embeddings.create, ledger, role, config['model'], config), close=client.close)


def make_clients(config, path, *, phase, transport=None, selected_roles=None, **identity):
    bootstrap()
    from camroll_agent.llm.openai_client import OpenAIVLM
    from camroll_agent.vector import OpenAIEmbeddingClient
    roles = config['roles']
    ledger = Ledger(path, {'phase': phase, 'attempt_id': identity.get('session_id'), **identity},
                    secrets=[os.environ.get(roles[r]['api_key_env']) for r in ('memory_vlm', 'embedding')])
    # Inherit every official method unchanged; configure only its SDK transport fields.
    selected = set(selected_roles if selected_roles is not None else ('memory_vlm', 'embedding'))
    vlm = embedding = None
    if 'memory_vlm' in selected:
        vlm = OpenAIVLM.__new__(OpenAIVLM)
        vlm.model = roles['memory_vlm']['model']
        vlm._client = sdk(roles['memory_vlm'], ledger, 'offline_memory_vlm' if phase == 'offline' else 'online_view_image_vlm', transport)
    if 'embedding' in selected:
        embedding = OpenAIEmbeddingClient.__new__(OpenAIEmbeddingClient)
        embedding.model_name = roles['embedding']['model']
        embedding._client = sdk(roles['embedding'], ledger, 'offline_index_embedding' if phase == 'offline' else 'online_query_embedding', transport)
        embedding = DimensionChecked(embedding, roles['embedding']['dimension'])
    return vlm, embedding


class DimensionChecked:
    def __init__(self, inner, dimension):
        self.inner, self.dimension = inner, dimension

    def embed_many(self, texts):
        result = self.inner.embed_many(texts)
        if len(result) != len(texts) or any(len(v) != self.dimension for v in result):
            raise ValueError('Embedding response count/dimension differs from frozen configuration')
        return result


def summarize(paths):
    attempts, logicals = {}, {}
    for p in paths:
        if not Path(p).is_file():
            continue
        for line in Path(p).read_text().splitlines():
            row = json.loads(line)
            key = row.get('http_attempt_id')
            if key:
                attempts[key] = row
            else:
                logicals[row['logical_request_id']] = row
    groups = {}
    for row in [*logicals.values(), *attempts.values()]:
        key = row['phase'] + '/' + row['model_role']
        g = groups.setdefault(key, {'logical_requests': 0, 'http_attempts': 0, 'retries': 0,
             'confirmed_input_tokens': 0, 'confirmed_output_tokens': 0, 'confirmed_total_tokens': 0,
             'usage_complete': True, 'unknown_attempts': 0, 'http_429': 0, 'http_5xx': 0,
             'timeouts': 0, 'request_seconds': 0.0})
        if 'http_attempt_id' not in row:
            g['logical_requests'] += 1
        else:
            g['http_attempts'] += 1
            g['retries'] += bool(row.get('retry_of'))
            complete = row.get('usage_completeness') == 'complete'
            g['usage_complete'] &= complete
            g['unknown_attempts'] += not complete
            g['http_429'] += row.get('http_status') == 429
            g['http_5xx'] += 500 <= (row.get('http_status') or 0) < 600
            g['timeouts'] += 'timeout' in str(row.get('error', '')).lower()
            g['request_seconds'] += row.get('latency_seconds', 0)
            for field in ('input_tokens', 'output_tokens', 'total_tokens'):
                if complete and row.get(field) is not None:
                    g['confirmed_' + field] += row[field]
    for g in groups.values():
        if g['logical_requests'] > g['http_attempts']:
            g['usage_complete'] = False
        for f in ('input_tokens', 'output_tokens', 'total_tokens'):
            g[f] = g['confirmed_' + f] if g['usage_complete'] else None
    return groups
