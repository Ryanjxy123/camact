"""External process scheduling; never changes a user's original CamRoll computation."""
from __future__ import annotations

from collections import OrderedDict, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from .common import COMMIT, ROOT, now, read, write


def append(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as f:
        f.write(json.dumps({'timestamp': now(), **value}, ensure_ascii=False) + '\n')
        f.flush()


def rolling_tasks(slots, execute, *, user_parallel=4, task_parallel=6, event=lambda _: None, failure_threshold=None):
    """Refill each user immediately and admit another user as soon as its slot is free."""
    if min(user_parallel, task_parallel) < 1:
        raise ValueError('Concurrency must be positive')
    groups = OrderedDict()
    for slot in slots:
        groups.setdefault(slot['user_id'], deque()).append(slot)
    pending = deque(groups.items())
    active, futures, failures = OrderedDict(), {}, []
    consecutive_failures, halted = 0, False
    with ThreadPoolExecutor(max_workers=user_parallel * task_parallel) as pool:
        while pending or active or futures:
            while pending and len(active) < user_parallel and not halted:
                user, tasks = pending.popleft()
                active[user] = {'pending': tasks, 'running': 0}
                event({'event': 'user_started', 'user_id': user})
            for user, state in active.items():
                while state['pending'] and state['running'] < task_parallel and not halted:
                    slot = state['pending'].popleft()
                    future = pool.submit(execute, slot)
                    futures[future] = slot
                    state['running'] += 1
                    event({'event': 'task_started', **slot})
            done, _ = wait(futures, timeout=1, return_when=FIRST_COMPLETED)
            for future in done:
                slot = futures.pop(future)
                active[slot['user_id']]['running'] -= 1
                try:
                    future.result()
                    consecutive_failures = 0
                    event({'event': 'task_finished', **slot})
                except Exception as exc:
                    consecutive_failures += 1
                    failures.append({'user_id': slot['user_id'], 'task': slot['task'], 'error_type': type(exc).__name__})
                    event({'event': 'task_failed', **failures[-1]})
                    if failure_threshold and consecutive_failures >= failure_threshold and not halted:
                        halted = True
                        remaining = [slot for state in active.values() for slot in state['pending']]
                        remaining += [slot for _, tasks in pending for slot in tasks]
                        event({'event': 'scheduler_circuit_open', 'user_id': slot['user_id'],
                               'consecutive_failures': consecutive_failures, 'unstarted': remaining})
                        pending.clear()
                        for state in active.values():
                            state['pending'].clear()
            for user in list(active):
                if not active[user]['pending'] and not active[user]['running']:
                    del active[user]
                    event({'event': 'user_finished', 'user_id': user})
    return failures


class AdaptiveMemoryLimit:
    """Require sustained evidence before reducing ten processes to five."""
    def __init__(self, limit=10):
        self.limit = limit
        self.recent = deque()
        self.unhealthy_since = None

    def observe(self, row, clock=None):
        clock = time.monotonic() if clock is None else clock
        self.recent.append((clock, row))

    def evaluate(self, *, clock=None, resource_pressure=False):
        clock = time.monotonic() if clock is None else clock
        while self.recent and self.recent[0][0] < clock - 240:
            self.recent.popleft()
        if self.limit != 10:
            return None
        recent = [r for t, r in self.recent if t >= clock - 120]
        previous = [r for t, r in self.recent if t < clock - 120]
        bad = [r for r in recent if r.get('http_status') == 429
               or 500 <= (r.get('http_status') or 0) < 600
               or 'timeout' in str(r.get('error', '')).lower()]
        reason = None
        if len(recent) >= 20 and len(bad) >= max(6, len(recent) * .2) and len({r.get('user_id') for r in bad}) >= 2:
            reason = 'sustained_429_5xx_or_timeouts'
        elif resource_pressure:
            reason = 'sustained_memory_or_disk_pressure'
        elif len(previous) >= 20 and len(recent) >= 5 and len(recent) < len(previous) * .5:
            old_latency = sum(r.get('latency_seconds', 0) for r in previous) / len(previous)
            new_latency = sum(r.get('latency_seconds', 0) for r in recent) / len(recent)
            if old_latency > 0 and new_latency > old_latency * 2:
                reason = 'sustained_throughput_and_latency_degradation'
        if not reason:
            self.unhealthy_since = None
            return None
        if self.unhealthy_since is None:
            self.unhealthy_since = clock
        if clock - self.unhealthy_since < 30:
            return None
        self.limit = 5
        return {'reason': reason, 'recent_attempts': len(recent), 'recent_bad_attempts': len(bad),
                'sustained_seconds': clock - self.unhealthy_since, 'new_limit': 5}


class MemoryRequests:
    def __init__(self, root, adaptive):
        self.root, self.adaptive = Path(root), adaptive
        self.offsets, self.attempts = {}, {}

    def update(self):
        for path in self.root.glob('*/*/requests.jsonl'):
            with path.open() as f:
                f.seek(self.offsets.get(path, 0))
                while True:
                    start = f.tell()
                    line = f.readline()
                    if not line:
                        break
                    if not line.endswith('\n'):
                        f.seek(start)
                        break
                    row = json.loads(line)
                    if row.get('event') == 'http_attempt' and row.get('completed_at'):
                        ident = row['http_attempt_id']
                        if ident not in self.attempts:
                            self.adaptive.observe(row)
                        self.attempts[ident] = row
                self.offsets[path] = f.tell()


def _resource_pressure(path):
    available = None
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):
            available = int(line.split()[1]) * 1024
    return (available is not None and available < 256 * 1024**2) or shutil.disk_usage(path).free < 1024**3


def _latest_build(root, user):
    paths = sorted((Path(root) / user).glob('*/build_manifest.json'), key=lambda p: p.parent.name, reverse=True)
    return paths[0] if paths else None


def _retryable(path):
    if not path:
        return False
    manifest = read(path)
    if manifest.get('failure_type') == 'BuildInfrastructureInterruption':
        return True
    requests = path.parent / 'requests.jsonl'
    if requests.is_file():
        rows = [json.loads(line) for line in requests.read_text().splitlines()]
        last = next((r for r in reversed(rows) if r.get('event') == 'http_attempt'), {})
        return last.get('http_status') == 429 or 500 <= (last.get('http_status') or 0) < 600 or 'timeout' in str(last.get('error', '')).lower()
    return False


def memory_batch(config_path, users, archive, *, parallel=10, resume=False, recovery_attempts=3):
    from .config import compatibility, load, require_credentials
    from .preflight import require_protocol
    from .memory import select
    from .runner import process_identity
    from .archive import register
    from harness.native_harness.config import archive_path
    if parallel not in {1, 5, 10} or recovery_attempts < 1:
        raise ValueError('Memory concurrency must be 1, 5 or 10; recovery attempts must be positive')
    config = load(config_path)
    require_credentials(config, ('memory_vlm', 'embedding'))
    require_protocol(config, scope='memory')
    archive = archive_path(str(archive))
    register(archive, 'CamRoll memory construction and production benchmark')
    plan = {'users': list(users), 'parallel': parallel, 'recovery_attempts': recovery_attempts,
            'memory_root': config['memory_root'], 'models': compatibility(config), 'camroll_commit': COMMIT}
    plan_path = archive / 'manifest/memory_plan.json'
    with (archive / '.memory-scheduler.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        block = archive / 'manifest/memory_integrity_block.json'
        if block.is_file() and read(block).get('status') == 'BLOCKED':
            raise ValueError('Original Memory integrity failure retained; resolve the documented method constraint before resuming')
        previous = archive / 'manifest/memory_scheduler_state.json'
        if previous.is_file():
            for worker in read(previous).get('active', {}).values():
                identity = worker.get('identity')
                if identity and process_identity(identity['pid']) == identity:
                    raise ValueError('Memory worker is still live; inspect the existing process before resuming')
        if plan_path.exists():
            if not resume or read(plan_path) != plan:
                raise ValueError('Memory plan exists; matching --resume required')
        write(plan_path, plan)
        write(archive / 'manifest/memory_scheduler_identity.json', process_identity(os.getpid()))
        active, attempts, finished, failed = {}, {}, {}, {}
        pending = deque((user, 0) for user in users)
        adaptive = AdaptiveMemoryLimit(parallel)
        monitor = MemoryRequests(config['memory_root'], adaptive)
        events = archive / 'runs/memory_scheduler.jsonl'
        began = last = time.monotonic()
        started_at = now()
        active_seconds, peak, last_snapshot = 0.0, 0, 0.0
        append(events, {'event': 'scheduler_started', 'parallel': parallel, 'users': users})
        try:
            while pending or active:
                tick = time.monotonic()
                active_seconds += len(active) * (tick - last)
                last = tick
                for _ in range(len(pending)):
                    if len(active) >= adaptive.limit:
                        break
                    user, ready_at = pending.popleft()
                    if ready_at > tick:
                        pending.append((user, ready_at))
                        continue
                    attempts[user] = attempts.get(user, 0) + 1
                    log = archive / 'runs/memory_workers' / user / ('attempt-' + str(attempts[user]) + '-' + str(time.time_ns()) + '.log')
                    log.parent.mkdir(parents=True, exist_ok=True)
                    handle = log.open('x')
                    command = [sys.executable, '-B', '-m', 'harness.camroll', '--config', str(Path(config_path).resolve()),
                               'memory-build', '--user', user, '--resume']
                    process = subprocess.Popen(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT)
                    active[user] = {'process': process, 'log': handle, 'started': tick, 'pause_requested': False}
                    append(events, {'event': 'user_started', 'user_id': user, 'attempt': attempts[user],
                                    'identity': process_identity(process.pid), 'log': str(log)})
                peak = max(peak, len(active))
                for user, state in list(active.items()):
                    code = state['process'].poll()
                    if code is None:
                        continue
                    state['log'].close()
                    del active[user]
                    path = _latest_build(config['memory_root'], user)
                    manifest = read(path) if path else {}
                    if code == 0:
                        memory = select(config, user)
                        finished[user] = str(memory)
                        append(events, {'event': 'user_frozen', 'user_id': user, 'memory': str(memory)})
                    elif manifest.get('failure_type') == 'BuildConcurrencyPause':
                        attempts[user] -= 1
                        pending.append((user, tick))
                        append(events, {'event': 'user_paused_at_checkpoint', 'user_id': user})
                    elif attempts[user] < recovery_attempts and _retryable(path):
                        pending.append((user, tick + min(60, 15 * attempts[user])))
                        append(events, {'event': 'user_recovery_queued', 'user_id': user, 'exit_code': code,
                                        'failure_type': manifest.get('failure_type')})
                    else:
                        failed[user] = {'exit_code': code, 'failure_type': manifest.get('failure_type'),
                                        'memory': str(path.parent) if path else None}
                        append(events, {'event': 'user_failed', 'user_id': user, **failed[user]})
                if tick - last_snapshot >= 5:
                    monitor.update()
                    reduction = adaptive.evaluate(resource_pressure=_resource_pressure(archive))
                    if reduction:
                        append(events, {'event': 'concurrency_reduced', **reduction})
                        # Ask excess workers to stop at their next original checkpoint.
                        excess = max(0, len(active) - adaptive.limit)
                        for user, state in list(active.items())[-excess:] if excess else []:
                            state['process'].send_signal(signal.SIGUSR1)
                            state['pause_requested'] = True
                            append(events, {'event': 'checkpoint_pause_requested', 'user_id': user})
                    status = {'started_at': started_at, 'updated_at': now(),
                              'state': 'running', 'target_parallel': adaptive.limit, 'peak_parallel': peak,
                              'active': {u: {'identity': process_identity(s['process'].pid),
                                             'pause_requested': s['pause_requested']} for u, s in active.items()},
                              'pending': [u for u, _ in pending], 'finished': finished, 'failed': failed,
                              'attempts': attempts, 'wall_seconds': tick - began, 'active_user_seconds': active_seconds}
                    write(archive / 'manifest/memory_scheduler_state.json', status)
                    last_snapshot = tick
                time.sleep(1)
        except BaseException:
            # Keep authoritative worker identities; resume cannot start a duplicate build.
            write(archive / 'manifest/memory_scheduler_interrupted.json',
                  {'timestamp': now(), 'workers': {u: process_identity(s['process'].pid) for u, s in active.items()}})
            raise
        result = {'state': 'failed' if failed else 'complete', 'finished': finished, 'failed': failed,
                  'wall_seconds': time.monotonic() - began, 'active_user_seconds': active_seconds,
                  'peak_parallel': peak, 'target_parallel': adaptive.limit, 'attempts': attempts}
        result['mean_parallel'] = active_seconds / result['wall_seconds'] if result['wall_seconds'] else 0
        result['parallel_efficiency'] = result['mean_parallel'] / parallel
        write(archive / 'manifest/memory_scheduler_state.json', result)
        append(events, {'event': 'scheduler_finished', **result})
        return result
