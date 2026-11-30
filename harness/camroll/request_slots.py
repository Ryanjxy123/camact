"""Optional cross-process request admission; provider settings stay unchanged."""
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import time
from .common import now

@contextmanager
def judge_slot(audit_root):
    limit=int(os.environ.get('CAMROLL_JUDGE_MAX_INFLIGHT','0'))
    if limit<=0:
        yield
        return
    root=Path(os.environ['CAMROLL_PROVIDER_HEALTH_DIR'])/'judge_slots'
    root.mkdir(parents=True,exist_ok=True)
    queued=now();held=None
    while held is None:
        for number in range(limit):
            candidate=(root/f'{number:03d}.lock').open('a')
            try:fcntl.flock(candidate,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:candidate.close()
            else:held=candidate;break
        if held is None:time.sleep(0.2)
    try:
        with (Path(audit_root)/'judge_admission.jsonl').open('a') as f:
            f.write(json.dumps({'queued_at':queued,'admitted_at':now(),'slot':held.name,'limit':limit})+'\n')
        yield
    finally:
        fcntl.flock(held,fcntl.LOCK_UN);held.close()
