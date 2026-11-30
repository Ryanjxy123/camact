"""Canonical subprocess semantics with disk-pause time excluded from timeout."""
import subprocess
import time
from .common import ROOT, append, now
from .resources import DiskGuard


def run_process(config, command, environment, timeout):
    from harness.baseline.cli import _terminate
    process = subprocess.Popen(command,cwd=ROOT,env=environment,stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,text=True,encoding="utf-8",errors="replace",start_new_session=True)
    elapsed,previous=0.0,time.monotonic()
    try:
        while True:
            try:
                stdout,stderr=process.communicate(timeout=2)
                return int(process.returncode or 0),stdout,stderr,False
            except subprocess.TimeoutExpired:
                current=time.monotonic()
                # Workers stop before new model requests while disk is unsafe;
                # any already admitted request drains and retains its response.
                if not DiskGuard(config).check()["paused"]:
                    elapsed+=current-previous
                previous=current
                if elapsed>=timeout:
                    append(config["archive"]+"/audit/process_events.jsonl",{"timestamp":now(),
                        "event":"canonical_task_timeout","pid":process.pid,"active_seconds":elapsed,"budget":timeout})
                    _terminate(process)
                    stdout,stderr=process.communicate()
                    return 124,stdout,stderr,True
    except BaseException:
        _terminate(process)
        raise
