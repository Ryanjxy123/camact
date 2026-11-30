"""Persistent disk hysteresis and bounded resource admission for this experiment."""
from __future__ import annotations

import os
from pathlib import Path
import time
from uuid import uuid4

from .common import append, lock, now, read, write

GIB = 1024 ** 3


def nearest_existing(path):
    path = Path(path).resolve()
    while not path.exists():
        path = path.parent
    return path


def mounted_filesystem(path):
    matches = []
    for line in Path("/proc/self/mountinfo").read_text().splitlines():
        before, after = line.split(" - ", 1)
        parts, source = before.split(), after.split()
        mount = parts[4].replace("\\040", " ")
        if str(path) == mount or str(path).startswith(mount.rstrip("/") + "/"):
            matches.append((len(mount), {"mount": mount, "type": source[0], "source": source[1],
                                         "options": parts[5]}))
    return max(matches, key=lambda item: item[0])[1] if matches else {}


def disk_samples(paths, *, probe=True):
    groups = {}
    for value in paths:
        path = nearest_existing(value)
        stat = path.stat()
        group = groups.setdefault(str(stat.st_dev), {"paths": [], "representative": str(path)})
        group["paths"].append(str(Path(value).resolve()))
    samples = []
    for device, group in groups.items():
        path = Path(group["representative"])
        sample = {"device": device, **group, "filesystem": mounted_filesystem(path)}
        try:
            info = os.statvfs(path)
            sample.update(available_bytes=info.f_bavail * info.f_frsize,
                          available_gib=info.f_bavail * info.f_frsize / GIB,
                          available_inodes=info.f_favail, total_inodes=info.f_files,
                          writable=True)
            if probe:
                test = path / (".hipporag2-writable-" + uuid4().hex)
                try:
                    with test.open("xb") as stream:
                        stream.write(b"hipporag2 filesystem write probe\n")
                        stream.flush()
                        os.fsync(stream.fileno())
                finally:
                    test.unlink(missing_ok=True)
        except OSError as exc:
            sample.update(writable=False, error=type(exc).__name__)
        samples.append(sample)
    return samples


def transition(previous, samples, settings):
    unsafe = any(not s.get("writable") or s.get("available_inodes", 0) < 1024 or
                 s.get("available_gib", 0) < settings["pause_below_gib"] for s in samples)
    recovered = all(s.get("writable") and s.get("available_inodes", 0) >= 1024 and
                    s.get("available_gib", 0) > settings["resume_above_gib"] for s in samples)
    paused = unsafe or (bool(previous.get("paused")) and not recovered)
    admission = not paused and all(s.get("available_gib", 0) >= settings["admission_below_gib"] for s in samples)
    return {"paused": paused, "admit_new_work": admission,
            "reason": "filesystem_unsafe_or_below_5gib" if unsafe else
                      "waiting_for_all_filesystems_above_10gib" if paused else
                      "disk_headroom_below_admission_threshold" if not admission else None}


class DiskGuard:
    def __init__(self, config):
        self.settings = config["disk"]
        self.archive = Path(config["archive"])
        self.paths = [self.archive]
        self.state_file = self.archive / "manifest/disk_state.json"
        self.lock_file = self.archive / "manifest/disk_state.lock"

    def check(self, *, force=False):
        with lock(self.lock_file, blocking=True):
            previous = read(self.state_file) if self.state_file.exists() else {}
            interval = self.settings.get("paused_review_seconds", 600) if previous.get("paused") else self.settings["check_seconds"]
            if not force and time.time() - previous.get("checked_epoch", 0) < interval:
                return previous
            samples = disk_samples(self.paths)
            state = {**transition(previous, samples, self.settings), "filesystems": samples,
                     "checked_at": now(), "checked_epoch": time.time(), "thresholds": self.settings}
            write(self.state_file, state)
            append(self.archive / "audit/disk_samples.jsonl", state)
            if any(previous.get(k) != state[k] for k in ("paused", "admit_new_work", "reason")):
                append(self.archive / "audit/disk_transitions.jsonl", {"timestamp": now(),
                       "previous_paused": previous.get("paused"), **state})
            return state

    def wait(self, *, admission=False):
        while True:
            state = self.check()
            if not state["paused"] and (not admission or state["admit_new_work"]):
                return state
            time.sleep(self.settings.get("paused_review_seconds", 600) if state["paused"] else self.settings["check_seconds"])


def machine_sample():
    memory = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, value = line.split(":", 1)
        if key in {"MemTotal", "MemAvailable"}:
            memory[key] = int(value.strip().split()[0]) * 1024
    pids_base = Path("/sys/fs/cgroup")
    if not (pids_base / "pids.current").exists():
        pids_base = pids_base / "pids"
    pids_current = pids_base / "pids.current"
    pids_max = pids_base / "pids.max"
    return {"timestamp": now(), "load_average": list(os.getloadavg()), "cpu_count": os.cpu_count(),
            "memory": memory, "pids_current": pids_current.read_text().strip() if pids_current.exists() else None,
            "pids_max": pids_max.read_text().strip() if pids_max.exists() else None}
