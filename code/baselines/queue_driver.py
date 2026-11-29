#!/usr/bin/env python
"""queue_driver.py - runs a list of baseline commands on the available GPUs, one command per GPU at a time.

Usage: python queue_driver.py <queue.json> <status.json>
queue.json: {"gpus": [0, 1], "stagger_sec": 600, "jobs": [{"name": ..., "cmd": [...], "log": ...}, ...]}
Every job is resumable (the scripts checkpoint and skip finished runs), so a failed job is retried once.
Creating the file STOP next to queue.json stops new jobs from starting.
"""
import json
import os
import subprocess
import sys
import threading
import time

qpath, spath = sys.argv[1], sys.argv[2]
Q = json.load(open(qpath))
STOP = os.path.join(os.path.dirname(qpath), "STOP")
lock = threading.Lock()
jobs = list(Q["jobs"])
status = {j["name"]: "waiting" for j in jobs}


def save():
    tmp = spath + ".tmp"
    json.dump(dict(status=status, time=time.time()), open(tmp, "w"), indent=1)
    os.replace(tmp, spath)


def worker(gpu, delay):
    time.sleep(delay)
    while True:
        with lock:
            if not jobs or os.path.exists(STOP):
                return
            job = jobs.pop(0)
            status[job["name"]] = f"running on GPU {gpu}"
            save()
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1",
                   PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")   # less fragmentation
        rc = None
        for attempt in (1, 2):
            if os.path.exists(STOP):
                break
            with open(job["log"], "a") as fh:
                fh.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} start (GPU {gpu}, attempt {attempt}) =====\n")
                fh.flush()
                rc = subprocess.call(job["cmd"], cwd=Q["cwd"], env=env, stdout=fh, stderr=subprocess.STDOUT)
                fh.write(f"===== {time.strftime('%Y-%m-%d %H:%M:%S')} exit code {rc} =====\n")
            if rc == 0:
                break
        with lock:
            status[job["name"]] = "finished" if rc == 0 else f"FAILED (exit code {rc}, see {job['log']})"
            save()


save()
threads = [threading.Thread(target=worker, args=(g, i * Q.get("stagger_sec", 0))) for i, g in enumerate(Q["gpus"])]
for th in threads:
    th.start()
for th in threads:
    th.join()
print("queue finished", flush=True)
