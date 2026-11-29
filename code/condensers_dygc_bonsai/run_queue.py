#!/usr/bin/env python
"""
run_queue.py - run a list of stream jobs one after the other (works on Linux, Colab, Kaggle, Windows, WSL)
========================================================================================================
Started in the background by the notebook (colab_run.ipynb). For every job in the JSON file:
  * skipped if <out_dir>/DONE exists (finished in an earlier session)
  * otherwise:  python run_dynamic_stream.py <flags> --data_root <data> --out_dir <out_dir>  > <log>
    and <out_dir>/DONE is written if it exits with code 0
Progress lines go to <results>/queue.log. While the queue is alive, <results>/QUEUE_RUNNING holds its PID.

    python run_queue.py jobs.json
"""
import json
import os
import socket
import subprocess
import sys
import time


def main(path):
    with open(path) as f:
        spec = json.load(f)
    res, code, data = spec["results"], spec["code"], spec["data"]
    os.makedirs(res, exist_ok=True)
    qlog, flag = os.path.join(res, "queue.log"), os.path.join(res, "QUEUE_RUNNING")

    def note(msg):
        with open(qlog, "a") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}\n")

    with open(flag, "w") as f:                              # who is running (a flag left by a dead session is ignored)
        json.dump(dict(pid=os.getpid(), host=socket.gethostname()), f)
    try:
        for job in spec["jobs"]:
            name, out = job["name"], os.path.join(res, job["name"])
            log, done = os.path.join(res, name + ".log"), os.path.join(out, "DONE")
            if os.path.exists(done):
                note(f"skip  {name} (DONE)")
                continue
            os.makedirs(out, exist_ok=True)
            cmd = [sys.executable, "-u", "run_dynamic_stream.py"] + job["flags"] + ["--data_root", data, "--out_dir", out]
            note(f"start {name}")
            t0 = time.time()
            with open(log, "w") as lf:
                rc = subprocess.call(cmd, cwd=code, stdout=lf, stderr=subprocess.STDOUT)
            if rc == 0:
                open(done, "w").close()
            note(f"end   {name}  exit={rc}  {(time.time() - t0) / 60:.1f} min")
    finally:
        if os.path.exists(flag):
            os.remove(flag)
        note("queue finished")


if __name__ == "__main__":
    main(sys.argv[1])
