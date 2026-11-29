#!/usr/bin/env python
"""
run_settings.py - run the 9 experiment settings on every dataset, one run after the other
=========================================================================================
                     features        labels
  setting 1          raw             all training labels           (default GECC setting)
  setting 2          fuse            all training labels           (featureless)
  setting 3          both            all training labels           (raw + FUSE)
  setting 4          raw             scarce (k / class / step)
  setting 5          fuse            scarce
  setting 6          both            scarce
  setting 7          raw             scarce + ensemble pseudo-labels
  setting 8          fuse            scarce + ensemble pseudo-labels
  setting 9          both            scarce + ensemble pseudo-labels
  setting 10-12      raw/fuse/both   scarce + ORACLE pseudo-labels (optional: same nodes as 7-9, true labels)

Every run = one call of stream_egc.py. Inside one dataset, all settings use the SAME stream (arrival order, split,
T, k, budget r, eval schedule, seed) and the same condenser hyper-parameters; only features / labels change.

Output, per run  <results>/<run>/stream_<run>.json   +  <results>/<run>/log_<run>.txt
                 run = <dataset>_<condenser>_<feat>_<labels>_s<seed>    e.g.  cora_gecc_raw_all_s1,
                 dblp_bonsai_fuse_pseudo_s1  (labels: all | scarce | pseudo | oracle;  "-chunked" if --knn_impl chunked)
Status files     DONE (finished) | NO_FEATURES (dataset has no raw features -> raw/both impossible) | FAILED
                 finished / impossible runs are skipped next time (copy the results folder between machines)
Overview         <results>/summary.csv + summary.json (rebuilt after every run), <results>/queue.log

Examples
  python run_settings.py --datasets cora,citeseer --settings 1-9                       # GECC (default)
  python run_settings.py --datasets dblp,tmall --settings 7-9 --condensers gecc,dygc,bonsai
  python run_settings.py --datasets small --settings all --seeds 1,2,3
  python run_settings.py --datasets cora --settings 1 --extra "--T 5 --eval_every 1"   # GECC-paper-like 5 steps
  python run_settings.py --list                                                        # matrix + status only
"""
import argparse
import csv
import glob
import json
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
HEARTBEAT_SEC, STALE_SEC = 60, 600     # a worker / run lock not refreshed for 10 min belongs to a dead session

SETTINGS = {  # id: (feat_mode, label tag, stream_egc flags)
    1: ("raw", "all", "--label_mode all --pseudo off"),
    2: ("fuse", "all", "--label_mode all --pseudo off"),
    3: ("both", "all", "--label_mode all --pseudo off"),
    4: ("raw", "scarce", "--label_mode scarce --pseudo off"),
    5: ("fuse", "scarce", "--label_mode scarce --pseudo off"),
    6: ("both", "scarce", "--label_mode scarce --pseudo off"),
    7: ("raw", "pseudo", "--label_mode scarce --pseudo ensemble"),
    8: ("fuse", "pseudo", "--label_mode scarce --pseudo ensemble"),
    9: ("both", "pseudo", "--label_mode scarce --pseudo ensemble"),
    10: ("raw", "oracle", "--label_mode scarce --pseudo oracle"),
    11: ("fuse", "oracle", "--label_mode scarce --pseudo oracle"),
    12: ("both", "oracle", "--label_mode scarce --pseudo oracle"),
}

# Per-dataset stream protocol (identical for all settings / condensers of that dataset). GECC hop weights and the
# budget r come from stream_egc.PRESETS (GECC repo values) unless --reduction_rate is given here.
# arrival: strat_random = class-stratified random order (static graphs: no real time);  temporal = real node time
# (ogbn-arxiv-real: publication year, as in the GECC paper);  --snapshot_time = one natural snapshot per step.
DATASETS = {
    "cora":            "--arrival strat_random --T 100 --k_labels 1 --eval_every 10",
    "citeseer":        "--arrival strat_random --T 100 --k_labels 1 --eval_every 10",
    "pubmed":          "--arrival strat_random --T 100 --k_labels 1 --eval_every 10",
    "flickr":          "--arrival strat_random --T 100 --k_labels 1 --eval_every 20",
    "ogbn-arxiv":      "--arrival strat_random --T 100 --k_labels 1 --eval_every 20",
    "ogbn-arxiv-real": "--arrival temporal --T 100 --k_labels 1 --eval_every 20",
    "reddit":          "--arrival strat_random --T 100 --k_labels 1 --eval_every 20",
    "ogbn-products":   "--arrival strat_random --T 100 --k_labels 1 --eval_every 20",
    "elliptic":        "--snapshot_time --k_labels 1 --eval_every 7 --reduction_rate 0.1",
    "dgraphfin":       "--snapshot_time --n_snapshots 20 --k_labels 5 --eval_every 5 --reduction_rate 0.01",
    "dblp":            "--snapshot_time --n_snapshots 20 --k_labels 5 --eval_every 5 --reduction_rate 0.01",
    "tmall":           "--snapshot_time --n_snapshots 20 --k_labels 5 --eval_every 5 --reduction_rate 0.01",
}
GROUPS = {  # small -> large (rough cost on a free T4)
    "small": ["cora", "citeseer", "pubmed", "dblp", "elliptic"],
    "medium": ["flickr", "ogbn-arxiv", "ogbn-arxiv-real", "tmall"],
    "large": ["reddit", "ogbn-products", "dgraphfin"],
}
GROUPS["all"] = GROUPS["small"] + GROUPS["medium"] + GROUPS["large"]
SPIKENET_URL = "https://www.dropbox.com/sh/palzyh5box1uc1v/AACSLHB7PChT-ruN-rksZTCYa?dl=1"   # DBLP + Tmall


def parse_list(txt, universe):
    out = []
    for part in str(txt).split(","):
        part = part.strip()
        if not part:
            continue
        if part in GROUPS:
            out += GROUPS[part]
        elif part == "all" and universe is SETTINGS:
            out += list(range(1, 10))
        elif "-" in part and part.replace("-", "").isdigit():
            a, b = map(int, part.split("-"))
            out += list(range(a, b + 1))
        else:
            out.append(int(part) if part.isdigit() else part)
    return list(dict.fromkeys(out))


def find_dir(root, fname):
    hits = sorted(glob.glob(os.path.join(root, "**", fname), recursive=True))
    return os.path.dirname(hits[0]) if hits else None


def prepare(dataset, data_root, tmall_feats=None):
    """returns extra flags (custom paths) for the dataset, or None if the data is unavailable."""
    if dataset in ("dblp", "tmall"):
        if find_dir(data_root, f"{dataset}.txt") is None:
            z = os.path.join(data_root, "spikenet.zip")
            print(f"[data] downloading DBLP + Tmall (SpikeNet Dropbox, ~0.5 GB) to {data_root} ...", flush=True)
            os.makedirs(data_root, exist_ok=True)
            urllib.request.urlretrieve(SPIKENET_URL, z)
            zipfile.ZipFile(z).extractall(data_root)
            os.remove(z)
            for zz in glob.glob(os.path.join(data_root, "**", "*.zip"), recursive=True):
                zipfile.ZipFile(zz).extractall(os.path.dirname(zz))
        d = find_dir(data_root, f"{dataset}.txt")
        if d is None:
            print(f"[data] {dataset}: files not found under {data_root}")
            return None
        if dataset == "tmall" and tmall_feats and os.path.exists(tmall_feats) and not os.path.exists(os.path.join(d, "tmall.npy")):
            shutil.copy(tmall_feats, os.path.join(d, "tmall.npy"))
        return ["--custom_path", d]
    if dataset == "dgraphfin":
        p = os.path.join(data_root, "dgraphfin.npz")
        hits = [p] if os.path.exists(p) else sorted(glob.glob(os.path.join(data_root, "**", "dgraphfin.npz"), recursive=True))
        if not hits:
            print(f"[data] dgraphfin: put dgraphfin.npz (needs registration at dgraph.xinye.com) in {data_root}")
            return None
        return ["--custom_path", hits[0]]
    return []                                   # planetoid / flickr / reddit / ogb / elliptic download themselves


def _code_version():
    m = re.search(r'CODE_VERSION = "([^"]+)"', open(os.path.join(HERE, "stream_egc.py")).read())
    return m.group(1) if m else None


CODE_VERSION = _code_version()


def result_version(out):
    """code version stored in a run's json (None for results made before versions were recorded)."""
    for js in glob.glob(os.path.join(out, "stream_*.json")):
        try:
            return json.load(open(js)).get("args", {}).get("code_version")
        except Exception:
            return None
    return None


def run_name(ds, cond, sid, seed, knn):
    feat, tag, _ = SETTINGS[sid]
    return f"{ds}_{cond}{'' if knn == 'tiled' else '-chunked'}_{feat}_{tag}_s{seed}"


def _fresh(path):
    """True if the json stamp {host, pid, time} at path was refreshed within STALE_SEC (any machine)."""
    try:
        return time.time() - json.load(open(path)).get("time", 0) < STALE_SEC
    except Exception:
        return os.path.exists(path)                   # being written right now


def _stamp(path, **extra):
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as fh:
        json.dump(dict(host=socket.gethostname(), pid=os.getpid(), time=time.time(), **extra), fh)
    os.replace(tmp, path)


def status(res, name):
    d = os.path.join(res, name)
    for st in ("DONE", "NO_FEATURES", "FAILED"):
        if os.path.exists(os.path.join(d, st)):
            return st
    if _fresh(os.path.join(d, "RUNNING")):
        return "running"
    return "partial" if glob.glob(os.path.join(d, "stream_*.json")) else "todo"


def build_summary(res):
    rows = []
    for js in sorted(glob.glob(os.path.join(res, "*", "stream_*.json"))):
        try:
            d = json.load(open(js))
        except Exception:
            continue
        a, s = d.get("args", {}), d.get("summary") or {}
        ev = [r for r in d.get("logs", []) if "cond_test_acc" in r]
        f = s.get("final") or (ev[-1] if ev else {})
        g = lambda k: f.get(k)
        name = a.get("run_name", os.path.basename(os.path.dirname(js)))
        rows.append(dict(
            run=name, dataset=a.get("dataset"), condenser=a.get("condenser"), feat=a.get("feat_mode"),
            labels={"all": "all"}.get(a.get("label_mode"), {"off": "scarce", "ensemble": "pseudo", "oracle": "oracle"}.get(a.get("pseudo"))),
            seed=a.get("seed"), knn=a.get("knn_impl"), code_version=a.get("code_version", "a"), status=status(res, name), t=g("t"), n=g("n"), n_lab=g("n_lab"),
            n_pseudo=g("n_pseudo"), n_syn=g("n_syn"), budget=g("budget"), n_test=g("n_test"),
            cond_acc=g("cond_test_acc"), cond_acc_std=g("cond_test_std"), cond_f1_macro=g("cond_test_f1_macro"),
            cond_f1_pos=g("cond_test_f1_pos"), full_labeled_acc=g("full_labeled_acc"),
            full_labeled_f1_macro=g("full_labeled_f1_macro"), full_pseudo_acc=g("full_pseudo_acc"),
            gap_vs_full=(g("cond_test_acc") - g("full_labeled_acc")) if g("cond_test_acc") is not None and g("full_labeled_acc") is not None else None,
            pseudo_cov=g("pseudo_cov"), pseudo_prec=g("pseudo_prec"), stream_test_acc=g("stream_test_acc"),
            avg_cond_acc=(s.get("mean_over_eval_steps") or {}).get("avg_cond_test_acc"),
            avg_cond_f1_macro=(s.get("mean_over_eval_steps") or {}).get("avg_cond_test_f1_macro"),
            avg_full_labeled_acc=(s.get("mean_over_eval_steps") or {}).get("avg_full_labeled_acc"),
            minutes=s.get("minutes"), condense_sec=s.get("mean_condense_sec"), full_gcn_sec=s.get("mean_full_gcn_sec")))
    for st, flag in (("NO_FEATURES", "NO_FEATURES"), ("FAILED", "FAILED")):
        for p in glob.glob(os.path.join(res, "*", flag)):
            name = os.path.basename(os.path.dirname(p))
            if not any(r["run"] == name for r in rows):
                rows.append(dict(run=name, status=st))
    if rows:
        cols = list(dict.fromkeys(k for r in rows for k in r))
        with open(os.path.join(res, "summary.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
        json.dump(rows, open(os.path.join(res, "summary.json"), "w"), indent=1, default=str)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", default="small", help="comma list, or a group: " + ", ".join(GROUPS))
    p.add_argument("--settings", default="1-9", help="e.g. 1-9 | 7,8,9 | all | 10-12 (oracle)")
    p.add_argument("--condensers", default="gecc", help="comma list: gecc,dygc,bonsai,random")
    p.add_argument("--seeds", default="1")
    p.add_argument("--knn_impl", default="tiled", choices=["tiled", "chunked"])
    p.add_argument("--results", default=os.path.join(HERE, "results"))
    p.add_argument("--data", default=os.path.join(HERE, "data"))
    p.add_argument("--tmall_feats", default=None, help="optional tmall.npy (see shrink_tmall_features.py)")
    p.add_argument("--extra", default="", help="flags added to EVERY run (keeps settings identical), e.g. '--gpu -1'")
    p.add_argument("--retry_failed", action="store_true", help="re-run runs marked FAILED / NO_FEATURES")
    p.add_argument("--rerun", default="", help="regex, e.g. '^pubmed_': matching runs that were made by an OLDER code "
                   "version are re-run; their old folder (json, log, DONE) is MOVED to results/_superseded/, never deleted. "
                   "Runs already made with the current code are not touched, so leaving this set does no harm")
    p.add_argument("--list", action="store_true", help="only print the matrix and the status of every run")
    a = p.parse_args()

    datasets = parse_list(a.datasets, DATASETS)
    unknown = [d for d in datasets if d not in DATASETS]
    if unknown:
        p.error(f"unknown dataset(s) {unknown}; known: {list(DATASETS)}")
    sids = parse_list(a.settings, SETTINGS)
    conds = [c.strip() for c in a.condensers.split(",") if c.strip()]
    seeds = [int(s) for s in str(a.seeds).split(",")]
    res, data = os.path.abspath(a.results), os.path.abspath(a.data)
    os.makedirs(res, exist_ok=True)
    jobs = [(seed, ds, cond, sid) for seed in seeds for ds in datasets for cond in conds for sid in sids]

    print(f"{len(jobs)} runs = seeds {seeds} x datasets {datasets} x condensers {conds} x settings {sids}")
    if a.list:
        for seed, ds, cond, sid in jobs:
            n = run_name(ds, cond, sid, seed, a.knn_impl)
            print(f"  [{sid:>2}] {n:45s} {status(res, n)}")
        build_summary(res)
        return

    # several workers (e.g. two Colab sessions, or Colab + a PC on the same Drive folder) may share one results
    # folder: every worker has a heartbeat file in results/_workers, every run in progress a RUNNING lock; a run
    # locked by a live worker is skipped, so workers never run the same experiment twice.
    qlog = os.path.join(res, "queue.log")
    wdir = os.path.join(res, "_workers")
    os.makedirs(wdir, exist_ok=True)
    flag = os.path.join(wdir, f"{socket.gethostname()}-{os.getpid()}.json")
    current = {"lock": None}
    stop = threading.Event()

    def beat():                                       # refresh the worker stamp and the current run lock
        while not stop.wait(HEARTBEAT_SEC):
            try:
                _stamp(flag)
                if current["lock"]:
                    _stamp(current["lock"])
            except Exception:
                pass
    def note(m):
        with open(qlog, "a") as fh:
            fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {m}\n")
        print(m, flush=True)

    _stamp(flag)
    threading.Thread(target=beat, daemon=True).start()
    prepared = {}
    try:
        note(f"queue start: {len(jobs)} runs")
        for seed, ds, cond, sid in jobs:
            name = run_name(ds, cond, sid, seed, a.knn_impl)
            out = os.path.join(res, name)
            st = status(res, name)
            if a.rerun and re.search(a.rerun, name) and st in ("DONE", "FAILED", "NO_FEATURES", "partial") \
                    and result_version(out) != CODE_VERSION:
                dest = os.path.join(res, "_superseded", f"{name}__{time.strftime('%Y%m%d-%H%M%S')}")
                os.makedirs(os.path.dirname(dest), exist_ok=True)
                shutil.move(out, dest)                       # archived, not deleted
                note(f"moved {name} (code version {result_version(dest) or 'a'}) -> _superseded/{os.path.basename(dest)}; re-running")
                st = "todo"
            if st == "DONE" or st == "running" or (st in ("NO_FEATURES", "FAILED") and not a.retry_failed):
                note(f"skip  {name} ({'running in another session' if st == 'running' else st})")
                continue
            if ds not in prepared:
                prepared[ds] = prepare(ds, data, a.tmall_feats)
            if prepared[ds] is None:
                note(f"skip  {name} (data not available)")
                continue
            os.makedirs(out, exist_ok=True)
            lock = os.path.join(out, "RUNNING")
            _stamp(lock, worker=os.path.basename(flag))
            time.sleep(2)                             # another worker that took the same run at the same moment?
            try:
                if json.load(open(lock)).get("worker") != os.path.basename(flag):
                    note(f"skip  {name} (taken by another session)")
                    continue
            except Exception:
                pass
            current["lock"] = lock
            for fl in ("FAILED", "NO_FEATURES"):
                if os.path.exists(os.path.join(out, fl)):
                    os.remove(os.path.join(out, fl))
            feat, tag, sflags = SETTINGS[sid]
            cmd = ([sys.executable, "-u", os.path.join(HERE, "stream_egc.py"), "--dataset", ds]
                   + shlex.split(DATASETS[ds]) + prepared[ds]
                   + ["--condenser", cond, "--feat_mode", feat] + shlex.split(sflags)
                   + ["--seed", str(seed), "--knn_impl", a.knn_impl, "--data_root", data,
                      "--run_name", name, "--out_dir", out] + shlex.split(a.extra))
            note(f"start {name}  (setting {sid})")
            t0 = time.time()
            with open(os.path.join(out, f"log_{name}.txt"), "w") as lf:
                lf.write("$ " + " ".join(shlex.quote(c) for c in cmd) + "\n\n")
                lf.flush()
                rc = subprocess.call(cmd, cwd=HERE, stdout=lf, stderr=subprocess.STDOUT)
            mins = (time.time() - t0) / 60
            if rc == 0:
                open(os.path.join(out, "DONE"), "w").close()
                note(f"end   {name}  ok  {mins:.1f} min")
            elif rc == 3:
                open(os.path.join(out, "NO_FEATURES"), "w").close()
                note(f"end   {name}  NO_FEATURES (dataset has no raw features)")
            else:
                open(os.path.join(out, "FAILED"), "w").write(str(rc))
                note(f"end   {name}  FAILED exit={rc} after {mins:.1f} min (see log_{name}.txt)")
            current["lock"] = None
            if os.path.exists(lock):
                os.remove(lock)
            build_summary(res)
    finally:
        stop.set()
        for p_ in (flag, current["lock"]):
            if p_ and os.path.exists(p_):
                os.remove(p_)
        build_summary(res)
        note("queue finished")


if __name__ == "__main__":
    main()
