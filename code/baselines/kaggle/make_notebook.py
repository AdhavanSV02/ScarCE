#!/usr/bin/env python
"""make_notebook.py - writes a Kaggle notebook (+ kernel-metadata.json) that runs a list of baseline jobs.

Usage:  python make_notebook.py <session>      (sessions are defined in plan.py)

Each session has one or two LANES; a lane is a list of jobs run one after the other on its own GPU (T4 x2), with its
own results root (results/<lane>/bl1|bl2|bl3 and results/<lane>/tuned_presets.json), so two processes never write the
same file. The scripts come from the Kaggle dataset adhavansv02/egc-bl-scripts. Results of an earlier session can be
attached (kernel_sources); their results/ folder is copied in first, so unfinished runs resume from their checkpoint
and finished runs are skipped.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from plan import SESSIONS, KAGGLE_USER, SCRIPTS_DATASET  # noqa: E402


def code(src):
    return dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=src.strip("\n"))


def md(src):
    return dict(cell_type="markdown", metadata={}, source=src.strip("\n"))


SETUP = r'''
import os, sys, glob, json, shutil, subprocess, time, zipfile, signal
START = time.time()
WORK = '/kaggle/working'
RESULTS = os.path.join(WORK, 'results')
CODE, DATA, QROOT = '/tmp/bl_code', '/tmp/bl_data', os.path.join(WORK, 'queue')
for d_ in (RESULTS, CODE, DATA, QROOT):
    os.makedirs(d_, exist_ok=True)

# scripts
src = [p for p in glob.glob('/kaggle/input/**/bl_common.py', recursive=True)]
assert src, 'attach the dataset egc-bl-scripts'
for f in glob.glob(os.path.join(os.path.dirname(src[0]), '*.py')):
    shutil.copy(f, CODE)
print('scripts:', sorted(os.listdir(CODE)))

# results of earlier sessions (resume): copy every attached results/ folder in (newer files win)
for r in glob.glob('/kaggle/input/**/results', recursive=True):
    if os.path.isdir(r) and not r.startswith(WORK):
        print('resuming from', r)
        shutil.copytree(r, RESULTS, dirs_exist_ok=True)

# PyG Reddit2 raw files from an attached dataset (avoids the Google Drive download quota)
for f_ in glob.glob('/kaggle/input/**/feats.npy', recursive=True):
    src_ = os.path.dirname(f_)
    if all(os.path.exists(os.path.join(src_, x)) for x in ('adj_full.npz', 'class_map.json', 'role.json')):
        raw_ = os.path.join(DATA, 'Reddit2', 'raw')
        os.makedirs(raw_, exist_ok=True)
        for x in ('adj_full.npz', 'feats.npy', 'class_map.json', 'role.json'):
            if not os.path.exists(os.path.join(raw_, x)):
                os.symlink(os.path.join(src_, x), os.path.join(raw_, x))
        print('Reddit2 raw files from', src_)
        break

import importlib.util
need = [p for m, p in {'ogb': 'ogb', 'torch_geometric': 'torch_geometric', 'psutil': 'psutil'}.items()
        if importlib.util.find_spec(m) is None]
if need:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q'] + need, check=False)
import torch, psutil
assert torch.cuda.is_available(), 'no GPU'
NGPU = torch.cuda.device_count()
for i in range(NGPU):
    print(f'GPU {i}: {torch.cuda.get_device_name(i)} {torch.cuda.get_device_properties(i).total_memory / 2**30:.1f} GB')
print(f'torch {torch.__version__} | RAM {psutil.virtual_memory().total / 2**30:.0f} GB')
'''

PREFETCH = r'''
for ds in DATASETS:
    t0 = time.time()
    r = subprocess.run([sys.executable, '-c', f"""
import sys; sys.path.insert(0, {CODE!r})
import bl_common as C
raw = C.load_dataset({ds!r}, {DATA!r})
print({ds!r}, len(raw.y), 'nodes')
"""], capture_output=True, text=True, input='y\n', cwd=CODE)
    print(r.stdout[-500:], r.stderr[-2000:] if r.returncode else '', f'{(time.time() - t0) / 60:.1f} min')
    assert r.returncode == 0, f'download of {ds} failed'
'''

LAUNCH = r'''
SCRIPT = {'bl1': 'bl1_condensation.py', 'bl2': 'bl2_features.py', 'bl3': 'bl3_pseudolabels.py'}
drivers = {}
for lane, jobs in LANES.items():
    gpu = int(lane[-1]) if NGPU > 1 else 0
    qdir = os.path.join(QROOT, lane)
    os.makedirs(qdir, exist_ok=True)
    res_root = os.path.join(RESULTS, lane)
    qjobs = []
    for name, bl, args in jobs:
        cmd = [sys.executable, '-u', os.path.join(CODE, SCRIPT[bl]), '--data', DATA,
               '--results', os.path.join(res_root, bl)] + args
        qjobs.append(dict(name=name, cmd=cmd, log=os.path.join(qdir, name.replace(' ', '_') + '.txt')))
    qfile = os.path.join(qdir, 'queue.json')
    json.dump(dict(gpus=[gpu], stagger_sec=0, cwd=CODE, jobs=qjobs), open(qfile, 'w'), indent=1)
    drivers[lane] = subprocess.Popen([sys.executable, '-u', os.path.join(CODE, 'queue_driver.py'), qfile,
                                      os.path.join(qdir, 'status.json')], cwd=CODE,
                                     stdout=open(os.path.join(qdir, 'driver.txt'), 'a'), stderr=subprocess.STDOUT,
                                     start_new_session=True)
    print(f'{lane} on GPU {gpu}: ' + ', '.join(j[0] for j in jobs))
    if NGPU == 1 and len(LANES) > 1:
        print('only one GPU: the lanes share it')
'''

WAIT = r'''
def show_status():
    for lane in LANES:
        p = os.path.join(QROOT, lane, 'status.json')
        st = json.load(open(p))['status'] if os.path.exists(p) else {}
        for k, v in st.items():
            print(f'  {lane:6s} {k:34s} {v}')

alive = lambda: any(p.poll() is None for p in drivers.values())
last = 0
while alive() and (time.time() - START) < TIME_BUDGET_H * 3600:
    time.sleep(60)
    if time.time() - last > 1800:
        last = time.time()
        print(time.strftime('%H:%M'), f'{(time.time() - START) / 3600:.1f} h', flush=True)
        show_status()
if alive():
    print(f'time budget of {TIME_BUDGET_H} h reached -> stopping; unfinished runs resume from their checkpoint')
    for lane in LANES:
        open(os.path.join(QROOT, lane, 'STOP'), 'w').close()
    for p in drivers.values():
        try:
            os.killpg(os.getpgid(p.pid), signal.SIGTERM)
        except ProcessLookupError:
            pass
    time.sleep(30)
show_status()

for done in glob.glob(os.path.join(RESULTS, '**', 'DONE'), recursive=True):
    for f in glob.glob(os.path.join(os.path.dirname(done), 'state_*.pt')):
        os.remove(f)
with zipfile.ZipFile(os.path.join(WORK, 'results_small.zip'), 'w', zipfile.ZIP_DEFLATED) as z:
    for f in glob.glob(os.path.join(RESULTS, '**', '*'), recursive=True) + \
             glob.glob(os.path.join(QROOT, '**', '*.txt'), recursive=True):
        if os.path.isfile(f) and not f.endswith(('.pt', '.tmp')):
            z.write(f, os.path.relpath(f, WORK))
print('saved results_small.zip')
'''

SUMMARY = r'''
rows = []
for d_ in sorted(glob.glob(os.path.join(RESULTS, '*', 'bl*', '*'))):
    p = glob.glob(os.path.join(d_, 'steps_*.jsonl'))
    if not p or not os.path.isdir(d_):
        continue
    st_ = [json.loads(l) for l in open(p[0]) if l.strip()]
    ev = [r for r in st_ if r.get('evaluated') and not r.get('warmup')]
    keys = sorted({k for r in ev for k in r if k.endswith('_unlab_acc')})
    for k in keys:
        v = [r[k] for r in ev if r.get(k) is not None]
        if v:
            rows.append(dict(run=os.path.basename(d_)[:70], done=os.path.exists(os.path.join(d_, 'DONE')),
                             steps=len(st_), model=k[:-len('_unlab_acc')], acc=round(100 * sum(v) / len(v), 2)))
for r in rows:
    print(f"{r['run']:70s} {'DONE' if r['done'] else str(r['steps']):>5s} {r['model']:22s} {r['acc']:6.2f}")
'''


def build(name):
    s = SESSIONS[name]
    datasets = sorted({a[a.index('--datasets') + 1] for jobs in s['lanes'].values() for _, _, a in jobs})
    settings = (f"SESSION = {name!r}\nTIME_BUDGET_H = {s.get('time_budget_h', 11.3)}\n"
                f"DATASETS = {datasets!r}\nLANES = {json.dumps(s['lanes'], indent=1)}\n")
    cells = [md(f"# EGC baselines on Kaggle: session `{name}`\n\n{s['about']}\n\n"
                "Each lane runs its jobs one after the other on its own GPU. Jobs checkpoint every step: attach this "
                "notebook's output to the next version to resume unfinished runs."),
             code(settings), code(SETUP), md("## Datasets (downloaded once)"), code(PREFETCH),
             md("## Run"), code(LAUNCH), code(WAIT), md("## Summary (mean accuracy after the warm-up)"), code(SUMMARY)]
    nb = dict(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                     "language_info": {"name": "python"}}, nbformat=4, nbformat_minor=4)
    out = os.path.join(HERE, name)
    os.makedirs(out, exist_ok=True)
    slug = f"egc-{name}".replace('_', '-')
    json.dump(nb, open(os.path.join(out, f"{slug}.ipynb"), "w", encoding="utf-8"), indent=1)
    meta = dict(id=f"{KAGGLE_USER}/{slug}", title=slug, code_file=f"{slug}.ipynb", language="python",
                kernel_type="notebook", is_private=True, enable_gpu=True, enable_internet=True,
                dataset_sources=[SCRIPTS_DATASET] + s.get("datasets", []), kernel_sources=s.get("resume_from", []), competition_sources=[])
    json.dump(meta, open(os.path.join(out, "kernel-metadata.json"), "w"), indent=1)
    print("wrote", out)


if __name__ == "__main__":
    for n in sys.argv[1:]:
        build(n)
