#!/usr/bin/env python
"""Collect every baseline run under results/ into one table.

Walks results/ for the summary.json file of every run (written by code/baselines/bl*.py) and writes
results/INDEX_runs.csv (one row per run) and results/INDEX_accuracy.csv (one row per run
and model: mean accuracy on the unlabelled nodes after the warm-up).

Usage:  python tools/index_results.py
"""
import csv
import glob
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")


def parse_run(name):
    m = re.match(r"(?P<ds>.+?)_bl(?P<bl>\d)_", name)
    r = re.search(r"_r(?P<r>[0-9.]+)_", name)
    s = re.search(r"_s(?P<s>\d+)$", name)
    return (m.group("ds") if m else "", "B" + m.group("bl") if m else "",
            r.group("r") if r else "default", s.group("s") if s else "")


def main():
    runs, accs = [], []
    for f in sorted(glob.glob(os.path.join(RES, "**", "summary*.json"), recursive=True)):
        d = json.load(open(f))
        if not isinstance(d, dict) or "_bl" not in str(d.get("run", "")):
            continue                                   # not a baseline run (e.g. nine_settings_gecc/summary.json)
        folder = os.path.dirname(f)
        name = d.get("run", os.path.basename(folder))
        ds, bl, r, s = parse_run(name)
        rel = os.path.relpath(folder, ROOT).replace(os.sep, "/")
        runs.append({"baseline": bl, "dataset": ds, "budget_r": r, "seed": s,
                     "condensed_only": "nofull" in name,
                     "steps": d.get("steps"), "evaluated_after_warmup": d.get("evaluated_after_warmup"),
                     "finished": os.path.exists(os.path.join(folder, "DONE")),
                     "minutes": round(d.get("minutes", 0) or 0, 1), "path": rel})
        for k, v in sorted((d.get("after_warmup_mean") or {}).items()):
            if k.endswith("_unlab_acc") and isinstance(v, (int, float)):
                accs.append({"baseline": bl, "dataset": ds, "budget_r": r, "seed": s,
                             "model": k[: -len("_unlab_acc")], "mean_unlab_acc": round(100 * v if v <= 1 else v, 2),
                             "path": rel})
    for out, rows in (("INDEX_runs.csv", runs), ("INDEX_accuracy.csv", accs)):
        with open(os.path.join(RES, out), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"{out}: {len(rows)} rows")


if __name__ == "__main__":
    main()
