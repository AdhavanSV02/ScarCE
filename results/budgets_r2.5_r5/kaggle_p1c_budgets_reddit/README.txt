Kaggle session p1c_budgets_reddit (kernel adhavansv02/egc-p1c-budgets-reddit v1), run 2026-11-28.
Fetched 2026-11-28. Plan: 02_Code/3_baselines/kaggle_runs/plan.py (phase 1, part C).
Seed 1, condensed graph only (--no_full). Reddit2 raw files came from the private dataset adhavansv02/egc-reddit2-raw.
Full-graph reference = default-budget seed-1 runs in ../bl1, ../bl2, ../bl3 (reddit_*).

Layout (same as ../kaggle_p1a_budgets): lanes gpu0/gpu1 merged into bl1/ bl2/ bl3/;
  bl*/summary_gpu<lane>.csv, tuned_presets_gpu<lane>.json, _logs/gpu0|gpu1 (queue driver, per-job stdout, status.json),
  _logs/kernel_egc-p1c-budgets-reddit.log, _logs/results_small.zip (original Kaggle output, untouched)

Status: all 4 jobs DONE (100/100 steps)
  reddit B1 r0.025, reddit B2 r0.025 (lane gpu0); reddit B3 r0.025, reddit B3 r0.05 (lane gpu1)
