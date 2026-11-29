Kaggle session p1a_budgets (kernel adhavansv02/egc-p1a-budgets v2), run 2026-11-27 17:58 -> 2026-11-28 05:17.
Fetched 2026-11-28. Plan: 02_Code/3_baselines/kaggle_runs/plan.py (phase 1, part A).
Seed 1, condensed graph only (--no_full). Full-graph reference = default-budget seed-1 runs in ../bl1, ../bl2, ../bl3,
../products_nofull_kaggle (products B2/B3).

Layout: the notebook's two lanes (gpu0, gpu1) are merged into bl1/ bl2/ bl3/. Per-lane files keep a lane suffix:
  bl*/summary_gpu0.csv, summary_gpu1.csv  (column sets differ between lanes, so not concatenated)
  tuned_presets_gpu0.json, tuned_presets_gpu1.json
  _logs/gpu0, _logs/gpu1  (queue driver, per-job stdout, status.json)
  _logs/kernel_egc-p1a-budgets.log, _logs/results_small.zip (original Kaggle output, untouched)

Status
  finished (DONE): arxiv B1/B2/B3 r0.025, tmall B1 r0.025, products B1 r0.025, products B2 fuse / raw-fastrp-degree /
                   deepwalk r0.025
  UNFINISHED:
    arxiv B3 r0.05                       83/100 steps, stopped by the 11.3 h time budget (state_*.pt checkpoint kept)
    products B3 none-ens-oracle r0.025   63/100 steps, CUDA OOM in proto_expert (torch.cdist chunk, stream_egc.py:905)
    products B3 experts r0.025           66/100 steps, same OOM
  Resume: attach this kernel's output to the next version (the notebook copies results/ back in), after making the
  proto_expert chunk smaller for products.
