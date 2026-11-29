Kaggle session p1a_resume (kernel adhavansv02/egc-p1a-resume v1), finished 2026-11-28 ~12:43 (Kaggle time).
Fetched 2026-11-28. Resumes the 3 unfinished jobs of ../kaggle_p1a_budgets (from that kernel's state_*.pt checkpoints).
Seed 1, condensed graph only (--no_full).

Only the 3 resumed run folders are kept here. Every other file in the kernel output was byte-identical to
../kaggle_p1a_budgets and was left out (the full original output is in _logs/results_small.zip, untouched).
The step logs / steps_*.jsonl here contain the full history (steps 1..N), so they supersede the partial copies in
../kaggle_p1a_budgets/bl3 for these three runs.

Layout
  bl3/<run>/                 the 3 resumed runs
  bl3/summary_gpu0.csv       lane gpu0 bl3 summary (now includes arxiv r0.05)
  _logs/gpu0, _logs/gpu1     queue driver, per-job stdout, status.json
  _logs/kernel_egc-p1a-resume.log, _logs/results_small.zip

Status
  DONE        arxiv B3 r0.05                      100/100 steps (84 min total)
  UNFINISHED  products B3 experts r0.025          86/100 steps (was 66), CUDA OOM again
  UNFINISHED  products B3 none-ens-oracle r0.025  79/100 steps (was 63), CUDA OOM again
  The new OOM is in weighted_balanced_clustering -> _assign/_sqd (stream_egc.py:998-1005, the chunked
  |X| x k distance in kmeans++/Lloyd), not in proto_expert any more. That chunk also needs a cap before resuming.
  state_*.pt in the two products folders are the checkpoints to resume from.
