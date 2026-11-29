# Results

Each baseline run has its own folder with a short name: dataset, baseline, then (where they apply) the feature
source (B2), the budget `r` (omitted = the dataset's default), the pseudo-label chains run together (B3) and the
seed, e.g. `products_bl3_r0.025_lp-gcn-proto_s1`. The full run name, which encodes every setting (labels per class,
split, model selection, condensed-graph-only `nofull`, number of steps), is in `RUN_NAMES.csv` and in each run's
`config.json` / `summary.json`. Inside every run folder:

| file | content |
|---|---|
| `config.json` | every argument of the run |
| `steps.jsonl` | one line per step: accuracy / F1 of every model, times, storage, pseudo-label precision and coverage |
| `summary.json` | means after the warm-up (`after_warmup_mean`), cumulative times, final-step values |
| `log.txt` | the run log |
| `DONE` | present when all steps finished |

(The scripts write these files with the run name appended, e.g. `summary_<run>.json`; they were shortened here so
that every path stays within the Windows path-length limit.)

`INDEX_runs.csv` and `INDEX_accuracy.csv` list every run and its mean accuracies (rebuild with
`python tools/index_results.py`).

| folder | what it holds | used in the dissertation |
|---|---|---|
| `baselines_seed1/bl1, bl2, bl3` | B1 on arxiv, Reddit, products, Tmall; B2 and B3 on arxiv and Reddit (HPC / Colab), seed 1 | Tables 5.3-5.8, Figures 5.2-5.9 |
| `baselines_seed1/products_bl2_bl3_condensed_only` | B2 and B3 on ogbn-products, condensed graph only (Kaggle); `_logs_v1-v3` = the three sessions | Tables 5.6, 5.7, 5.9 |
| `baselines_seed1/hpc_logs` | SLURM job logs | - |
| `budgets_r2.5_r5/kaggle_p1a_resume` | arxiv B1/B2/B3 at 2.5%, arxiv B3 at 5%, products B1/B2 at 2.5%, Tmall B1 at 2.5% | Section 5.7, Tables 5.10-5.11 |
| `budgets_r2.5_r5/kaggle_p1c_budgets_reddit` | Reddit B1/B2/B3 at 2.5%, Reddit B3 at 5% | Section 5.7, Tables 5.10-5.11 |
| `budgets_r2.5_r5/kaggle_p1a_resume2` | ogbn-products B3 at 2.5% (both chains, finished), with the job logs | Section 5.7, Table 5.11 |
| `budgets_r2.5_r5/kaggle_p1a_budgets` | log of the first session of the same plan (its finished runs are repeated in `kaggle_p1a_resume`) | - |
| `seed2` | seed 2 at the default budgets: arxiv B1/B2, Reddit B1/B2/B3 (arxiv B3 being resumed) | not yet |
| `nine_settings_gecc` | the 9-setting preliminary study on Cora, Citeseer, PubMed, DBLP, Elliptic, Flickr, ogbn-arxiv (`summary.csv`) | Section 5.1, Table 5.1, Figure 5.1 |
| `condensers_dygc_bonsai` | DyGC and Bonsai as condensers on arxiv, DBLP, Tmall (`_invalid_tmall_no_edges`: early invalid runs, kept for the record) | Section 5.1.1, Table 5.2 |
| `lp_baseline` | label propagation on the full graph vs the condensed GCN | Section 5.1 |
| `early_gecc_reproduction`, `early_baseline1_gecc_all_labels` | static / incremental GECC reproduction on Cora, Citeseer, PubMed; B1 with all labels on arxiv | Chapter 3 (background) |
