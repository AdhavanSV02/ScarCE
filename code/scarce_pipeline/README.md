# Semi-supervised Evolving Graph Condensation — experiment pipeline (`egc/`)

Version of 5 Nov 2026. Everything built so far (stream_gecc → stream_dygc → stream_bonsai(_tiled) → run_dynamic_stream →
run_queue/colab_run) is merged into **two scripts and one notebook**:

| file | what it is |
|---|---|
| `stream_egc.py` | one run: one dataset, one setting, one condenser, one seed. All loaders, FUSE, the 4 experts, the hedge combiner, the 4 condensers (GECC, DyGC, Bonsai, random), tiled + chunked kNN, evaluation, logging |
| `run_settings.py` | runs the matrix *datasets × settings × condensers × seeds* one after the other, skips finished runs, writes `summary.csv` |
| `run_settings.ipynb` | the same on a local PC, Colab or Kaggle (detects the machine) |
| `shrink_tmall_features.py` | optional: makes Tmall's 3.5 GB feature file (Aliyun) small enough for Drive |
| `requirements.txt` | packages |

## 1. Problem (project notes, 2 Nov 2026) and where each point is enforced

| # | assumption / constraint | in the code |
|---|---|---|
| 1 | graph grows over t = 1..T; G_t = induced graph on all nodes arrived by t (V_1 ⊆ … ⊆ V_T, E_t = all edges among V_t) | `build_stream`: nodes in arrival order, an edge appears when its later endpoint arrives |
| 1(v) | class / feature distribution may drift | real node time where it exists (`ogbn-arxiv-real` by year, Elliptic / DBLP / Tmall / DGraph-Fin snapshots); static graphs use class-stratified random arrival (no drift) |
| 2 | labels are scarce and arrive over time: k per class per step, \|L_t\| ≪ \|V_t\| | `reveal()`: k per class from the train split, newly arrived nodes first, older ones as top-up (`--label_mode scarce`) |
| 3 | features may be unavailable (either all node features are available or none are) | `--feat_mode fuse` (FUSE embedding from structure + revealed labels); datasets without raw features stop with `NO_FEATURES` for raw/both instead of silently switching |
| 4.0 | at every t build G̃_t with \|Ṽ_t\| = r\|V_t\| such that a GCN trained only on G̃_t classifies G_t about as well as a GCN trained on G_t | budget `r·n_t` (r = GECC preset or `--reduction_rate`); `cond_test_*` = GCN trained on G̃_t, tested on G_t; `full_labeled_*` = GCN trained on G_t with the same labels |
| 4.1 | only G_1..G_t and L_t may be used | experts predict before the new labels are used (prequential); features of a node = its arrival snapshot; truth is used only in logged diagnostics and in the clearly marked *oracle* setting |
| 4.2 / 6.2 | building G̃_t must be much cheaper than training a GCN on G_t | time per phase logged every step (`time.condense` vs `time.full_gcn_labeled`), summary `mean_condense_sec` vs `mean_full_gcn_sec` |
| 4.3 | G̃_t evolves from G̃_{t-1} | `--warm_start` (default on): GECC starts its clustering from G̃_{t-1}'s centroids; DyGC keeps its synthetic graph; Bonsai is stateless by design |
| 5 | unlabelled nodes get pseudo-labels instead of being dropped | `--pseudo ensemble`: lp + LaplacianShot + cond_gcn + cond_proto, hedge weights, threshold τ from prequential precision. Nodes without any label in the dataset (Tmall buyers, Elliptic unknown, DGraph-Fin background) stay in the graph as *context* nodes (`--unlabeled context`) |
| 6 | objective: accuracy and F1 of the GCN on G̃_t within budget, small per-step compute | `cond_test_acc`, `cond_test_f1_macro`, binary: `cond_test_f1_pos` (+P/R) |

Research questions → what to compare: (i) can condensation stay close to full-graph training? → `cond_*` vs `full_labeled_*` (`gap_vs_full` in summary.csv);
(ii) what limits it most — the condensation method or the labels? → settings 1→4 (label shortage), 4→7 (pseudo-labels), 7→oracle (pseudo-label noise), and gecc vs random / dygc / bonsai (method).

## 2. The settings (`run_settings.py --settings`)

| setting | features | labels | stream_egc flags | run-name tag |
|---|---|---|---|---|
| 1 | raw | all training labels (default GECC setting) | `--feat_mode raw --label_mode all --pseudo off` | `raw_all` |
| 2 | fuse (featureless) | all | `--feat_mode fuse --label_mode all --pseudo off` | `fuse_all` |
| 3 | both (raw ⊕ FUSE) | all | `--feat_mode both …` | `both_all` |
| 4 | raw | scarce | `--label_mode scarce --pseudo off` | `raw_scarce` |
| 5 | fuse | scarce | | `fuse_scarce` |
| 6 | both | scarce | | `both_scarce` |
| 7 | raw | scarce + ensemble pseudo-labels | `--label_mode scarce --pseudo ensemble` | `raw_pseudo` |
| 8 | fuse | scarce + pseudo | | `fuse_pseudo` |
| 9 | both | scarce + pseudo | | `both_pseudo` |
| 10–12 (optional) | raw / fuse / both | scarce + **oracle** pseudo-labels: the nodes the ensemble selects, with their TRUE labels | `--pseudo oracle` | `*_oracle` |

* "all training labels": every node of the train split that has arrived is labelled (the train split = OGB's official split for ogbn-*; for every other dataset a stratified 60/10/30 train/val/test split of the labelled nodes, fixed by the seed — the public Planetoid / Flickr / Reddit splits are not used, so "all labels" means 60 % of the labelled nodes).
* Inside a dataset all settings share the same stream (arrival order, split, T, k, budget r, eval schedule, seed) and the same condenser hyper-parameters. Only the feature mode and the label regime change — one switch at a time.
* `--loss_kappa 0 --restart_extra 0` (new defaults): the condenser no longer uses the experts' prequential loss, so it is identical with and without pseudo-labels. Earlier runs used 0.5 / 4; pass them via `--extra` to reproduce those (the code then reproduces the old script exactly — checked for GECC, DyGC, Bonsai).
* With scarce labels and no pseudo-labels, GECC can make at most one centroid per labelled node, so G̃_t is smaller than the budget (e.g. 70 of 270 on Cora). That is the honest consequence of dropping unlabelled nodes, and it is what pseudo-labels fix.

Condenser: `--condensers gecc` (default) | `dygc` | `bonsai` | `random` (class-stratified random subset — the "does the method matter" baseline).
kNN: `--knn_impl tiled` (default, bounded memory, from stream_dygc_tiled.py) | `chunked` (original) — identical results (checked).

## 3. Datasets and the stream protocol (`DATASETS` in run_settings.py)

| dataset | nodes / classes | features | arrival | T | k | r (budget) | eval | data |
|---|---|---|---|---|---|---|---|---|
| cora, citeseer, pubmed | 2.7k / 3.3k / 19.7k; 7 / 6 / 3 | raw | class-stratified random | 100 | 1 | GECC preset 0.1 | every 10 | auto (PyG) |
| flickr | 89k / 7 | raw | strat. random | 100 | 1 | 0.01 | 20 | auto (PyG) |
| ogbn-arxiv | 169k / 40 | raw (128) | strat. random (GECC "arxiv") | 100 | 1 | 0.01 | 20 | auto (OGB) |
| ogbn-arxiv-real | same graph | raw | **by publication year** (GECC "arxiv-real") | 100 | 1 | 0.01 | 20 | auto (OGB) |
| reddit | 233k / 41 | raw (602) | strat. random | 100 | 1 | 0.001 | 20 | auto (PyG Reddit2) |
| ogbn-products | 2.4M / 47 | raw (100) | strat. random | 100 | 1 | 0.001 | 20 | auto (OGB, ~1.4 GB) |
| elliptic | 203k (46k labelled) / 2 | raw (165) | 49 natural snapshots | 49 | 1 | 0.1 | 7 | auto (PyG) — unknown txs = context nodes |
| dgraphfin | 3.7M / 2 (+ background) | raw (17) | first-edge day, 20 snapshots | 20 | 5 | 0.01 | 5 | **manual**: `dgraphfin.npz` in the data folder (registration) |
| dblp | 28k / 10 | DeepWalk (128) | first-edge year, 20 snapshots | 20 | 5 | 0.01 | 5 | auto (SpikeNet Dropbox) |
| tmall | 577k (81k labelled items) / 5 | **none** (Aliyun only) | first purchase, 20 snapshots | 20 | 5 | 0.01 | 5 | auto (Dropbox); buyers = context nodes |

* Groups: `small` = cora citeseer pubmed dblp elliptic · `medium` = flickr ogbn-arxiv ogbn-arxiv-real tmall · `large` = reddit ogbn-products dgraphfin.
* Changes against earlier runs: ogbn-arxiv now uses class-stratified random arrival (GECC's arxiv); our older arxiv numbers used `strat_temporal` (year order inside each class) — pass `--extra "--arrival strat_temporal"` to repeat those. Elliptic now keeps unknown transactions as context nodes (constraint 5); earlier Elliptic runs dropped them.
* Tmall settings with raw / both are marked `NO_FEATURES` unless Tmall's features are provided (`data/tmall/tmall.npy` next to the scripts, see `shrink_tmall_features.py`).
* Feasibility on a free T4 (untested for reddit, products, dgraphfin): small group minutes per run; arxiv / tmall ~20–30 min per pseudo-label run; reddit likely < 1 h; ogbn-products and dgraphfin may exceed free Colab RAM — use Kaggle (≈29 GB RAM) and run them last.

## 4. Output

```
results/
  cora_gecc_raw_all_s1/
      stream_cora_gecc_raw_all_s1.json     # args, summary, per-step logs
      log_cora_gecc_raw_all_s1.txt         # full console log (first line = exact command)
      DONE                                 # or NO_FEATURES / FAILED (exit code inside); RUNNING while in progress
  summary.csv / summary.json               # one row per run (final eval step + averages + timing)
  queue.log                                # start / end / skip of every run (all workers)
  _workers/                                # heartbeat of every live queue
```
Run name = `<dataset>_<condenser>_<feat>_<labels>_s<seed>` (`-chunked` after the condenser if `--knn_impl chunked`).

Per step (`logs`): `t, n, m, n_lab, n_new_lab, n_pseudo, n_syn, budget, time{features, experts, condense, eval_condensed, full_gcn_labeled, …}, gpu_peak_gb`; at eval steps `cond_test_{acc, std, f1_macro, f1_pos, prec_pos, rec_pos}`, `full_labeled_*`, `full_pseudo_*`, `n_test`.
With pseudo-labels additionally: expert weights `w`, `tau`, prequential `nll_<expert>`, `acc_<expert>`, `preq_loss`; pseudo-label quality on the unlabelled nodes (never fed back): `pseudo_acc / pseudo_cov / pseudo_prec`, per expert `pl_acc_<e>, pl_cov_<e>, pl_prec_<e>`, `pl_agree_frac / pl_agree_acc` (all experts agree), `pl_ece` (calibration), per class `pl_n_sel_c, pl_prec_c, pl_rec_c`, `stream_test_*` (ensemble on the test nodes).
`summary`: `final` (last eval step), `mean_over_eval_steps` (`avg_cond_test_acc`, … — comparable to GECC's "Ev" average), `minutes`, `mean_condense_sec`, `mean_full_gcn_sec`.

## 5. How to run

Notebook (`run_settings.ipynb`), cell 1: `DATASETS`, `SETTINGS`, `CONDENSERS`, `SEEDS`, `KNN_IMPL`, `EXTRA` → Run all.
* **Local PC** (VS Code, WSL, `gecc` env): open the `egc` folder, open the notebook, kernel `gecc`. Data go to `~/egc_data`.
* **Colab**: scripts in `My Drive/DScMinorScripts/egc`; File → Open notebook → Drive → `egc/run_settings.ipynb`; Runtime → T4 GPU; Run all. Results go to Drive.
* **Kaggle**: upload `stream_egc.py`, `run_settings.py` as a private Dataset; new notebook → import `run_settings.ipynb`; Accelerator GPU T4, Internet on, + Add Input → the dataset; Save Version → Save & Run All (Commit). Download `results.zip` from Output and unzip it into the `results` folder used elsewhere, so finished runs are skipped.

**Several sessions on one results folder** (e.g. the notebook opened on a second PC while Colab runs): every queue
writes a heartbeat in `results/_workers/` (refreshed every minute) and every run in progress a `RUNNING` lock. A second
notebook sees the live queue and only waits for it (cell 5); with `PARALLEL = True` it joins as a second worker and takes
only runs nobody else has started, so no run is done twice. Locks of a dead session (no heartbeat for 10 min) are
ignored and that run is redone. Drive sync between a PC and Colab can lag by a minute, so start the second worker a
couple of minutes after the first.

**Code versions and re-runs.** Every result records `code_version` (in its JSON args and in summary.csv; results made
before 5 Nov 2026 b have none = version "a"). `RERUN = '^pubmed_'` (notebook) / `--rerun '^pubmed_'` re-runs matching runs
that were made by an OLDER version: the old folder (JSON, log, DONE) is moved to `results/_superseded/<run>__<time>/`, never
deleted, and runs already made with the current code are never redone. Version b (5 Nov 2026) fixed fuzzy c-means for
fuzziness close to 1 (PubMed preset 1.1 overflowed to NaN in version a: all 9 PubMed runs of version a are invalid;
Cora / Citeseer (1.3) and the k-means datasets give identical results in both versions).

Command line: `python run_settings.py --datasets small --settings 1-9 --condensers gecc` (see `python run_settings.py -h`).
A single run: `python stream_egc.py --dataset cora --feat_mode raw --label_mode scarce --pseudo ensemble --condenser gecc`.

## 6. Checks done before release (CPU, small / synthetic graphs)
* all 12 setting combinations run; GECC, DyGC, Bonsai, random run; tiled = chunked kNN (identical logs)
* with `--loss_kappa 0.5 --restart_extra 4` the new pipeline reproduces stream_bonsai_tiled.py + run_dynamic_stream.py exactly (GECC, DyGC, Bonsai)
* loaders: Cora (download), DBLP / Tmall / Elliptic formats (synthetic files), ogbn-arxiv-real name + preset; Tmall raw → NO_FEATURES
* driver: 36-run matrix, resume (all skipped on restart), summary.csv; notebook end-to-end in local mode
* not run here: real downloads of OGB / Reddit / Flickr / Elliptic / SpikeNet data, GPU, Colab, Kaggle
