# ScarCE: Scarce-label Condensation of Evolving graphs

Code and results for the minor project dissertation *Scarce-label Condensation of Evolving Graphs*
(Adhavan S V, IMS23015; supervisor Dr Saptarshi Bej; School of Data Science, IISER Thiruvananthapuram, December 2026).

ScarCE keeps a small synthetic (condensed) graph up to date while a graph grows step by step, with one revealed
label per class per step and, optionally, no node features. At every step:

1. Features are taken as they are (raw) or generated incrementally with FUSE.
2. A pool of experts predicts every node. The experts are label propagation, LaplacianShot, the GCN trained on the
   previous condensed graph, and its class prototypes. A prequential Hedge scores them on the new labels before
   using them.
3. Confident ensemble predictions become pseudo-labels.
4. Each class is clustered into its share of synthetic nodes (GECC-style), warm-started from the previous
   condensed graph. This step uses no gradient optimisation and no GNN on the full graph.
5. A GCN trained only on the condensed graph labels the whole graph. The condensed graph and its GCN become
   experts at the next step.

## Layout

```
code/
  scarce_pipeline/        stream_egc.py: the pipeline (data loaders, stream, FUSE, experts + Hedge, the GECC / DyGC /
                          Bonsai / random condensers, evaluation). run_settings.py / .ipynb: the 9-setting matrix.
                          lp_baseline.py, shrink_tmall_features.py, requirements.txt, and a detailed README.
  baselines/              The three baseline studies reported in the dissertation (Chapter 5):
                            bl1_condensation.py  B1: condensed vs full graph, evolving vs frozen vs rebuilt, cost
                            bl2_features.py      B2: featureless inputs (FUSE, DeepWalk, FastRP, degree; raw for reference)
                            bl3_pseudolabels.py  B3: pseudo-label chains (ensemble, single experts, self-training, oracle)
                            bl_common.py         stream, splits, labels, GECC, warm-up tuning (shared)
                            queue_driver.py, baselines.ipynb (local / Colab), stream_egc.py (copy, imported by bl_common)
                          hpc/        SLURM scripts and environment set-up for the IISER TVM HPC
                          kaggle/     plan.py (the run plan), make_notebook.py, notebooks/ (one per Kaggle session)
                          kaggle_products_nofull/  ogbn-products B2/B3 on the condensed graph only (no full-graph GCN)
  condensers_dygc_bonsai/ The earlier streaming scripts with the DyGC and Bonsai condensers (+ dygc.patch)
  early_versions/         Static/incremental GECC reproduction, first single-dataset baseline scripts
  figures/                Scripts that draw the dissertation figures from results/ (figs_data.py, figs_schematic.py)
results/                  Every run, one folder per run (see results/README.md)
  INDEX_runs.csv          one row per baseline run: dataset, baseline, budget, seed, finished?, folder
  INDEX_accuracy.csv      mean accuracy on the unlabelled nodes after the warm-up, per run and model
tools/index_results.py    rebuilds the two index files
```

## Installation

Python 3.10+ with a CUDA GPU (a P100 or T4 with 16 GB was used; ogbn-products needs a 16 GB GPU).

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu118   # PyTorch 2.5.1 was used
pip install -r requirements.txt
```

The datasets download automatically on first use: ogbn-arxiv and ogbn-products from OGB; Reddit2, Cora, Citeseer and
Elliptic through PyTorch Geometric; DBLP and Tmall from the SpikeNet repository. They go to `--data`, which defaults to
`code/baselines/data`.

## Reproducing the dissertation results

Every script resumes from its checkpoint when run again with the same arguments, and writes
`<results>/<run>/{config_,log_,steps_,summary_}*` plus `DONE` when finished.

```bash
cd code/baselines
# B1: condensation vs full graph (Tables 5.3-5.5); default budgets: arxiv 1%, Reddit 0.1%, products 0.1%, Tmall 1%
python bl1_condensation.py --datasets ogbn-arxiv-real,reddit,ogbn-products,tmall --seeds 1
# B2: featureless inputs (Tables 5.6-5.7)
python bl2_features.py --datasets ogbn-arxiv-real,reddit --seeds 1
python bl2_features.py --datasets ogbn-products --no_full --dw_walks 4 --dw_walk_len 10 --seeds 1
# B3: pseudo-labels (Tables 5.8-5.9)
python bl3_pseudolabels.py --datasets ogbn-arxiv-real,reddit --seeds 1
python bl3_pseudolabels.py --datasets ogbn-products --no_full --seeds 1
# Larger budget (Section 5.7): add --reduction_rate 0.025 (or 0.05) --no_full
python bl1_condensation.py --datasets ogbn-arxiv-real --reduction_rate 0.025 --no_full --seeds 1
```

The exact commands used on Kaggle are in `code/baselines/kaggle/plan.py` and the notebooks next to it. The commands
used on the HPC are in `code/baselines/hpc/`. Each run's `config_*.json` records all of its arguments.

The 9-setting preliminary study (raw / FUSE / both features × all / scarce / pseudo labels, Section 5.1):

```bash
cd code/scarce_pipeline
python run_settings.py --help
```

## Main results (seed 1, mean accuracy on unlabelled nodes after the warm-up)

| Dataset (budget) | Full graph | Condensed (evolving) | Retention | Frozen at step 1 | Speed-up per step |
|---|---|---|---|---|---|
| ogbn-arxiv (1%) | 54.9 | 53.9 | 98.2% | 7.8 | 12.6× |
| Reddit (0.1%) | 91.6 | 90.0 | 98.3% | 33.7 | 46× |
| ogbn-products (0.1%) | 55.8 | 50.9 | 91.2% | 13.1 | 188× |
| Tmall (1%) | 26.4 | 25.9 | 98.1% | 27.2 | – |

With a 2.5% budget the condensed graph reaches 55.0 (arxiv), 92.4 (Reddit), 53.3 (products) and 25.4 (Tmall).
Pseudo-labels from the expert ensemble add 2.9 points on arxiv (54.0 → 56.9), change little on Reddit (−0.5) and hurt
on products (−8.5). The full discussion is in Chapter 5 of the dissertation.

## Status of the runs

- Seed 1, all reported experiments: finished.
- Budgets 2.5% / 5% (seed 1, condensed graph only): all finished (ogbn-products B3 at 2.5%
  finished in session `p1a_resume2`).
- Seed 2 (`results/seed2`): arxiv B1/B2 and Reddit B1/B2/B3 finished. arxiv B3 stopped at step 84 of 100 and is being
  resumed (session `p2_s3`). Seed 3 is planned.

Model checkpoints (`state_*.pt`, about 1 GB) and the datasets are not included.

## Acknowledgements

The pipeline builds on GECC (Gong et al., KDD 2026), DyGC (Chen et al., 2025), Bonsai (Gupta et al., ICLR 2025),
FUSE (Chakraborty et al., 2025) and LaplacianShot (Ziko et al., ICML 2020). Please cite those works when you use the
corresponding components.
