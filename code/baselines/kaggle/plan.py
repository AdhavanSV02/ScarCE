"""plan.py - the Kaggle sessions (one session = one notebook run of at most ~11.3 h on T4 x2).

A job is (name, baseline, arguments). Plan agreed on 2026-11-27:
  phase 1  budgets 0.025 / 0.05, condensed graph only (--no_full); the full-graph reference is the seed-1 run at the
           default budget. Without pseudo-labels the condensed graph is capped by the labelled nodes (k = 1), so
           budgets 0.025 and 0.05 give identical graphs in B1 / B2: they run at 0.025 only. B3 runs at both
           (products: 0.025 only).
  phase 2  seeds 2 and 3 of B1-B3 at the default budgets (full graph included, except products: --no_full)
  phase 3  k = 1, 5, 10, 20 in the featureless setting with and without pseudo-labels
"""
KAGGLE_USER = "adhavansv02"
SCRIPTS_DATASET = "adhavansv02/egc-bl-scripts"
REDDIT2_RAW = "adhavansv02/egc-reddit2-raw"   # PyG Reddit2 raw/ files (Google Drive quota fails often)


def J(name, bl, ds, *extra, seed="1"):
    return [name, bl, ["--datasets", ds, "--seeds", seed] + list(extra)]


NF = "--no_full"
R025, R05 = ["--reduction_rate", "0.025"], ["--reduction_rate", "0.05"]
DW_PRODUCTS = ["--dw_walks", "4", "--dw_walk_len", "10"]          # as in the seed-1 products runs

PRODUCTS_R025 = [J("products B1 r0.025", "bl1", "ogbn-products", *R025, NF),
                 J("products B2 fuse r0.025", "bl2", "ogbn-products", *R025, NF, "--features", "fuse"),
                 J("products B2 raw-fastrp-degree r0.025", "bl2", "ogbn-products", *R025, NF,
                   "--features", "raw,fastrp,degree"),
                 J("products B3 none-ens-oracle r0.025", "bl3", "ogbn-products", *R025, NF,
                   "--chains", "none,ensemble,oracle"),
                 J("products B3 experts r0.025", "bl3", "ogbn-products", *R025, NF,
                   "--chains", "lp,cond_gcn,cond_proto"),
                 J("products B2 deepwalk r0.025", "bl2", "ogbn-products", *R025, NF,
                   "--features", "deepwalk", *DW_PRODUCTS)]


def P2_ARXIV(seed):          # seed-1 reference: ../bl1, ../bl2, ../bl3 (full graph included)
    return [J(f"arxiv B1 s{seed}", "bl1", "ogbn-arxiv-real", seed=seed),
            J(f"arxiv B2 s{seed}", "bl2", "ogbn-arxiv-real", seed=seed),
            J(f"arxiv B3 s{seed}", "bl3", "ogbn-arxiv-real", seed=seed)]


def P2_REDDIT(seed):
    return [J(f"reddit B1 s{seed}", "bl1", "reddit", seed=seed),
            J(f"reddit B2 s{seed}", "bl2", "reddit", seed=seed),
            J(f"reddit B3 s{seed}", "bl3", "reddit", seed=seed)]


def P2_PRODUCTS(seed):       # condensed only, same feature / chain split as the seed-1 runs (../products_nofull_kaggle)
    return [J(f"products B1 s{seed}", "bl1", "ogbn-products", NF, seed=seed),
            J(f"products B2 deepwalk s{seed}", "bl2", "ogbn-products", NF, "--features", "deepwalk", *DW_PRODUCTS,
              seed=seed),
            J(f"products B2 fuse s{seed}", "bl2", "ogbn-products", NF, "--features", "fuse", seed=seed),
            J(f"products B2 raw-fastrp-degree s{seed}", "bl2", "ogbn-products", NF, "--features", "raw,fastrp,degree",
              seed=seed),
            J(f"products B3 none-ens-oracle s{seed}", "bl3", "ogbn-products", NF, "--chains", "none,ensemble,oracle",
              seed=seed),
            J(f"products B3 experts s{seed}", "bl3", "ogbn-products", NF, "--chains", "lp,cond_gcn,cond_proto",
              seed=seed)]



# ---- phase 3 (k study, seed 1; decided 2026-11-29: all four datasets, all five B2 feature sets; k = 1 and 5 only,
#      k = 10 / 20 dropped the same day to fit the Kaggle quota) ----
# B2 = no pseudo-labels, B3 = pseudo-labels with --features fuse. Full graph only on arxiv / Reddit and only for raw
# and FUSE; everything else condensed only. k = 1 B2 runs already exist (seed 1, default k) except on Tmall.
def KL(k):
    return ["--k_labels", str(k)]


def P3_BIG(tag, ds, k, b2=True):        # arxiv / Reddit
    b2_jobs = [J(f"{tag} B2 raw-fuse k{k}", "bl2", ds, *KL(k), "--features", "raw,fuse"),
               J(f"{tag} B2 dw-fastrp-degree k{k}", "bl2", ds, *KL(k), NF, "--features", "deepwalk,fastrp,degree")]
    return (b2_jobs if b2 else []), [J(f"{tag} B3 fuse k{k}", "bl3", ds, *KL(k), "--features", "fuse")]


def P3_PRODUCTS(k, b2=True):
    ds, pre = "ogbn-products", (KL(k) + [NF])
    b2_jobs = [J(f"products B2 fuse k{k}", "bl2", ds, *pre, "--features", "fuse"),
               J(f"products B2 raw-fastrp-degree k{k}", "bl2", ds, *pre, "--features", "raw,fastrp,degree"),
               J(f"products B2 deepwalk k{k}", "bl2", ds, *pre, "--features", "deepwalk", *DW_PRODUCTS)]
    b3_jobs = [J(f"products B3 fuse none-ens-oracle k{k}", "bl3", ds, *pre, "--features", "fuse",
                 "--chains", "none,ensemble,oracle"),
               J(f"products B3 fuse experts k{k}", "bl3", ds, *pre, "--features", "fuse",
                 "--chains", "lp,cond_gcn,cond_proto")]
    return (b2_jobs if b2 else []) + b3_jobs


def P3_TMALL(k):                         # Tmall has no raw features
    return [J(f"tmall B2 k{k}", "bl2", "tmall", *KL(k), NF, "--features", "fuse,deepwalk,fastrp,degree"),
            J(f"tmall B3 fuse k{k}", "bl3", "tmall", *KL(k), NF, "--features", "fuse")]


def P3_BIG_SESSION(tag, ds, k):
    b2, b3 = P3_BIG(tag, ds, k)
    return dict(about=f"Phase 3 (k study): {ds}, k = {k}, seed 1. gpu0: B2 (raw + FUSE with the full graph; DeepWalk, "
                      f"FastRP, degree condensed only); gpu1: B3 with FUSE features (full graph included).",
                datasets=[REDDIT2_RAW] if ds == "reddit" else [], lanes={"gpu0": b2, "gpu1": b3})


SESSIONS = {
    # Reddit2's feats.npy hit Google Drive's download quota on 2026-11-27, so Reddit has its own session (p1c)
    "p1a_budgets": dict(
        about="Phase 1, part A: budgets 0.025 (B1, B2, B3) and 0.05 (B3) on ogbn-arxiv-real; B1 at 0.025 on Tmall; "
              "budget 0.025 (B1, B2, B3) on ogbn-products. Condensed graph only (`--no_full`), seed 1. Only one "
              "products job runs at a time (RAM).",
        lanes={
            "gpu0": [J("arxiv B1 r0.025", "bl1", "ogbn-arxiv-real", *R025, NF),
                     J("arxiv B2 r0.025", "bl2", "ogbn-arxiv-real", *R025, NF),
                     J("arxiv B3 r0.025", "bl3", "ogbn-arxiv-real", *R025, NF),
                     J("arxiv B3 r0.05", "bl3", "ogbn-arxiv-real", *R05, NF)],
            "gpu1": [J("tmall B1 r0.025", "bl1", "tmall", *R025, NF)] + PRODUCTS_R025,
        }),
    # resume of p1a (2026-11-28): arxiv B3 r0.05 hit the time budget at step 83; both products B3 jobs hit a CUDA OOM
    # in proto_expert at steps 63 / 66 (fixed: chunk now scales with the number of prototypes). Same lane names as
    # p1a, so the attached results/<lane>/ checkpoints are found; finished runs are not in the lanes.
    "p1a_resume": dict(
        about="Resume of p1a_budgets: arxiv B3 r0.05 (from step 83) and the two products B3 r0.025 jobs (from steps "
              "63 / 66, after the proto_expert OOM fix). Condensed graph only, seed 1.",
        resume_from=["adhavansv02/egc-p1a-budgets"],
        lanes={
            "gpu0": [J("arxiv B3 r0.05", "bl3", "ogbn-arxiv-real", *R05, NF)],
            "gpu1": [J("products B3 none-ens-oracle r0.025", "bl3", "ogbn-products", *R025, NF,
                       "--chains", "none,ensemble,oracle"),
                     J("products B3 experts r0.025", "bl3", "ogbn-products", *R025, NF,
                       "--chains", "lp,cond_gcn,cond_proto")],
        }),
    "p1a_resume2": dict(
        about="Second resume of the two products B3 r0.025 jobs (from steps 79 / 86), after capping the chunk of the "
              "K-means assignment (_assign) that OOMed in p1a_resume. Condensed graph only, seed 1.",
        resume_from=["adhavansv02/egc-p1a-resume"],
        lanes={
            "gpu1": [J("products B3 none-ens-oracle r0.025", "bl3", "ogbn-products", *R025, NF,
                       "--chains", "none,ensemble,oracle"),
                     J("products B3 experts r0.025", "bl3", "ogbn-products", *R025, NF,
                       "--chains", "lp,cond_gcn,cond_proto")],
        }),
    "p1c_budgets_reddit": dict(
        about="Phase 1, part C: budgets 0.025 (B1, B2, B3) and 0.05 (B3) on Reddit, condensed graph only, seed 1.",
        datasets=[REDDIT2_RAW],
        lanes={
            "gpu0": [J("reddit B1 r0.025", "bl1", "reddit", *R025, NF),
                     J("reddit B2 r0.025", "bl2", "reddit", *R025, NF)],
            "gpu1": [J("reddit B3 r0.025", "bl3", "reddit", *R025, NF),
                     J("reddit B3 r0.05", "bl3", "reddit", *R05, NF)],
        }),
    # ---- phase 2: seeds 2 and 3 at the default budgets (2026-11-29) ----
    "p2_s2": dict(about="Phase 2: seed 2 of B1, B2, B3 on ogbn-arxiv-real (gpu0) and Reddit (gpu1), default budgets, "
                        "full graph included.",
                  datasets=[REDDIT2_RAW], lanes={"gpu0": P2_ARXIV("2"), "gpu1": P2_REDDIT("2")}),
    # p2_s2 (2026-11-29): the arxiv lane needs ~13 h (B1 1.6 h, B2 5.4 h, B3 ~5.2 h), so arxiv B3 s2 hit the time
    # budget at step 84. p2_s3 resumes it on gpu0 (its checkpoint is in results/gpu0) before arxiv B3 / B1 s3;
    # arxiv B2 s3 moved to p3_k1 (gpu0). The Reddit lane (11.1 h in p2_s2) is unchanged.
    "p2_s3": dict(about="Phase 2: resume of arxiv B3 seed 2 (from step 84 of p2_s2), then seed 3 of B3 and B1 on "
                        "ogbn-arxiv-real (gpu0; arxiv B2 s3 runs in p3_k1); seed 3 of B1, B2, B3 on Reddit (gpu1). "
                        "Default budgets, full graph included.",
                  resume_from=["adhavansv02/egc-p2-s2"], datasets=[REDDIT2_RAW],
                  lanes={"gpu0": [P2_ARXIV("2")[2], P2_ARXIV("3")[2], P2_ARXIV("3")[0]], "gpu1": P2_REDDIT("3")}),
    "p2_products_tmall": dict(
        about="Phase 2: seeds 2 and 3 on ogbn-products (B1, B2, B3, condensed only, one job at a time: RAM) on gpu0, "
              "and Tmall B1 (full graph included) on gpu1. Default budgets.",
        lanes={"gpu0": P2_PRODUCTS("2") + P2_PRODUCTS("3"),
               "gpu1": [J("tmall B1 s2", "bl1", "tmall", seed="2"), J("tmall B1 s3", "bl1", "tmall", seed="3")]}),
    # ---- phase 3 sessions ----
    "p3_k1": dict(about="Phase 3 (k study), k = 1: B3 with FUSE features on ogbn-arxiv-real (gpu0) and Reddit (gpu1), "
                        "full graph included (the k = 1 B2 runs exist already). Also phase 2 arxiv B2 seed 3 on gpu0 "
                        "(moved out of p2_s3 for time).",
                  datasets=[REDDIT2_RAW],
                  lanes={"gpu0": [P2_ARXIV("3")[1]] + P3_BIG("arxiv", "ogbn-arxiv-real", 1, b2=False)[1],
                         "gpu1": P3_BIG("reddit", "reddit", 1, b2=False)[1]}),
    "p3_arxiv_k5": P3_BIG_SESSION("arxiv", "ogbn-arxiv-real", 5),
    "p3_reddit_k5": P3_BIG_SESSION("reddit", "reddit", 5),
    # products k = 1 (B3 only) and k = 5 (B2 + B3) in one lane (one products job at a time: RAM); Tmall k = 1, 5 beside
    "p3_products_tmall": dict(
        about="Phase 3 (k study): ogbn-products k = 1 (B3 with FUSE features; the k = 1 B2 runs exist) and k = 5 (B2 "
              "and B3) on gpu0; Tmall k = 1 and 5 (B2 and B3) on gpu1. Condensed only, seed 1.",
        lanes={"gpu0": P3_PRODUCTS(1, b2=False) + P3_PRODUCTS(5), "gpu1": P3_TMALL(1) + P3_TMALL(5)}),
}
