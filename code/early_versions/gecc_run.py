#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
gecc_run.py — self-contained GECC (Graph Condensation via Evolving Clustering)
==============================================================================

One file that does the whole pipeline the original repo does with
`split.py` + `run_<dataset>_evolve.sh` + `train_split.py`:

    1. download / load the dataset            (graphslim/dataset/loader.py)
    2. create the 5 class-balanced splits     (graphslim/dataset/split_tool.py, split.py)
       of the public training set — only if they don't exist yet
    3. GECC condensation                      (graphslim/condensation/gecc.py)
    4. evaluation: train a GCN on the condensed graph, test on the real graph
                                              (graphslim/evaluation/eval_agent.py)
    5. print / save the results

The GECC algorithm code (aggregation, class-balanced K-Means / Fuzzy C-Means,
evolving centroids) is copied verbatim from gecc_singlefile.py / the GECC repo.
No `graphslim` package is needed.

Usage
-----
    python gecc_run.py --dataset cora                 # non-evolving, si = 1+2+3+4+5
    python gecc_run.py --dataset cora --evolve        # evolving: 1, 1+2, ..., 1+2+3+4+5
    python gecc_run.py --dataset citeseer --gpu_id -1 # force CPU
    python gecc_run.py --dataset pubmed --agg_alpha 0.3 --fuzziness 1.1   # override presets

Per-dataset hyper-parameters (alpha, beta, gamma, ewd, fuzziness, rep_fuzz, depth)
default to the values in the repo's scripts/run_<dataset>_evolve.sh. Anything you
pass on the command line overrides the preset.

Requirements: torch, torch_geometric, scikit-fuzzy, scikit-learn, scipy, numpy,
tqdm; torch_sparse + torch_scatter strongly recommended (a pure-torch fallback is
used if they're missing); ogb for ogbn-products; gdown for ogbn-arxiv.
"""

import argparse
import copy
import json
import logging
import math
import os
import random as py_random
import shutil
import sys
import time
import warnings
from collections import Counter, defaultdict
from copy import deepcopy
from timeit import default_timer as timer

warnings.simplefilter(action="ignore", category=FutureWarning)
warnings.simplefilter("ignore", category=UserWarning)

import numpy as np
from numpy import random  # GECC code uses numpy's global RNG as `random`
import scipy.sparse as sp
from scipy.sparse import coo_matrix
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.nn import Parameter
from sklearn.metrics import f1_score, pairwise_distances
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm, trange

try:
    import skfuzzy as fuzz
except ImportError:  # only needed when fuzziness > 1
    fuzz = None

try:
    from torch_sparse import SparseTensor, matmul
    HAS_TORCH_SPARSE = True
except Exception:  # pure-torch fallback
    SparseTensor = None
    HAS_TORCH_SPARSE = False

    def matmul(a, b):
        return torch.sparse.mm(a, b)

try:
    from torch_scatter import scatter_add
except Exception:
    scatter_add = None

try:
    from torch_geometric.utils import to_undirected
    from torch_geometric.loader import NeighborSampler
except Exception as e:  # torch_geometric is required for dataset download
    to_undirected = None
    NeighborSampler = None


# ══════════════════════════════════════════════════════════════════════════════
# 1. UTILITIES  (graphslim/utils.py)
# ══════════════════════════════════════════════════════════════════════════════

def seed_everything(seed):
    py_random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def mask_to_index(index, size):
    all_idx = np.arange(size)
    return all_idx[index]


def index_to_mask(index, size):
    mask = torch.zeros((size,), dtype=torch.bool)
    mask[index] = 1
    return mask


def sparse_mx_to_torch_sparse_tensor(sparse_mx):
    """Convert a scipy sparse matrix to a torch sparse tensor."""
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    sparserow = torch.LongTensor(sparse_mx.row).unsqueeze(1)
    sparsecol = torch.LongTensor(sparse_mx.col).unsqueeze(1)
    sparseconcat = torch.cat((sparserow, sparsecol), 1)
    sparsedata = torch.FloatTensor(sparse_mx.data)
    return torch.sparse_coo_tensor(sparseconcat.t(), sparsedata, torch.Size(sparse_mx.shape))


def is_sparse_tensor(tensor):
    return tensor.layout == torch.sparse_coo


def to_scipy(tensor):
    """Convert a dense/sparse tensor to scipy matrix"""
    if is_sparse_tensor(tensor):
        tensor = tensor.coalesce()
        values = tensor._values()
        indices = tensor._indices()
        return sp.csr_matrix((values.cpu().numpy(), indices.cpu().numpy()), shape=tensor.shape)
    else:
        indices = tensor.nonzero().t()
        values = tensor[indices[0], indices[1]]
        return sp.csr_matrix((values.cpu().numpy(), indices.cpu().numpy()), shape=tensor.shape)


def check_type(var, device):
    if sp.issparse(var):
        var = sparse_mx_to_torch_sparse_tensor(var).coalesce()
    elif isinstance(var, np.ndarray):
        var = torch.from_numpy(var)
    else:
        pass
    return var.float().to(device)


def to_tensor(*vars, **kwargs):
    device = kwargs.get("device", "cpu")
    tensor_list = []
    for var in vars:
        var = check_type(var, device)
        tensor_list.append(var)
    for key, value in kwargs.items():
        if key != "device":
            value = check_type(value, device)
            if "label" in key and len(value.shape) == 1:
                tensor = value.long()
            else:
                tensor = value
            tensor_list.append(tensor)
    if len(tensor_list) == 1:
        return tensor_list[0]
    else:
        return tensor_list


def dense_gcn_norm(adj, device):
    if type(adj) is not torch.Tensor:
        adj = torch.from_numpy(adj)
    mx = adj + torch.eye(adj.shape[0]).to(device)
    rowsum = mx.sum(1)
    r_inv = rowsum.pow(-1 / 2).flatten()
    r_inv[torch.isinf(r_inv)] = 0.0
    r_mat_inv = torch.diag(r_inv)
    mx = r_mat_inv @ mx
    mx = mx @ r_mat_inv
    return mx


def sparse_gcn_norm(adj):
    adj = adj + sp.eye(adj.shape[0])
    rowsum = np.array(adj.sum(1))
    r_inv = np.power(rowsum, -0.5).flatten()
    r_inv[np.isinf(r_inv)] = 0.0
    r_mat_inv = sp.diags(r_inv)
    adj = r_mat_inv.dot(adj).dot(r_mat_inv)
    return adj


def gcn_normalize_adj(adj, device="cpu"):
    if sp.issparse(adj):
        return sparse_gcn_norm(adj)
    elif type(adj) is torch.Tensor:
        return dense_gcn_norm(adj, device)
    else:
        return dense_gcn_norm(adj, device).numpy()


def normalize_adj_tensor(adj, sparse=False):
    """Normalize adjacency tensor matrix (D^-1/2 (A+I) D^-1/2), return sparse or not."""
    device = adj.device
    if sparse:
        adj = to_scipy(adj)
        mx = gcn_normalize_adj(adj)
        adj = sparse_mx_to_torch_sparse_tensor(mx).to(device).coalesce()
        if HAS_TORCH_SPARSE:
            adj = SparseTensor(row=adj.indices()[0], col=adj.indices()[1],
                               value=adj.values(), sparse_sizes=adj.size()).t()
        else:  # fallback: torch sparse (transposed to match the SparseTensor branch)
            adj = adj.t().coalesce()
        return adj
    else:
        if len(adj.shape) == 3:
            return torch.stack([dense_gcn_norm(adj[i], device) for i in range(adj.shape[0])])
        return dense_gcn_norm(adj, device)


def accuracy(output, labels):
    if not hasattr(labels, "__len__"):
        labels = [labels]
    if type(labels) is not torch.Tensor:
        labels = torch.LongTensor(labels)
    preds = output.max(1)[1].type_as(labels)
    correct = preds.eq(labels).double()
    correct = correct.sum()
    return correct / len(labels)


# ══════════════════════════════════════════════════════════════════════════════
# 2. GRAPH CONVERTERS  (graphslim/dataset/convertor.py)
# ══════════════════════════════════════════════════════════════════════════════

def csr2ei(adjacency_matrix_csr):
    adjacency_matrix_coo = adjacency_matrix_csr.tocoo()
    edge_index = torch.tensor(np.vstack([adjacency_matrix_coo.row, adjacency_matrix_coo.col]), dtype=torch.long)
    return edge_index


def ei2csr(edge_index, num_nodes):
    edge_index = edge_index.numpy()
    scoo = coo_matrix((np.ones_like(edge_index[0]), (edge_index[0], edge_index[1])), shape=(num_nodes, num_nodes))
    return scoo.tocsr()


# ══════════════════════════════════════════════════════════════════════════════
# 3. DATASETS  (graphslim/dataset/loader.py, graphslim/dataset/utils.py)
# ══════════════════════════════════════════════════════════════════════════════

def index2mask(index, size):
    mask = torch.zeros(size, dtype=torch.bool)
    mask[index] = 1
    return mask


def splits(data, exp="default"):
    """Public split if the dataset has one, otherwise 8/1/1 class-wise."""
    if hasattr(data, "y"):
        num_classes = max(data.y) + 1
    else:
        num_classes = max(data.labels_full).item() + 1
    if not hasattr(data, "train_mask"):
        indices = []
        for i in range(num_classes):
            data.y = data.y.reshape(-1)
            index = (data.y == i).nonzero().view(-1)
            index = index[torch.randperm(index.size(0))]
            indices.append(index)
        train_index = torch.cat([i[: int(i.shape[0] * 0.8)] for i in indices], dim=0)
        val_index = torch.cat([i[int(i.shape[0] * 0.8): int(i.shape[0] * 0.9)] for i in indices], dim=0)
        test_index = torch.cat([i[int(i.shape[0] * 0.9):] for i in indices], dim=0)
        data.train_mask = index2mask(train_index, size=data.num_nodes)
        data.val_mask = index2mask(val_index, size=data.num_nodes)
        data.test_mask = index2mask(test_index, size=data.num_nodes)
    data.idx_train = data.train_mask.nonzero().view(-1)
    data.idx_val = data.val_mask.nonzero().view(-1)
    data.idx_test = data.test_mask.nonzero().view(-1)
    return data


class TransAndInd:
    """Same as graphslim.dataset.loader.TransAndInd (sampler helpers removed)."""

    def __init__(self, data, dataset, norm=True):
        self.adj_full = None
        self.feat_full = None
        self.labels_full = None
        self.num_nodes = data.num_nodes
        self.train_mask, self.val_mask, self.test_mask = data.train_mask, data.val_mask, data.test_mask
        self.pyg_saint(data)
        if dataset in ["flickr", "reddit", "ogbn-arxiv"]:
            self.edge_index = to_undirected(self.edge_index, self.num_nodes)
            if dataset in ["reddit", "ogbn-arxiv"]:
                feat_train = self.x[data.idx_train]
                scaler = StandardScaler()
                scaler.fit(feat_train)
                self.feat_full = scaler.transform(self.x)
                self.feat_full = torch.from_numpy(self.feat_full).float()
        if norm and dataset in ["cora", "citeseer", "pubmed"]:
            self.feat_full = F.normalize(self.feat_full, p=1, dim=1)
        self.idx_train, self.idx_val, self.idx_test = data.idx_train, data.idx_val, data.idx_test
        self.labels_full = self.labels_full.reshape(-1)

        self.adj_train = self.adj_full[np.ix_(self.idx_train, self.idx_train)]
        self.adj_val = self.adj_full[np.ix_(self.idx_val, self.idx_val)]
        self.adj_test = self.adj_full[np.ix_(self.idx_test, self.idx_test)]

        self.labels_train = self.labels_full[self.idx_train]
        self.labels_val = self.labels_full[self.idx_val]
        self.labels_test = self.labels_full[self.idx_test]

        self.feat_train = self.feat_full[self.idx_train]
        self.feat_val = self.feat_full[self.idx_val]
        self.feat_test = self.feat_full[self.idx_test]

    def pyg_saint(self, data):
        if hasattr(data, "x"):  # pyg format
            self.x = data.x
            self.y = data.y
            self.feat_full = data.x
            self.labels_full = data.y
            self.adj_full = ei2csr(data.edge_index, data.x.shape[0])
            self.edge_index = data.edge_index
        elif hasattr(data, "feat_full"):  # saint format
            self.adj_full = data.adj_full
            self.feat_full = data.feat_full
            self.labels_full = data.labels_full
            self.edge_index = csr2ei(data.adj_full)
            self.x = data.feat_full
            self.y = data.labels_full
        if hasattr(data, "node_year"):
            self.node_year = data.node_year
        return data


class DataGraphSAINT:
    """ogbn-arxiv in GraphSAINT format (same files/download as the GECC repo)."""

    def __init__(self, root, dataset, **kwargs):
        dataset_str = root + "/" + dataset + "/raw/"
        needed = ["adj_full.npz", "role.json", "feats.npy", "class_map.json"]
        if not all(os.path.exists(dataset_str + f) for f in needed):
            os.makedirs(dataset_str, exist_ok=True)
            print("Downloading dataset (GraphSAINT format, Google Drive)")
            import gdown
            url = "https://drive.google.com/drive/folders/1VDobXR5KqKoov6WhYXFMwH4rN0FMnVOa"
            downloaded_folder = gdown.download_folder(url=url, output=dataset_str, quiet=False)
            # gdown returns a list of files; flatten anything inside sub-folders into dataset_str
            for r, dirs, files in os.walk(dataset_str):
                if os.path.abspath(r) == os.path.abspath(dataset_str):
                    continue
                for file in files:
                    shutil.move(os.path.join(r, file), os.path.join(dataset_str, file))
        self.adj_full = sp.load_npz(dataset_str + "adj_full.npz")
        self.adj_full = self.adj_full + self.adj_full.T
        self.adj_full[self.adj_full > 1] = 1
        self.num_nodes = self.adj_full.shape[0]

        role = json.load(open(dataset_str + "role.json", "r"))
        self.idx_train = role["tr"]
        self.idx_test = role["te"]
        self.idx_val = role["va"]
        self.train_mask = index_to_mask(self.idx_train, self.num_nodes)
        self.test_mask = index_to_mask(self.idx_test, self.num_nodes)
        self.val_mask = index_to_mask(self.idx_val, self.num_nodes)

        self.feat_full = np.load(dataset_str + "feats.npy")
        class_map = json.load(open(dataset_str + "class_map.json", "r"))
        self.labels_full = to_tensor(label=self.process_labels(class_map))

        # optional, only needed for --realworld (temporal) splits
        if os.path.exists(dataset_str + "node_year.csv"):
            import pandas as pd
            self.node_year = pd.read_csv(dataset_str + "node_year.csv", header=None)

    def process_labels(self, class_map):
        num_vertices = self.num_nodes
        if isinstance(list(class_map.values())[0], list):
            num_classes = len(list(class_map.values())[0])
            self.nclass = num_classes
            class_arr = np.zeros((num_vertices, num_classes))
            for k, v in class_map.items():
                class_arr[int(k)] = v
        else:
            class_arr = np.zeros(num_vertices, dtype=np.int64)
            for k, v in class_map.items():
                class_arr[int(k)] = v
            class_arr = class_arr - class_arr.min()
            self.nclass = max(class_arr) + 1
        return class_arr

    def get(self, idx):
        return self

    def __getitem__(self, idx):
        return self.get(idx)


def get_dataset(name="cora", args=None, load_path="./data"):
    from torch_geometric.datasets import Planetoid, Flickr, Reddit2
    path = os.path.join(load_path)
    name = name.lower()
    ogb_splits = None
    if name in ["flickr"]:
        dataset = Flickr(root=path + "/flickr")
    elif name in ["reddit"]:
        dataset = Reddit2(root=path + "/reddit")
    elif name in ["cora", "citeseer", "pubmed"]:
        dataset = Planetoid(root=path, name=name)
    elif name in ["ogbn-arxiv"]:
        dataset = DataGraphSAINT(root=path, dataset=name)
        dataset.num_classes = 40
    elif name in ["ogbn-products"]:
        from ogb.nodeproppred import PygNodePropPredDataset
        dataset = PygNodePropPredDataset(name, root=path)
        ogb_splits = dataset.get_idx_split()
    else:
        raise ValueError(f"Dataset '{name}' not supported. Choose from: "
                         "cora, citeseer, pubmed, flickr, reddit, ogbn-arxiv, ogbn-products")
    try:
        data = dataset[0]
    except Exception:
        data = dataset
    if ogb_splits is not None:
        data.train_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
        data.train_mask[ogb_splits["train"]] = True
        data.val_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
        data.val_mask[ogb_splits["valid"]] = True
        data.test_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
        data.test_mask[ogb_splits["test"]] = True
    data = splits(data, args.split)
    data = TransAndInd(data, name, args.pre_norm)
    try:
        data.nclass = int(dataset.num_classes)
    except Exception:
        data.nclass = int(data.num_classes)
    print("train nodes num:", int(sum(data.train_mask).item()))
    print("val nodes num:", int(sum(data.val_mask).item()))
    print("test nodes num:", int(sum(data.test_mask).item()))
    print("total nodes num:", data.x.shape[0])
    return data


# ══════════════════════════════════════════════════════════════════════════════
# 4. EVOLVING SPLITS  (graphslim/dataset/split_tool.py + split.py)
# ══════════════════════════════════════════════════════════════════════════════

def split_dataset(data, args, n_splits=5, out_dir="./checkpoints/evolve_dataset", realworld=False, verbose=True):
    """Split the training set into `n_splits` class-balanced (or temporal) splits and save them."""
    os.makedirs(out_dir, exist_ok=True)
    split_base_dir = os.path.join(out_dir, args.dataset)
    os.makedirs(split_base_dir, exist_ok=True)

    y_train = data.labels_train.cpu().numpy()
    train_indices = np.asarray(data.idx_train.cpu().numpy() if torch.is_tensor(data.idx_train) else data.idx_train)
    nclass = y_train.max() + 1
    total_train_nodes = train_indices.size
    desired_per_split = total_train_nodes // n_splits
    if desired_per_split < nclass:
        raise ValueError(f"Desired per split ({desired_per_split}) is less than number of classes ({nclass}).")

    if realworld:
        import pandas as pd
        if not hasattr(data, "node_year") or data.node_year is None:
            raise AttributeError(
                f"Dataset {args.dataset} has no 'node_year' (put node_year.csv in the raw folder) "
                "— required for --realworld splits.")
        node_year_train = data.node_year.iloc[train_indices].reset_index(drop=True)
        year_label_df = pd.DataFrame({"index": train_indices, "year": node_year_train[0], "label": y_train})
        year_label_df = year_label_df.sort_values(by="year").reset_index(drop=True)
        total_nodes = len(train_indices)
        desired_per_split = total_nodes // n_splits
        split_list = [[] for _ in range(n_splits)]
        split_labels = [set() for _ in range(n_splits)]
        current_split, current_split_count = 0, 0
        for _, row in year_label_df.iterrows():
            idx, label = int(row["index"]), row["label"]
            if current_split < n_splits - 1 and current_split_count >= desired_per_split:
                if len(split_labels[current_split]) >= nclass:
                    current_split += 1
                    current_split_count = 0
            split_list[current_split].append(idx)
            split_labels[current_split].add(label)
            current_split_count += 1
        for i in range(n_splits):
            missing = set(range(nclass)) - split_labels[i]
            if missing:
                raise ValueError(f"Split {i + 1} is missing classes: {missing}")
    else:
        split_list = [[] for _ in range(n_splits)]
        np.random.seed(args.seed)
        class_to_indices = defaultdict(list)
        for idx in train_indices:
            class_to_indices[data.labels_full[idx].item()].append(idx)
        desired_per_class_per_split = {}
        for c in range(nclass):
            total_class_nodes = len(class_to_indices[c])
            per_split = total_class_nodes // n_splits
            remainder = total_class_nodes % n_splits
            desired_per_class_per_split[c] = [per_split + 1 if i < remainder else per_split for i in range(n_splits)]
        for c in range(nclass):
            indices = class_to_indices[c]
            np.random.shuffle(indices)
            start = 0
            for s in range(n_splits):
                count = desired_per_class_per_split[c][s]
                if count > 0:
                    split_list[s].extend(indices[start: start + count])
                    start += count
        for s in range(n_splits):
            if len(split_list[s]) != desired_per_split and s < n_splits - 1:
                print(f"Warning: Split {s + 1} has {len(split_list[s])} nodes, expected {desired_per_split}.")
            elif s == n_splits - 1 and len(split_list[s]) < desired_per_split:
                remaining = desired_per_split - len(split_list[s])
                for other_s in range(n_splits):
                    if len(split_list[other_s]) > desired_per_split:
                        move_nodes = split_list[other_s][-remaining:]
                        split_list[s].extend(move_nodes)
                        split_list[other_s] = split_list[other_s][:-remaining]
                        break

    for split_idx, split_nodes in enumerate(split_list, 1):
        split_dir = os.path.join(split_base_dir, f"realworld_split_{split_idx}" if realworld else f"split_{split_idx}")
        os.makedirs(split_dir, exist_ok=True)
        if args.setting == "trans":
            train_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
            train_mask[split_nodes] = True
            torch.save(train_mask, os.path.join(split_dir, "train_mask.pt"))
            torch.save(data.val_mask, os.path.join(split_dir, "val_mask.pt"))
            torch.save(data.test_mask, os.path.join(split_dir, "test_mask.pt"))
        else:
            torch.save(list(map(int, split_nodes)), os.path.join(split_dir, "subgraph.pt"))
        if verbose:
            print(f"[Split {split_idx}] saved {len(split_nodes)} training nodes to {split_dir}")


def splits_exist(args, out_dir, realworld, n_splits=5):
    for i in range(1, n_splits + 1):
        d = os.path.join(out_dir, args.dataset, f"realworld_split_{i}" if realworld else f"split_{i}")
        f = "train_mask.pt" if args.setting == "trans" else "subgraph.pt"
        if not os.path.exists(os.path.join(d, f)):
            return False
    return True


def get_split(args, split_idx, base_data, out_dir="./checkpoints/evolve_dataset", realworld=False):
    """Load split(s) e.g. '1+2+3' and return a fresh copy of the dataset restricted to them."""
    if isinstance(split_idx, str) and "+" in split_idx:
        split_indices = [int(i.strip()) for i in split_idx.split("+")]
    else:
        split_indices = [int(split_idx)]
    prefix = "realworld_split_" if realworld else "split_"
    split_dirs = [os.path.join(out_dir, args.dataset, f"{prefix}{i}") for i in split_indices]
    for sd in split_dirs:
        if not os.path.exists(sd):
            raise FileNotFoundError(f"Split directory {sd} does not exist.")
    print(f"Loading data from splits: {', '.join(split_dirs)}")
    data = copy.deepcopy(base_data)

    if args.setting == "trans":
        tr = va = te = None
        for sd in split_dirs:
            train_mask = torch.load(os.path.join(sd, "train_mask.pt"), weights_only=True)
            val_mask = torch.load(os.path.join(sd, "val_mask.pt"), weights_only=True)
            test_mask = torch.load(os.path.join(sd, "test_mask.pt"), weights_only=True)
            tr = train_mask if tr is None else (tr | train_mask)
            va = val_mask if va is None else (va | val_mask)
            te = test_mask if te is None else (te | test_mask)
        data.train_mask, data.val_mask, data.test_mask = tr, va, te
        data.idx_train = mask_to_index(tr, data.num_nodes)
        data.feat_train = data.feat_full[tr]
        data.labels_train = data.labels_full[tr]
        data.labels_val = data.labels_full[va]
        data.labels_test = data.labels_full[te]
        print(f"train_nodes num in split: {int(tr.sum())}")
        print(f"val_nodes num in split: {int(va.sum())}")
        print(f"test_nodes num in split: {int(te.sum())}")
    else:
        split_nodes = []
        for sd in split_dirs:
            split_nodes.append(np.array(torch.load(os.path.join(sd, "subgraph.pt"))))
        split_nodes = np.concatenate(split_nodes, axis=0)
        data.adj_train = data.adj_full[np.ix_(split_nodes, split_nodes)]
        data.labels_train = data.labels_full[split_nodes].view(-1)
        data.feat_train = data.feat_full[split_nodes]
        data.idx_train = split_nodes
        data.num_nodes = data.labels_train.shape[0] + data.labels_val.shape[0] + data.labels_test.shape[0]
        print(f"Merged inductive subgraphs into a single graph with {data.num_nodes} nodes.")
    return data


# ══════════════════════════════════════════════════════════════════════════════
# 5. SAVE / LOAD CONDENSED GRAPHS  (graphslim/dataset/utils.py)
# ══════════════════════════════════════════════════════════════════════════════

def save_reduced(adj_syn=None, feat_syn=None, labels_syn=None, args=None, method=None):
    save_path = f"{args.save_path}/reduced_graph/{args.method}"
    os.makedirs(save_path, exist_ok=True)
    tag = f"{args.dataset}_{args.reduction_rate}_{args.seed}"
    if adj_syn is not None:
        torch.save(adj_syn, f"{save_path}/adj_{tag}.pt")
    if feat_syn is not None:
        torch.save(feat_syn, f"{save_path}/feat_{tag}.pt")
    if labels_syn is not None:
        torch.save(labels_syn, f"{save_path}/label_{tag}.pt")
    args.logger.info(f"Saved {save_path}/adj_{tag}.pt")


def load_reduced(args, data=None):
    flag = 0
    save_path = f"{args.save_path}/reduced_graph/{args.method}"
    tag = f"{args.dataset}_{args.reduction_rate}_{args.seed}"
    try:
        feat_syn = torch.load(f"{save_path}/feat_{tag}.pt", map_location=args.device, weights_only=True)
    except Exception:
        print("find no feat, use original feature matrix instead")
        flag += 1
        feat_syn = data.feat_full if args.setting == "trans" else data.feat_train
    try:
        labels_syn = torch.load(f"{save_path}/label_{tag}.pt", map_location=args.device, weights_only=True)
    except Exception:
        print("find no label, use original label matrix instead")
        flag += 1
        labels_syn = data.labels_train
    try:
        adj_syn = torch.load(f"{save_path}/adj_{tag}.pt", map_location=args.device, weights_only=True)
    except Exception:
        print("find no adj, use identity matrix instead")
        flag += 1
        adj_syn = torch.eye(feat_syn.size(0), device=args.device)
    assert flag < 3, "no file found, please run the reduction method first"
    return adj_syn, feat_syn, labels_syn


def get_previous_split(si: str):
    """'1+2+3' -> '1+2'; '1' -> None"""
    parts = si.split("+")
    if len(parts) <= 1:
        return None
    return "+".join(parts[:-1])


# ══════════════════════════════════════════════════════════════════════════════
# 6. GCN MODEL  (graphslim/models/layers.py, base.py, gcn.py)
# ══════════════════════════════════════════════════════════════════════════════

class GraphConvolution(torch.nn.Module):

    def __init__(self, in_features, out_features, with_bias=True):
        super(GraphConvolution, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = Parameter(torch.FloatTensor(in_features, out_features))
        if with_bias:
            self.bias = Parameter(torch.zeros(out_features))
        else:
            self.bias = None
        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1.0 / math.sqrt(self.weight.T.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)

    def forward(self, x, adj):
        if HAS_TORCH_SPARSE and isinstance(adj, SparseTensor):
            x = torch.mm(x, self.weight)
            x = adj @ x
        elif isinstance(adj, torch.Tensor) and adj.is_sparse:  # fallback path
            x = torch.mm(x, self.weight)
            x = torch.sparse.mm(adj, x)
        else:
            x = x.view(-1, x.shape[-1])
            x = torch.mm(x, self.weight)
            x = x.view(-1, adj.shape[-1], x.shape[-1])
            x = adj @ x
        if self.bias is not None:
            return x + self.bias
        else:
            return x


class BaseGNN(nn.Module):

    def __init__(self, nfeat, nhid, nclass, args, mode):
        super(BaseGNN, self).__init__()
        self.args = args
        self.with_bn = args.with_bn
        self.with_relu = True
        self.with_bias = True
        self.weight_decay = args.weight_decay
        self.lr = args.lr
        self.dropout = args.dropout
        self.nlayers = args.nlayers
        self.device = args.device
        self.layers = nn.ModuleList([])
        self.loss = None
        if mode == "eval":
            self.dropout = 0
            self.weight_decay = args.eval_wd
        self.multi_label = False
        self.metric = args.metric

    def initialize(self):
        for layer in self.layers:
            layer.reset_parameters()
        if self.with_bn:
            for bn in self.bns:
                bn.reset_parameters()

    def forward(self, x, adj):
        for ix, layer in enumerate(self.layers):
            x = layer(x, adj)
            if ix != self.nlayers - 1:
                x = self.bns[ix](x) if self.with_bn else x
                if self.with_relu:
                    x = F.relu(x)
                x = F.dropout(x, self.dropout, training=self.training)
        x = x.view(-1, x.shape[-1])
        return F.log_softmax(x, dim=1)

    def fit_with_val(self, data, train_iters=600, verbose=False,
                     normadj=True, setting="trans", reduced=False, best_val=None, **kwargs):
        self.initialize()
        if reduced:
            adj, features, labels, labels_val = to_tensor(data.adj_syn, data.feat_syn, data.labels_syn,
                                                          label2=data.labels_val, device=self.device)
        elif setting == "trans":
            adj, features, labels, labels_val = to_tensor(data.adj_full, data.feat_full, label=data.labels_train,
                                                          label2=data.labels_val, device=self.device)
        else:
            adj, features, labels, labels_val = to_tensor(data.adj_train, data.feat_train, label=data.labels_train,
                                                          label2=data.labels_val, device=self.device)
        adj = normalize_adj_tensor(adj, sparse=is_sparse_tensor(adj))
        labels = to_tensor(label=labels, device=self.device)
        self.loss = F.nll_loss

        best_acc_val = 0 if best_val is None else best_val
        if setting == "ind":
            feat_full, adj_full = data.feat_val, data.adj_val
        else:
            feat_full, adj_full = data.feat_full, data.adj_full
        feat_full, adj_full = to_tensor(feat_full, adj_full, device=self.device)
        if normadj:
            adj_full = normalize_adj_tensor(adj_full, sparse=is_sparse_tensor(adj_full))

        optimizer = optim.Adam(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        weights = None
        self.train()
        for i in range(train_iters):
            if i == train_iters // 2 and self.lr > 0.001:
                optimizer = optim.Adam(self.parameters(), lr=self.lr * 0.1, weight_decay=self.weight_decay)
            optimizer.zero_grad()
            output = self.forward(features, adj)
            loss_train = self.loss(output if output.shape[0] == labels.shape[0] else output[data.idx_train], labels)
            loss_train.backward()
            optimizer.step()
            if verbose and i % 100 == 0:
                print(f"Epoch {i}, training loss: {loss_train.item():.4f}")
            with torch.no_grad():
                self.eval()  # note: like the repo, the model stays in eval mode afterwards (dropout=0 anyway)
                output = self.forward(feat_full, adj_full)
                acc_val = self.metric(output if output.shape[0] == labels_val.shape[0] else output[data.idx_val],
                                      labels_val)
                if acc_val > best_acc_val:
                    best_acc_val = acc_val
                    weights = deepcopy(self.state_dict())
        if weights is not None:
            self.load_state_dict(weights)
        return best_acc_val.item() if torch.is_tensor(best_acc_val) else float(best_acc_val)

    @torch.no_grad()
    def predict(self, features=None, adj=None, normadj=True):
        self.eval()
        features, adj = to_tensor(features, adj, device=self.device)
        if normadj:
            adj = normalize_adj_tensor(adj, sparse=is_sparse_tensor(adj))
        return self.forward(features, adj)


class GCN(BaseGNN):
    def __init__(self, nfeat, nhid, nclass, args, mode="train"):
        super(GCN, self).__init__(nfeat, nhid, nclass, args, mode)
        if self.nlayers == 1:
            self.layers.append(GraphConvolution(nfeat, nclass))
        else:
            if self.with_bn:
                self.bns = torch.nn.ModuleList()
                self.bns.append(nn.BatchNorm1d(nhid))
            self.layers.append(GraphConvolution(nfeat, nhid))
            for i in range(self.nlayers - 2):
                self.layers.append(GraphConvolution(nhid, nhid))
                if self.with_bn:
                    self.bns.append(nn.BatchNorm1d(nhid))
            self.layers.append(GraphConvolution(nhid, nclass))


# ══════════════════════════════════════════════════════════════════════════════
# 7. EVALUATOR  (graphslim/evaluation/eval_agent.py)
# ══════════════════════════════════════════════════════════════════════════════

class Evaluator:

    def __init__(self, args, **kwargs):
        self.args = args
        self.device = args.device
        self.metric = args.metric

    def test(self, data, model_type="GCN", verbose=True, reduced=True, mode="eval"):
        args = self.args
        model = GCN(data.feat_full.shape[1], args.hidden, data.nclass, args, mode=mode).to(self.device)
        best_acc_val = model.fit_with_val(data, train_iters=args.eval_epochs, normadj=True, verbose=verbose,
                                          setting=args.setting, reduced=reduced)
        model.eval()
        labels_test = data.labels_test.long().to(args.device)
        if args.setting == "ind":
            output = model.predict(data.feat_test, data.adj_test)
            acc_test = self.metric(output, labels_test).item()
        else:
            output = model.predict(data.feat_full, data.adj_full)
            acc_test = self.metric(output[data.idx_test], labels_test).item()
        return best_acc_val, acc_test

    def evaluate(self, data, model_type="GCN", verbose=True, reduced=True, mode="eval"):
        args = self.args
        run_evaluation = trange(args.run_eval, desc="Evaluating (GCN on condensed graph)") if verbose \
            else range(args.run_eval)
        res = []
        for i in run_evaluation:
            seed_everything(args.seed + i)
            best_val_acc, best_acc = self.test(data, model_type=model_type, verbose=args.verbose,
                                               reduced=reduced, mode=mode)
            res.append([best_val_acc, best_acc])
            if verbose:
                run_evaluation.set_postfix(test_acc=f"{best_acc:.4f}")
        res = np.array(res).T
        args.logger.info(
            f"Val Mean Accuracy: {100 * res[0].mean():.2f} +/- {100 * res[0].std():.2f}\n"
            f"Test Mean Accuracy: {100 * res[1].mean():.2f} +/- {100 * res[1].std():.2f}")
        return res[1].mean(), res[1].std(), res[0].mean(), res[0].std()


# ══════════════════════════════════════════════════════════════════════════════
# 8. GCondBase — only the part GECC uses (synthetic label generation)
#    (graphslim/condensation/gcond_base.py)
# ══════════════════════════════════════════════════════════════════════════════

class GCondBase:

    def __init__(self, setting, data, args, **kwargs):
        self.data = data
        self.args = args
        self.device = args.device
        self.setting = setting
        self.labels_syn = self.data.labels_syn = self.generate_labels_syn(data)
        n = self.nnodes_syn = self.data.labels_syn.shape[0]
        self.d = data.feat_train.shape[1]
        print(f"target reduced size:{int(data.feat_train.shape[0] * args.reduction_rate)}")
        print(f"actual reduced size:{n}")
        # (feat_syn / PGE / optimizers of the gradient-matching methods are not needed by GECC)

    def generate_labels_syn(self, data):
        counter = Counter(data.labels_train.tolist())
        num_class_dict = {}
        n = len(data.labels_train)
        sorted_counter = sorted(counter.items(), key=lambda x: x[1])
        sum_ = 0
        labels_syn = []
        self.syn_class_indices = {}
        for ix, (c, num) in enumerate(sorted_counter):
            if ix == len(sorted_counter) - 1:
                # only clip labels with largest number of samples
                num_class_dict[c] = max(int(n * self.args.reduction_rate) - sum_, 1)
                self.syn_class_indices[c] = [len(labels_syn), len(labels_syn) + num_class_dict[c]]
                labels_syn += [c] * num_class_dict[c]
            else:
                num_class_dict[c] = max(int(num * self.args.reduction_rate), 1)
                sum_ += num_class_dict[c]
                self.syn_class_indices[c] = [len(labels_syn), len(labels_syn) + num_class_dict[c]]
                labels_syn += [c] * num_class_dict[c]
        self.data.num_class_dict = self.num_class_dict = num_class_dict
        if self.args.verbose:
            print(num_class_dict)
        return np.array(labels_syn)


# ══════════════════════════════════════════════════════════════════════════════
# 9. GECC  — verbatim from gecc_singlefile.py / graphslim/condensation/gecc.py
#    (only change: the dense debug "assignment matrix" is built only with
#     --build_assignment, because it is N_syn x N_full and unused by evaluation)
# ══════════════════════════════════════════════════════════════════════════════

class GECC(GCondBase):
    """
    ECA (Evolving Clustering Aggregation) is a variant of Coarsen that performs
    clustering on aggregated features for both transductive and inductive settings.
    It outputs synthesized features (`feat_syn`) and labels (`label_syn`).
    """

    def reduce(self, data, verbose=True, save=True):
        """
        Reduces the data by aggregating features using a pre-convolution step and clustering.

        Parameters
        ----------
        data : TransAndInd
            The data to be reduced.
        verbose : bool, optional
            If True, prints verbose output. Defaults to True.
        save : bool, optional
            If True, saves the reduced data. Defaults to True.

        Returns
        -------
        TransAndInd
            The reduced data with synthesized features and labels.
        """
        args = self.args
        device = torch.device(args.device)
        start_total = timer()
        alpha, beta, gamma = args.agg_alpha, args.agg_beta, args.agg_gamma

        ####################################################
        # 1) Pre-aggregate features depending on the setting
        ####################################################

        if args.setting == "trans":
            if args.dataset in ["ogbn-products"]:
                # Move full feature matrix to GPU
                data.feat_full = data.feat_full.to(device)

                # Initialize aggregated feature tensor
                num_nodes, feature_dim = data.feat_full.size()
                final_feat_agg = torch.zeros((num_nodes, feature_dim), device=device)

                # Initialize NeighborSampler with configurable depth
                train_loader = NeighborSampler(
                    edge_index=data.edge_index,
                    sizes=[15] * args.depth,  # Number of neighbors for each hop
                    batch_size=1024,
                    shuffle=True,
                    num_workers=4,
                )

                # Pre-compute weights for each hop
                weights = [gamma, alpha, beta]  # For first 3 hops
                for _ in range(3, args.depth+1):
                    weights.append(0.5)  # Use 1.0 for deeper layers

                # Aggregate features using NeighborSampler
                for batch_size, n_id, adjs in train_loader:
                    # Move all adjacency matrices to GPU at once
                    adjs = [adj.to(device) for adj in adjs]
                    
                    # Initialize feature tensors for each hop
                    feat_hops = [data.feat_full[n_id]]  # 0-hop features
                    
                    # Compute features for each hop
                    for i, adj in enumerate(adjs):
                        row, col = adj.edge_index
                        # Use scatter_add for efficient aggregation
                        feat_next = scatter_add(
                            feat_hops[-1][row], 
                            col, 
                            dim=0, 
                            dim_size=feat_hops[0].size(0)
                        )
                        feat_hops.append(feat_next)

                    # Combine features with weights efficiently
                    feat_agg = torch.zeros_like(feat_hops[0])
                    for i, (weight, feat) in enumerate(zip(weights, feat_hops)):
                        feat_agg.add_(weight * feat)
                    
                    # Update final features in-place
                    final_feat_agg[n_id] = feat_agg

            else:
                # Other transductive datasets
                data.adj_fully = to_tensor(data.adj_full, device=args.device)
                data.first_hop = normalize_adj_tensor(data.adj_fully, sparse=True)

                # Pre-compute weights for each hop
                weights = [gamma, alpha, beta]  # For first 3 hops
                for _ in range(3, args.depth+1):
                    weights.append(0.5)  # Use 1.0 for deeper layers

                # Initialize feature tensors
                feat_hops = [to_tensor(data.feat_full, device=device)]
                
                # Compute features for each hop
                for i in range(1, args.depth+1):
                    feat_next = matmul(data.first_hop, feat_hops[-1]).float()
                    feat_hops.append(feat_next)

                # Combine features with weights efficiently
                final_feat_agg = torch.zeros_like(feat_hops[0])
                for weight, feat in zip(weights, feat_hops):
                    final_feat_agg.add_(weight * feat)

            if verbose:
                end_agg = timer()
                args.logger.info(
                    f"=== Finished trans PreAggregation in {end_agg - start_total:.2f} sec ==="
                )

        else:
            # Inductive setting requires local aggregation on the subgraph
            data.feat_train = data.feat_train.to(device)
            data.adj_train = to_tensor(data.adj_train, device=device)

            data.first_hop = normalize_adj_tensor(data.adj_train, sparse=True)

            # Pre-compute weights for each hop
            weights = [gamma, alpha, beta]  # For first 3 hops
            for _ in range(3, args.depth):
                weights.append(1.0)  # Use 2.0 for deeper layers

            # Initialize feature tensors
            feat_hops = [to_tensor(data.feat_train, device=device)]
            
            # Compute features for each hop
            for i in range(1, args.depth):
                feat_next = matmul(data.first_hop, feat_hops[-1]).float()
                feat_hops.append(feat_next)

            # Combine features with weights efficiently
            final_feat_agg = torch.zeros_like(feat_hops[0])
            for weight, feat in zip(weights, feat_hops):
                final_feat_agg.add_(weight * feat)

        if verbose:
            end_agg = timer()
            args.logger.info(
                f"=== Finished ind PreAggregation in {end_agg - start_total:.2f} sec ==="
            )

        ###########################
        # 2) Prepare training data
        ###########################
        if hasattr(data, "labels_syn") and data.labels_syn is not None:
            # Existing synthetic labels
            y_syn = data.labels_syn
            self.labels_train = data.labels_train
            y_train = data.labels_train
            data.n_classes = len(np.unique(y_syn))
            if verbose:
                print(f"#classes in training set: {data.n_classes}")
            # Create syn_class_indices for existing labels
            syn_class_indices = {}
            pos = 0
            for c in range(data.n_classes):
                count = sum(y_syn == c)
                syn_class_indices[c] = (pos, pos + count)
                pos += count
        else:
            # Prepare synthetic labels
            if verbose:
                print("Start preparing select")
            y_syn, y_train, syn_class_indices = self.prepare_select(data, args)

        # Define training features based on setting
        if args.setting == "trans":
            x_train = final_feat_agg[data.train_mask]  # (N_train, d)
        else:
            x_train = final_feat_agg  # (N_train_sub, d)

        # Basic sanity checks
        y_train = data.labels_train
        data.nclass = (
            len(torch.unique(y_train)) if not hasattr(data, "nclass") else data.nclass
        )
        if verbose:
            print(x_train.shape)
            print(y_train.shape)

        ######################################################
        # 3) Perform Class-Balanced Clustering
        ######################################################
        # Initialize centroids storage

        if args.evolve and args.si != '1':
            # Attempt to derive the "previous" split index (e.g., from "1+2+3" to "1+2")
            current_si = args.si
            prev_si = get_previous_split(args.si)  # Derive the previous split index

            if prev_si:  # If a previous split exists
                # Update args.save_path to replace current_si with prev_si
                args.save_path = args.save_path.replace(args.si, prev_si)
                
                # Temporarily update args.si and load data for the previous split
                args.si = prev_si
                _, pre_feat, pre_labels = load_reduced(args)

                # Build centroids_per_class using data from the previous split
                print("Using previous centroids")
                centroids_per_class = {
                    c: pre_feat[pre_labels == c] for c in range(data.nclass)
                }

                # Restore the current split index and save path
                args.si = current_si
                args.save_path = args.save_path.replace(prev_si, current_si)
            else:
                # If there's no previous split (e.g., si = "1"), initialize centroids as None
                print("No previous split found. Initializing centroids as None.")
                centroids_per_class = {c: None for c in range(data.nclass)}
        else:
            # If evolve is not enabled or si is "1", initialize centroids as None
            print("Evolve is not enabled or si is '1'. Initializing centroids as None.")
            centroids_per_class = {c: None for c in range(data.nclass)} 
        synthetic_labels = []
        synthetic_features = []

        for c in range(data.nclass):
            # Extract features for class c
            class_mask = y_train == c
            x_c = x_train[class_mask]

            if x_c.size(0) == 0:
                if verbose:
                    print(f"No samples for class {c}. Skipping.")
                continue

            # Determine number of clusters for class c
            # This can be a fixed number or based on some criteria
            # Here, we use a parameter `num_clusters_per_class`
            n_c = sum(y_syn == c)

            # Move to CPU and convert to numpy for clustering
            x_c_np = x_c.cpu().numpy()

            # Perform clustering
            # updated_centroids_c = perform_balance_evolve_clusteringjk(
            #     x_c_current=x_c_np,
            #     y_syn=None,  # Not used here
            #     c=c,
            #     n_c=n_c,
            #     x_syn_c=centroids_per_class[c],
            #     args=args,
            #     data=data,
            # )
            updated_centroids_c = perform_balance_evolve_clusteringjk(
                x_c_current=x_c_np,
                y_syn=y_syn,
                c=c,
                x_syn_c=centroids_per_class[c],
                args=args,
                n_c=n_c,
                epsilon=1e-8,
                max_iters=300,
                save_p=False,
                class_id=c
            )
              
            if updated_centroids_c is None:
                raise ValueError(f"No centroids returned for class {c}.")

            if updated_centroids_c.shape[0] != n_c:
                raise ValueError(
                    f"Number of returned centroids {updated_centroids_c.shape[0]} != n_c={n_c} for class {c}."
                )

            # Update centroids storage
            centroids_per_class[c] = updated_centroids_c

            # Collect centroids and labels
            synthetic_features.append(updated_centroids_c.clone().detach())
            synthetic_labels.append(
                torch.full((n_c,), c, dtype=torch.long, device=device)
            )

        # Combine all synthetic features and labels
        if synthetic_features:
            x_syn = torch.cat(synthetic_features, dim=0)
            y_syn_incremental = torch.cat(synthetic_labels, dim=0)

            # Create adjacency for synthetic set (identity matrix)
            adj_syn = torch.eye(x_syn.shape[0], device=device)
            # [gecc_run] the dense assignment matrix is debug-only (N_syn x N_full); opt-in.
            assignment = None
            if getattr(args, "build_assignment", False):

                # Create assignment matrix (maps synthetic nodes to original training nodes)
                print(f"Creating assignment matrix with shape ({x_syn.shape[0]}, {data.feat_full.shape[0]})")
                assignment = torch.zeros((x_syn.shape[0], data.feat_full.shape[0]), device=device)
            
                # Print class statistics to understand assignments better
                for i in range(data.nclass):
                    class_indices = torch.where(data.labels_train == i)[0]
                    print(f"Class {i}: {len(class_indices)} original training nodes, {sum(y_syn_incremental == i).item()} synthetic nodes")
            
                # Check if using Fuzzy C-Means (fuzziness > 1.0)
                if args.fuzziness > 1.0:
                    print(f"Using top-1 distance for assignment (Fuzzy C-Means with m={args.fuzziness})")
                
                    # For each class, compute distances and create assignment based on closest nodes
                    for i in range(data.nclass):
                        # Get indices for this class
                        class_indices = torch.where(data.labels_train == i)[0]
                        syn_indices = torch.where(y_syn_incremental == i)[0]
                    
                        if len(syn_indices) == 0 or len(class_indices) == 0:
                            continue
                    
                        # Get features for synthetic and original nodes
                        syn_features = x_syn[syn_indices]
                        orig_features = data.feat_train[data.labels_train == i]
                    
                        # Make sure both tensors are on the same device
                        if syn_features.device != orig_features.device:
                            print(f"Moving orig_features from {orig_features.device} to {syn_features.device}")
                            orig_features = orig_features.to(syn_features.device)
                    
                        # Compute pairwise distances between synthetic and original nodes
                        # [syn_nodes, orig_nodes]
                        dist_matrix = torch.cdist(syn_features, orig_features, p=2)
                    
                        # For each synthetic node, find the closest original node
                        closest_indices = torch.argmin(dist_matrix, dim=1)
                    
                        # Assign each synthetic node to its closest original node
                        for j, syn_idx in enumerate(syn_indices):
                            orig_idx = class_indices[closest_indices[j]]
                            assignment[syn_idx, orig_idx] = 1.0
                        
                        # Print the first few assignments for debugging
                        for j in range(min(5, len(syn_indices))):
                            syn_idx = syn_indices[j]
                            orig_idx = class_indices[closest_indices[j]]
                            print(f"Synthetic node {syn_idx} (class {i}) assigned to original node {orig_idx}")
                        
                    print("Assignment matrix created using top-1 distances")
                else:
                    # Original method: uniform assignment across all nodes of the same class
                    print("Using uniform assignment across all nodes of the same class")
                    # For each class, assign synthetic nodes to all original nodes of that class
                    for i, (start, end) in enumerate(syn_class_indices.values()):
                        # Get the original indices for this class
                        class_indices = torch.where(data.labels_train == i)[0]
                        print(f"Creating assignments for class {i}: {end-start} synthetic nodes mapped to {len(class_indices)} original nodes")
                    
                        # Assign each synthetic node to its corresponding original nodes
                        for j in range(start, end):
                            assignment[j, class_indices] = 1.0 / len(class_indices)
                    
                        # Print the first assignment for debugging
                        if start < end:
                            print(f"Synthetic node {start} (class {i}) uniformly assigned to {len(class_indices)} original nodes")
                            assigned_original = torch.where(assignment[start] > 0)[0]
                            if isinstance(assigned_original, torch.Tensor):
                                first_few = assigned_original[:5].cpu().tolist()
                            else:
                                first_few = assigned_original[:5].tolist() if hasattr(assigned_original, 'tolist') else list(assigned_original[:5])
                            print(f"  Sample of assigned original nodes: {first_few}...")
            
                # Print information about the assignment matrix
                print(f"Assignment matrix created with shape {assignment.shape}")
                non_zero_counts = (assignment > 0).sum(dim=1)
                print(f"Each synthetic node is connected to {non_zero_counts.float().mean().item():.2f} original nodes on average")
                print(f"Min connections: {non_zero_counts.min().item()}, Max connections: {non_zero_counts.max().item()}")
            
                # Verify assignments for the first few synthetic nodes
                for i in range(min(5, assignment.shape[0])):
                    assigned_original = torch.where(assignment[i] > 0)[0]
                    print(f"Synthetic node {i} (class {y_syn_incremental[i].item()}) has {len(assigned_original)} connections")
                    if len(assigned_original) > 0:
                        if isinstance(assigned_original, torch.Tensor):
                            first_few = assigned_original[:5].cpu().tolist()
                        else:
                            first_few = assigned_original[:5].tolist() if hasattr(assigned_original, 'tolist') else list(assigned_original[:5])
                        print(f"  Connected to original nodes: {first_few}...")

            # Assign to data object
            data.feat_syn = x_syn
            data.labels_syn = y_syn_incremental
            data.adj_syn = adj_syn
            data.assignment = assignment  # Store the assignment matrix

            # Save reduced data if required
            if save:
                save_reduced(adj_syn, x_syn, y_syn_incremental, args)
                if verbose:
                    print(x_syn.shape, y_syn_incremental.shape, adj_syn.shape)
                # self.intermediate_evaluation(best_val=0, save=False)
                if verbose:
                    print("Saved synthetic data.")

        if verbose:
            end_total = timer()
            args.logger.info(
                f"=== Finished ECA Reduction in {end_total - start_total:.2f} sec ==="
            )

        return data

    def prepare_select(self, data, args):
        """
        Prepares and selects synthetic labels and features for coarsening.

        Parameters
        ----------
        data : TransAndInd
            The data to be processed.
        args : object
            Arguments containing various settings for the coarsening process.

        Returns
        -------
        tuple
            A tuple containing:
            - labels_syn : ndarray
                Synthesized labels.
            - labels_train : tensor
                Training labels.
            - syn_class_indices : dict
                Dictionary mapping class indices to their start and end positions in labels_syn.
        """

        labels_train = data.labels_train.numpy()
        counter = Counter(labels_train.tolist())

        # Sort classes by their frequency (ascending)
        sorted_counter = sorted(counter.items(), key=lambda x: x[1])

        # Keep track of where each class will reside in labels_syn if needed
        syn_class_indices = {}

        # We'll create a list of arrays and then concatenate once,
        # which is more efficient than extending lists in every iteration.
        labels_syn_list = []

        pos = 0
        for c, freq in sorted_counter:
            # Compute how many instances of this label to keep
            count = max(int(freq * args.reduction_rate), 1)

            # Record the start and end indices for the current class
            syn_class_indices[c] = (pos, pos + count)

            # Create a NumPy array of repeated label c, append to list
            labels_syn_list.append(np.full(count, c, dtype=labels_train.dtype))

            # Update position
            pos += count

        labels_syn = np.concatenate(labels_syn_list)

        return labels_syn, data.labels_train, syn_class_indices


def perform_balance_evolve_clusteringjk(
    x_c_current: np.ndarray,  # numpy array of shape (#points, d)
    y_syn,  # Not used in this snippet, but left for future expansions
    c,  # class label (unused in snippet, but you can log it if needed)
    x_syn_c,
    # previous centroids (Tensor or None)
    args,
    n_c: int,  # number of clusters for class c
    epsilon: float = 1e-5,  # Convergence threshold
    max_iters: int = 100,  # Maximum number of iterations
    save_p = False,
    class_id=0

) -> torch.Tensor:
    """
    Incremental Clustering with support for both K-Means and Fuzzy C-Means based on the fuzziness parameter.

    - x_c_current: Cumulative data for class c (numpy array of shape [#points, d])
    - y_syn: Not used in this snippet, but left for future expansions
    - c: Class label (unused in snippet, but can be used for logging)
    - x_syn_c: Previous centroids (Tensor or None). If provided but has a different number of centroids than n_c,
               it will be adjusted by adding or removing centroids.
    - args: Argument container with attributes 'device' and 'seed'.
    - data: Not used in this snippet
    - n_c: Number of clusters for class c
    - fuzziness: Fuzziness parameter m. If m=1.0, performs K-Means. If m > 1.0, performs Fuzzy C-Means.
    - epsilon: Convergence threshold for centroid/membership updates
    - max_iters: Maximum number of iterations to prevent infinite loops
    - returns: Updated centroids (Tensor of shape [n_c, d])
    """
    device = torch.device(args.device)
    x_c_torch = torch.tensor(x_c_current, dtype=torch.float32, device=device)

    # For reproducibility
    with torch.random.fork_rng():
        torch.manual_seed(args.seed)
         # ----- Initialization -----
        # For K-Means: work with torch tensors; for Fuzzy C-Means: work with numpy arrays.
        if args.fuzziness == 1.0:
            x_c_torch = torch.tensor(x_c_current, dtype=torch.float32, device=device)
            if x_syn_c is None:
                if x_c_torch.size(0) < n_c:
                    raise ValueError(f"Not enough data to pick {n_c} distinct centroids for class {c}.")
                rand_indices = torch.randperm(x_c_torch.size(0))[:n_c]
                centers = x_c_torch[rand_indices].clone()
            else:
                old_count = x_syn_c.shape[0]
                if old_count == n_c:
                    centers = x_syn_c.clone()
                elif old_count < n_c:
                    centers = x_syn_c.clone()
                    needed = n_c - old_count
                    if x_c_torch.size(0) < needed:
                        raise ValueError(f"Not enough data to add {needed} new centroids for class {c}.")
                    # Use your custom incremental_kmeanspp_init to choose new centroids
                    new_centers = incremental_kmeanspp_init(
                        new_data=x_c_torch,
                        old_centers=x_syn_c,
                        needed=needed,
                        device=device,
                    )
                    centers = torch.cat([centers, new_centers], dim=0)
                else:  # too many old centroids: truncate
                    centers = x_syn_c[:n_c].clone()

        else:  # Fuzzy C-Means branch: work in NumPy
            if x_syn_c is None:
                if x_c_current.shape[0] < n_c:
                    raise ValueError(f"Not enough data to pick {n_c} distinct centroids for class {c}.")
                rand_indices = random.permutation(x_c_current.shape[0])[:n_c]
                centers_np = x_c_current[rand_indices].copy()
            else:
                # Convert previous centroids to NumPy (if they aren't already)
                x_syn_np = x_syn_c.cpu().numpy() if isinstance(x_syn_c, torch.Tensor) else np.array(x_syn_c)
                old_count = x_syn_np.shape[0]
                if old_count == n_c:
                    centers_np = x_syn_np.copy()
                elif old_count < n_c:
                    centers_np = x_syn_np.copy()
                    needed = n_c - old_count
                    if x_c_current.shape[0] < needed:
                        raise ValueError(f"Not enough data to add {needed} new centroids for class {c}.")
                    rand_indices = random.permutation(x_c_current.shape[0])[:needed]
                    new_centers = x_c_current[rand_indices].copy()
                    centers_np = np.concatenate([centers_np, new_centers], axis=0)
                else:
                    centers_np = x_syn_np[:n_c].copy()

        # ----- Clustering -----
        if args.fuzziness == 1.0:
            # K-Means clustering (using Torch)
            rep_runs = args.rep_fuzz  # Use the same number of restarts as fuzzy C-means
            best_obj = float('inf')
            best_centers = None
            best_assignments = None

            for rep in range(rep_runs):
                current_seed = args.seed + rep
                with torch.random.fork_rng():
                    torch.manual_seed(current_seed)
                    
                    # Initialize centers for this run
                    if rep == 0 and centers is not None:
                        current_centers = centers.clone()
                    else:
                        # Random initialization
                        rand_indices = torch.randperm(x_c_torch.size(0))[:n_c]
                        current_centers = x_c_torch[rand_indices].clone()

                    # Run K-Means
                    for iteration in range(max_iters):
                        # Compute squared Euclidean distances: [points, n_c]
                        diff = x_c_torch.unsqueeze(1) - current_centers.unsqueeze(0)
                        dist = (diff ** 2).sum(dim=2)
                        # Hard assignment to the nearest center
                        current_assignments = dist.argmin(dim=1)
                        new_centers = current_centers.clone()
                        
                        # Update centers
                        for j in range(n_c):
                            mask = (current_assignments == j)
                            if mask.sum() > 0:
                                new_centers[j] = x_c_torch[mask].mean(dim=0)
                            else:
                                # Reinitialize an empty cluster to a random point
                                new_centers[j] = x_c_torch[torch.randint(0, x_c_torch.size(0), (1,)).item()]
                        
                        center_shift = (new_centers - current_centers).pow(2).sum().sqrt().item()
                        current_centers = new_centers
                        
                        if center_shift < epsilon:
                            break

                    # Compute balanced SSE objective
                    # 1. Compute base SSE
                    base_sse = dist.min(dim=1)[0].sum().item()
                    
                    # 2. Compute balance penalty
                    cluster_sizes = torch.bincount(current_assignments, minlength=n_c).float()
                    ideal_size = x_c_torch.size(0) / n_c
                    balance_penalty = ((cluster_sizes - ideal_size) ** 2).sum().item()
                    
                    # 3. Combine into final objective
                    print(f"base_sse: {base_sse}, balance_penalty: {balance_penalty}")
                    final_obj = base_sse + args.balance_alpha*balance_penalty

                    # Update best result if this run is better
                    if final_obj < best_obj:
                        best_obj = final_obj
                        best_centers = current_centers
                        best_assignments = current_assignments

            print(f"Best K-Means objective value: {best_obj}")
            centers = best_centers

            # ----- Compute Partition Matrix -----
            # Create a one-hot encoded partition matrix from the best assignments
            partition_matrix = torch.zeros((x_c_torch.size(0), n_c), device=x_c_torch.device)
            partition_matrix[torch.arange(x_c_torch.size(0)), best_assignments] = 1

            # Convert the partition matrix to a NumPy array
            partition_matrix_np = partition_matrix.cpu().numpy()

            # Save the partition matrix as a NumPy file if required
            if save_p:
                np.save(f"{args.dataset}_{args.si}_{class_id}_partition_matrix.npy", partition_matrix_np)

        else:
            # centers = parallel_fuzzy_cmeans(args, x_c_current, n_c=n_c, epsilon=epsilon, max_iters=max_iters, device=args.device, save_p=save_p,class_id=class_id)
            # Fuzzy C-Means clustering using skfuzzy
            m = args.fuzziness
            # Prepare data: skfuzzy expects data as (features, samples)
            data_T = np.array(x_c_current, dtype=np.float64).T  # shape: (d, n_samples)
            n_samples = data_T.shape[1]

            def init_membership_from_centers(centers_array, data):
                n_c_local = centers_array.shape[0]
                n_samples_local = data.shape[1]
                dists = pairwise_distances(data.T, centers_array)  # (n_samples, n_clusters)
                dists = np.clip(dists, 1e-10, None)
                power = np.clip(2 / (m - 1), -10, 10)
                inv_dists = np.clip(np.power(dists, -power), 0, 1e10)
                sum_inv_dists = np.sum(inv_dists, axis=0, keepdims=True)
                sum_inv_dists[sum_inv_dists == 0] = 1  # Avoid NaN
                U = inv_dists / sum_inv_dists  # Normalize
                return U.T  # Transpose to match expected output


            # If we have previous centroids (centers_np), compute initial membership; otherwise, random init.
            if 'centers_np' in locals():
                init_u = init_membership_from_centers(centers_np, data_T)
            else:
                init_u = np.random.rand(n_c, n_samples)
                init_u /= init_u.sum(axis=0, keepdims=True)

            # Use multiple restarts and choose the best clustering outcome.
            rep_runs = args.rep_fuzz
            best_obj = np.inf
            best_cntr = None

            for rep in range(rep_runs):
                current_seed = args.seed + rep
                # For the first run, if we computed an init membership, reuse it; else generate a random one.
                if rep == 0 and 'centers_np' in locals():
                    current_init_u = init_u.copy()
                else:
                    current_init_u = np.random.rand(n_c, n_samples)
                    current_init_u /= current_init_u.sum(axis=0, keepdims=True)

                cntr, u, u0, d, jm, p, fpc = fuzz.cluster.cmeans(
                    data_T,
                    c=n_c,
                    m=m,
                    error=epsilon,
                    maxiter=max_iters,
                    init=current_init_u,
                    seed=current_seed
                )
                base_obj = jm[-1]
                # Compute effective cluster sizes: sum fuzzy memberships for each cluster.
                sizes = u.sum(axis=1)
                ideal = n_samples / n_c
                balance_penalty = np.sum((sizes - ideal) ** 2)
                final_obj = base_obj + args.balance_alpha*balance_penalty

                if final_obj < best_obj:
                    best_obj = final_obj
                    best_cntr = cntr

            print("Best final objective value:", best_obj)
            centers = torch.from_numpy(best_cntr).float().to(device)
        return centers

def init_membership_from_centers(centers_array, data, m):
    n_samples_local = data.shape[1]
    dists = pairwise_distances(data.T, centers_array)  # (n_samples, n_clusters)
    dists = np.clip(dists, 1e-10, None)
    power = np.clip(2 / (m - 1), -10, 10)
    inv_dists = np.clip(np.power(dists, -power), 0, 1e10)
    sum_inv_dists = np.sum(inv_dists, axis=0, keepdims=True)
    sum_inv_dists[sum_inv_dists == 0] = 1  # Avoid NaN
    U = inv_dists / sum_inv_dists  # Normalize
    return U.T  # Transpose to match expected output

def run_fuzzy_cmeans(rep, args, data_T, n_c, m, epsilon, max_iters, init_u, n_samples):
    current_seed = args.seed + rep
    
    if rep == 0 and init_u is not None:
        current_init_u = init_u.copy()
    else:
        current_init_u = random.rand(n_c, n_samples)
        current_init_u /= current_init_u.sum(axis=0, keepdims=True)
    
    cntr, u, u0, d, jm, p, fpc = fuzz.cluster.cmeans(
        data_T,
        c=n_c,
        m=m,
        error=epsilon,
        maxiter=max_iters,
        init=current_init_u,
        seed=current_seed
    )
    
    base_obj = jm[-1]
    sizes = u.sum(axis=1)
    ideal = n_samples / n_c
    balance_penalty = np.sum((sizes - ideal) ** 2)
    final_obj = base_obj + args.balance_alpha*balance_penalty
    
    return final_obj, cntr,u 

def incremental_kmeanspp_init(
    new_data: torch.Tensor, old_centers: torch.Tensor, needed: int, device: torch.device
) -> torch.Tensor:
    """
    Pick `needed` new centroids from `new_data` via an incremental kmeans++ approach,
    given already-existing `old_centers`.
    """
    # If nothing to pick, return empty
    if needed <= 0:
        return torch.empty(0, old_centers.size(1), device=device)

    # We'll store chosen new centers here
    chosen = []

    # Step A: Precompute distance from each point to the nearest *old* center
    # ------------------------------------------------------------------------
    if old_centers is not None and old_centers.size(0) > 0:
        # dist_to_old: [N, old_count]
        diff_old = new_data.unsqueeze(1) - old_centers.unsqueeze(0)
        dist_to_old = (diff_old**2).sum(dim=2)  # [N, old_count]
        # nearest_dist: [N]
        nearest_dist = dist_to_old.min(dim=1).values
    else:
        # If no old centers, treat nearest_dist as infinity => pick first centroid random
        nearest_dist = torch.full((new_data.size(0),), float("inf"), device=device)

    # Step B: Iteratively pick `needed` new centroids
    # -----------------------------------------------
    for i in range(needed):
        # Probability of picking each point is proportional to nearest_dist^2
        dist_sq = nearest_dist  # shape [N]
        total = dist_sq.sum()

        if total <= 1e-12:
            # If sum of distances is extremely small, pick random to avoid numerical issues
            idx = torch.randint(0, new_data.size(0), (1,), device=device).item()
        else:
            # Sample a random threshold
            r = torch.rand(1, device=device).item() * total.item()

            # Walk through the cumulative sum to find which point crosses r
            cumulative = 0.0
            idx = 0
            for j in range(new_data.size(0)):
                cumulative += dist_sq[j].item()
                if cumulative >= r:
                    idx = j
                    break

        # Add the chosen center
        center_chosen = new_data[idx : idx + 1]  # shape [1, d]
        chosen.append(center_chosen)

        # Update nearest_dist to reflect new center
        diff_new = new_data - center_chosen  # shape [N, d]
        dist_new = (diff_new**2).sum(dim=1)  # shape [N]
        nearest_dist = torch.minimum(nearest_dist, dist_new)

    # Stack chosen new centroids
    new_centers = torch.cat(chosen, dim=0)
    return new_centers


# ══════════════════════════════════════════════════════════════════════════════
# 10. CONFIGURATION  (graphslim/config.py + scripts/run_<dataset>_evolve.sh)
# ══════════════════════════════════════════════════════════════════════════════

# Hyper-parameters from scripts/run_<dataset>_evolve.sh (the values the .sh passes on the CLI).
DATASET_PRESETS = {
    #                 alpha  beta  gamma   ewd     fuzziness rep_fuzz depth
    "cora":          dict(agg_alpha=0.9, agg_beta=0.9, agg_gamma=-0.1, eval_wd=0.0005, fuzziness=1.3, rep_fuzz=50, depth=2),
    "citeseer":      dict(agg_alpha=0.5, agg_beta=0.9, agg_gamma=-0.3, eval_wd=0.001,  fuzziness=1.3, rep_fuzz=50, depth=2),
    "pubmed":        dict(agg_alpha=0.3, agg_beta=0.9, agg_gamma=-0.2, eval_wd=0.0005, fuzziness=1.1, rep_fuzz=50, depth=2),
    "flickr":        dict(agg_alpha=0.2, agg_beta=0.0, agg_gamma=0.3,  eval_wd=0.001,  fuzziness=1.0, rep_fuzz=1,  depth=2),
    "reddit":        dict(agg_alpha=0.2, agg_beta=0.9, agg_gamma=0.7,  eval_wd=0.0005, fuzziness=1.0, rep_fuzz=1,  depth=2),
    "ogbn-arxiv":    dict(agg_alpha=0.5, agg_beta=0.0, agg_gamma=0.6,  eval_wd=0.001,  fuzziness=1.0, rep_fuzz=1,  depth=2),
    "ogbn-products": dict(agg_alpha=0.1, agg_beta=0.0, agg_gamma=0.9,  eval_wd=0.001,  fuzziness=1.0, rep_fuzz=1,  depth=2),
}

# Defaults of graphslim/config.py for everything the .sh does not set.
# Some scripts switch to different values when called with --evolve
# (run_reddit_evolve.sh and run_ogbn-products_evolve.sh, "Update parameters for evolve mode").
EVOLVE_PRESETS = {
    "reddit":        dict(agg_alpha=0.1, agg_beta=0.9, agg_gamma=0.5, eval_wd=0.0005),
    "ogbn-products": dict(agg_alpha=0.3, agg_beta=0.0, agg_gamma=0.6, eval_wd=0.0005),
}

GLOBAL_DEFAULTS = dict(agg_alpha=0.3, agg_beta=0.9, agg_gamma=0.0, eval_wd=0.0, fuzziness=1.0, rep_fuzz=20, depth=2)

REPRESENTATIVE_R = {"cora": 0.5, "citeseer": 0.5, "pubmed": 0.5, "flickr": 0.01, "reddit": 0.001,
                    "ogbn-arxiv": 0.01, "ogbn-products": 0.001}


def get_args(argv=None):
    p = argparse.ArgumentParser(description="GECC graph condensation + evaluation (single file)",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--dataset", "-D", default="cora",
                   choices=["cora", "citeseer", "pubmed", "flickr", "reddit", "ogbn-arxiv", "ogbn-products"])
    p.add_argument("--evolve", action="store_true",
                   help="evolving setting: run si = 1, 1+2, 1+2+3, 1+2+3+4, 1+2+3+4+5, re-using previous centroids")
    p.add_argument("--no_incremental", action="store_true",
                   help="with --evolve: run the five time steps but condense each one from scratch "
                        "(no centroid reuse; paper Table 11 'If Incre. = False', e.g. Flickr, ogbn-arxiv)")
    p.add_argument("--si", default=None,
                   help="run only this split combination (e.g. '1+2'); default: 1+2+3+4+5 (or the evolve sequence)")
    p.add_argument("--realworld", action="store_true", help="temporal splits (needs node_year)")
    # GECC hyper-parameters (None -> dataset preset -> config.py default)
    p.add_argument("--agg_alpha", type=float, default=None, help="weight of hop-1 features")
    p.add_argument("--agg_beta", type=float, default=None, help="weight of hop-2 features")
    p.add_argument("--agg_gamma", type=float, default=None, help="weight of hop-0 (raw) features")
    p.add_argument("--fuzziness", type=float, default=None, help="1.0 = K-Means, >1 = Fuzzy C-Means")
    p.add_argument("--rep_fuzz", type=int, default=None, help="clustering restarts")
    p.add_argument("--depth", type=int, default=None, help="number of aggregation hops (0-5)")
    p.add_argument("--eval_wd", "--ewd", type=float, default=None, help="weight decay of the evaluation GCN")
    p.add_argument("--balance_alpha", type=float, default=1.0, help="cluster-size balance penalty")
    p.add_argument("--reduction_rate", "-R", type=float, default=-1.0,
                   help="-1 = representative rate of the paper (cora/citeseer/pubmed 0.5, arxiv 0.01, ...)")
    # evaluation
    p.add_argument("--run_eval", type=int, default=10, help="number of evaluation runs (mean +/- std)")
    p.add_argument("--eval_epochs", "--ee", type=int, default=300)
    p.add_argument("--hidden", "-H", type=int, default=256)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--weight_decay", "--wd", type=float, default=0.0)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--nlayers", type=int, default=2)
    p.add_argument("--with_bn", action="store_true")
    # misc
    p.add_argument("--seed", "-S", type=int, default=1)
    p.add_argument("--gpu_id", "-G", type=int, default=0, help="-1 = CPU (falls back to CPU if no CUDA)")
    p.add_argument("--pre_norm", type=lambda s: str(s).lower() in ("1", "true", "yes"), default=True,
                   help="L1-normalise features of cora/citeseer/pubmed")
    p.add_argument("--load_path", "--lp", default="./data", help="where datasets are downloaded")
    p.add_argument("--save_path", "--sp", default="./checkpoints",
                   help="root for splits, condensed graphs, logs and results")
    p.add_argument("--build_assignment", action="store_true",
                   help="also build the (debug) dense synthetic->original assignment matrix")
    p.add_argument("--verbose", "-V", action="store_true")
    args = p.parse_args(argv)

    # resolve hyper-parameters: CLI > dataset preset > config.py default
    preset = dict(DATASET_PRESETS.get(args.dataset, {}))
    if args.evolve:
        preset.update(EVOLVE_PRESETS.get(args.dataset, {}))
    for k, v in GLOBAL_DEFAULTS.items():
        if getattr(args, k) is None:
            setattr(args, k, preset.get(k, v))
    if not (0 <= args.depth <= 5):
        p.error("Depth must be between 0 and 5")

    # fixed settings (graphslim/config.py: setting_config)
    if args.reduction_rate == -1:
        args.reduction_rate = REPRESENTATIVE_R[args.dataset]
    args.setting = "trans" if args.dataset in ["cora", "citeseer", "pubmed", "ogbn-arxiv", "ogbn-products"] else "ind"
    args.metric = accuracy
    args.method = "gecc"
    args.split = "fixed"
    args.final_eval_model = "GCN"
    args.attack = None

    if args.gpu_id >= 0 and torch.cuda.is_available():
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", f"{args.gpu_id}")
        args.device = "cuda:0"
    else:
        if args.gpu_id >= 0:
            print("CUDA not available -> running on CPU")
        args.device = "cpu"
    return args


def setup_logger(args, path):
    os.makedirs(f"{path}/logs/{args.method}", exist_ok=True)
    logger = logging.getLogger(f"gecc_{args.dataset}_{args.si}")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False
    fh = logging.FileHandler(f"{path}/logs/{args.method}/{args.dataset}_{args.reduction_rate}.log")
    fh.setFormatter(logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s"))
    logger.addHandler(fh)
    logger.addHandler(logging.StreamHandler(sys.stdout))
    return logger


# ══════════════════════════════════════════════════════════════════════════════
# 11. PIPELINE  (split.py + run_<dataset>_evolve.sh + train_split.py)
# ══════════════════════════════════════════════════════════════════════════════

def run_one_split(base_args, si, base_data, split_dir):
    """Equivalent of one `python train_split.py --si <si> ...` call."""
    args = copy.copy(base_args)
    args.si = si
    args.save_path = os.path.join(base_args.save_path, si)   # config.py: save_path/<si>
    args.logger = setup_logger(args, args.save_path)
    args.logger.info(
        f"==== dataset={args.dataset}, method=gecc, si={si} ====\n"
        f"alpha={args.agg_alpha}, beta={args.agg_beta}, gamma={args.agg_gamma}, ewd={args.eval_wd}, "
        f"fuzziness={args.fuzziness}, rep={args.rep_fuzz}, depth={args.depth}, balance_alpha={args.balance_alpha}, "
        f"reduction_rate={args.reduction_rate}, evolve={args.evolve}, device={args.device}")

    t0 = time.time()
    seed_everything(args.seed)
    graph = get_split(args, si, base_data, out_dir=split_dir, realworld=args.realworld)
    t_data = time.time() - t0

    t0 = time.time()
    agent = GECC(setting=args.setting, data=graph, args=args)
    reduced_graph = agent.reduce(graph, verbose=True)
    t_reduce = time.time() - t0
    print(f"[Time] reduce: {t_reduce:.2f} s")

    t0 = time.time()
    evaluator = Evaluator(args)
    test_mean, test_std, val_mean, val_std = evaluator.evaluate(reduced_graph, model_type="GCN")
    t_eval = time.time() - t0
    print(f"[Time] evaluation: {t_eval:.2f} s")

    n_train = int(len(graph.labels_train))
    return dict(si=si, n_train=n_train, n_syn=int(reduced_graph.feat_syn.shape[0]),
                val_mean=100 * float(val_mean), val_std=100 * float(val_std),
                test_mean=100 * float(test_mean), test_std=100 * float(test_std),
                t_reduce=t_reduce, t_eval=t_eval)


def main(argv=None):
    args = get_args(argv)
    os.makedirs(args.save_path, exist_ok=True)
    os.makedirs(args.load_path, exist_ok=True)

    if args.si is not None:
        sis = [args.si]
    elif args.evolve:
        sis = ["1", "1+2", "1+2+3", "1+2+3+4", "1+2+3+4+5"]
        if args.no_incremental:
            args.evolve = False          # GECC then starts every step from scratch
    else:
        sis = ["1+2+3+4+5"]

    print("=" * 78)
    print(f"GECC | dataset={args.dataset} | setting={args.setting} | reduction_rate={args.reduction_rate} "
          f"| evolve={args.evolve} | device={args.device}")
    print(f"alpha={args.agg_alpha} beta={args.agg_beta} gamma={args.agg_gamma} ewd={args.eval_wd} "
          f"fuzziness={args.fuzziness} rep={args.rep_fuzz} depth={args.depth} balance_alpha={args.balance_alpha}")
    print(f"torch_sparse={'yes' if HAS_TORCH_SPARSE else 'NO (pure-torch fallback)'}")
    print("=" * 78)
    if args.fuzziness != 1.0 and fuzz is None:
        sys.exit("fuzziness > 1 needs scikit-fuzzy:  pip install scikit-fuzzy")

    # ---- 1) load the dataset once ----------------------------------------------
    t0 = time.time()
    seed_everything(args.seed)
    base_data = get_dataset(args.dataset, args, load_path=args.load_path)
    print(f"[Time] get_data: {time.time() - t0:.2f} s")

    # ---- 2) create the 5 evolving splits if they don't exist (split.py) ---------
    split_dir = os.path.join(args.save_path, "evolve_dataset")
    if not splits_exist(args, split_dir, args.realworld):
        print(f"Creating 5 splits of the training set in {split_dir}/{args.dataset} ...")
        seed_everything(args.seed)
        split_dataset(base_data, args, n_splits=5, out_dir=split_dir, realworld=args.realworld)
    else:
        print(f"Using existing splits in {split_dir}/{args.dataset}")

    # ---- 3+4) condense + evaluate for every split combination ------------------
    results = []
    for si in sis:
        print("\n" + "#" * 78 + f"\n# split {si}\n" + "#" * 78)
        results.append(run_one_split(args, si, base_data, split_dir))

    # ---- 5) summary --------------------------------------------------------------
    print("\n" + "=" * 78)
    print(f"RESULTS  GECC on {args.dataset}  (GCN, {args.run_eval} runs, reduction_rate={args.reduction_rate})")
    print("=" * 78)
    print(f"{'split':<12}{'#train':>8}{'#syn':>8}{'val acc (%)':>18}{'test acc (%)':>18}{'reduce (s)':>12}")
    for r in results:
        print(f"{r['si']:<12}{r['n_train']:>8}{r['n_syn']:>8}"
              f"{r['val_mean']:>11.2f} ± {r['val_std']:<4.2f}{r['test_mean']:>11.2f} ± {r['test_std']:<4.2f}"
              f"{r['t_reduce']:>12.1f}")
    print("=" * 78)

    out = os.path.join(args.save_path, f"results_gecc_{args.dataset}{'_evolve' if args.evolve else ''}{'_evolve_scratch' if args.no_incremental and len(sis) > 1 else ''}.json")
    hp = {k: getattr(args, k) for k in ["dataset", "reduction_rate", "agg_alpha", "agg_beta", "agg_gamma",
                                         "eval_wd", "fuzziness", "rep_fuzz", "depth", "balance_alpha",
                                         "run_eval", "eval_epochs", "seed", "evolve", "no_incremental", "realworld"]}
    with open(out, "w") as f:
        json.dump({"hyperparameters": hp, "results": results}, f, indent=2)
    print(f"Results saved to {out}")
    return results


if __name__ == "__main__":
    main()
