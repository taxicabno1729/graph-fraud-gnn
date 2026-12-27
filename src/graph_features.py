"""Graph feature construction and adjacency normalisation.

`build_features(edges, accounts, snapshot_end_day)` computes 19 node features
from ONE snapshot of edges (pre-split for the train graph, post-split for the
test graph). Only edge structure and static account attributes are used; the
`label` and `ring_id` columns are never touched.

Features:
  in_degree_log, out_degree_log, degree_log, unique_counterparties_log,
  weighted_in_log, weighted_out_log, reciprocity, clustering,
  neighbor_mean_degree_log, two_hop_size_log, component_size_log, pagerank_log,
  mean_amount_log, round_amount_share, channel_diversity, n_devices,
  shared_device_count, account_age_days, kyc_tier
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components

FEATURE_COLUMNS = [
    "in_degree_log",
    "out_degree_log",
    "degree_log",
    "unique_counterparties_log",
    "weighted_in_log",
    "weighted_out_log",
    "reciprocity",
    "clustering",
    "neighbor_mean_degree_log",
    "two_hop_size_log",
    "component_size_log",
    "pagerank_log",
    "mean_amount_log",
    "round_amount_share",
    "channel_diversity",
    "n_devices",
    "shared_device_count",
    "account_age_days",
    "kyc_tier",
]


def normalized_adjacency(a_dir: sparse.csr_matrix) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
    """Return (A_norm, A_und) where A_norm = D^-1/2 (A_und + I) D^-1/2."""
    n = a_dir.shape[0]
    a_und = (a_dir + a_dir.T).tocsr()
    a_und.data = np.ones_like(a_und.data, dtype=np.float64)
    a_und.setdiag(0)
    a_und.eliminate_zeros()
    a_self = a_und + sparse.eye(n, format="csr", dtype=np.float64)
    deg = np.asarray(a_self.sum(axis=1)).ravel()
    inv_sqrt = 1.0 / np.sqrt(np.maximum(deg, 1e-12))
    d_mat = sparse.diags(inv_sqrt)
    a_norm = (d_mat @ a_self @ d_mat).tocsr()
    return a_norm, a_und


def pagerank(a_dir: sparse.csr_matrix, damping: float = 0.85, iters: int = 30) -> np.ndarray:
    """Deterministic PageRank on a binary directed adjacency (dangling mass redistributed)."""
    n = a_dir.shape[0]
    if n == 0:
        return np.zeros(0)
    out = np.asarray(a_dir.sum(axis=1)).ravel()
    dangling = out == 0
    a_t = a_dir.T.tocsr()
    p = np.full(n, 1.0 / n)
    for _ in range(iters):
        contrib = np.where(out > 0, p / np.maximum(out, 1.0), 0.0)
        dangling_mass = float(p[dangling].sum())
        p = (1.0 - damping) / n + damping * (a_t @ contrib + dangling_mass / n)
    return np.asarray(p).ravel()


def _round_amount_mask(amount: np.ndarray) -> np.ndarray:
    a = np.asarray(amount, dtype=float)
    return (a >= 50.0) & (np.abs(a - 50.0 * np.round(a / 50.0)) < 0.01)


def build_features(
    edges: pd.DataFrame,
    accounts: pd.DataFrame,
    snapshot_end_day: float,
) -> tuple[pd.DataFrame, dict]:
    """Compute node features + adjacency for one edge snapshot.

    `edges` needs src, dst, amount_usd, channel, device_id.
    `accounts` needs account_id, created_day, kyc_tier (label/ring_id unused).
    Returns (features DataFrame indexed by account_id, graph dict).
    """
    acc = accounts.reset_index(drop=True)
    ids = acc["account_id"].tolist()
    index = {a: i for i, a in enumerate(ids)}
    n = len(ids)

    e = edges.copy()
    e["_s"] = e["src"].map(index).astype("int64")
    e["_d"] = e["dst"].map(index).astype("int64")
    e = e[e["_s"].notna() & e["_d"].notna()].copy()
    e["_s"] = e["_s"].astype(int)
    e["_d"] = e["_d"].astype(int)
    src = e["_s"].to_numpy()
    dst = e["_d"].to_numpy()
    amount = e["amount_usd"].to_numpy(dtype=float)
    amount_log = np.log1p(np.maximum(amount, 0.0))

    a_dir = sparse.coo_matrix(
        (np.ones(len(e), dtype=np.float64), (src, dst)), shape=(n, n)
    ).tocsr()
    a_dir.data = np.ones_like(a_dir.data)
    a_norm, a_und = normalized_adjacency(a_dir)

    out_deg = np.asarray(a_dir.sum(axis=1)).ravel()
    in_deg = np.asarray(a_dir.sum(axis=0)).ravel()
    deg_und = np.asarray(a_und.sum(axis=1)).ravel()
    unique_cp = np.asarray(a_und.getnnz(axis=1)).ravel()

    weighted_out = np.bincount(src, weights=amount, minlength=n)
    weighted_in = np.bincount(dst, weights=amount, minlength=n)

    mutual = a_dir.multiply(a_dir.T).getnnz(axis=1).astype(float)
    reciprocity = np.where(out_deg > 0, mutual / np.maximum(out_deg, 1.0), 0.0)
    reciprocity = np.clip(reciprocity, 0.0, 1.0)

    # clustering on the undirected projection
    a2 = a_und @ a_und
    tri = np.asarray(a2.multiply(a_und).sum(axis=1)).ravel() / 2.0
    possible = deg_und * (deg_und - 1.0)
    clustering = np.where(possible > 0, 2.0 * tri / np.maximum(possible, 1.0), 0.0)
    clustering = np.clip(clustering, 0.0, 1.0)

    neighbor_mean = np.asarray(a_und @ deg_und).ravel() / np.maximum(deg_und, 1.0)
    two_hop = (a_und @ a_und).tocsr()
    two_hop.data = np.ones_like(two_hop.data)
    two_hop.setdiag(0)
    two_hop = two_hop.getnnz(axis=1).astype(float)

    n_comp, comp_labels = connected_components(a_und, directed=False)
    comp_sizes = np.bincount(comp_labels)
    component_size = comp_sizes[comp_labels].astype(float)

    pr = pagerank(a_dir)

    # outgoing-edge behavioural attributes
    out_cnt = np.bincount(src, minlength=n).astype(float)
    mean_amount_log = np.where(
        out_cnt > 0, np.bincount(src, weights=amount_log, minlength=n) / np.maximum(out_cnt, 1), 0.0
    )
    is_round = _round_amount_mask(amount).astype(float)
    round_share = np.where(
        out_cnt > 0, np.bincount(src, weights=is_round, minlength=n) / np.maximum(out_cnt, 1), 0.0
    )

    out_pairs = e[["_s", "channel", "device_id"]].copy()
    channel_div = out_pairs.drop_duplicates(subset=["_s", "channel"]).groupby("_s").size().reindex(range(n), fill_value=0).to_numpy(dtype=float)
    dev_pairs = out_pairs[["_s", "device_id"]].drop_duplicates()
    n_devices = dev_pairs.groupby("_s").size().reindex(range(n), fill_value=0).to_numpy(dtype=float)
    dev_users = dev_pairs.groupby("device_id")["_s"].nunique()
    dev_pairs = dev_pairs.assign(users=dev_pairs["device_id"].map(dev_users).astype(float))
    dev_pairs["other_users"] = dev_pairs["users"] - 1.0
    shared_dev = dev_pairs.groupby("_s")["other_users"].max().reindex(range(n), fill_value=0.0).to_numpy(dtype=float)

    age = np.clip(snapshot_end_day - acc["created_day"].to_numpy(dtype=float), 0.0, None)
    feats = pd.DataFrame(
        {
            "account_id": ids,
            "in_degree_log": np.log1p(in_deg),
            "out_degree_log": np.log1p(out_deg),
            "degree_log": np.log1p(deg_und),
            "unique_counterparties_log": np.log1p(unique_cp),
            "weighted_in_log": np.log1p(weighted_in),
            "weighted_out_log": np.log1p(weighted_out),
            "reciprocity": reciprocity,
            "clustering": clustering,
            "neighbor_mean_degree_log": np.log1p(neighbor_mean),
            "two_hop_size_log": np.log1p(two_hop),
            "component_size_log": np.log1p(component_size),
            "pagerank_log": np.log1p(pr * n),
            "mean_amount_log": mean_amount_log,
            "round_amount_share": round_share,
            "channel_diversity": channel_div,
            "n_devices": n_devices,
            "shared_device_count": shared_dev,
            "account_age_days": age,
            "kyc_tier": acc["kyc_tier"].to_numpy(dtype=float),
        }
    ).set_index("account_id")
    feats = feats[FEATURE_COLUMNS].astype(float).fillna(0.0)
    graph = {
        "adj_norm": a_norm,
        "adj_und": a_und,
        "adj_dir": a_dir,
        "edge_counts": {"in": in_deg, "out": out_deg},
    }
    return feats, graph
