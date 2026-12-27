"""Committed dataset: scale, ring labels, temporal split and no-leakage checks."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.graph_features import build_features

ROOT = Path(__file__).resolve().parent.parent
T_MS = int(pd.Timestamp("2026-11-16T00:00:00Z").timestamp() * 1000)


def _load():
    accounts = pd.read_csv(ROOT / "data" / "accounts.csv")
    accounts = accounts.sort_values("account_id").reset_index(drop=True)
    edges = pd.read_csv(ROOT / "data" / "edges.csv")
    manifest = json.loads((ROOT / "data" / "graph_manifest.json").read_text())
    return accounts, edges, manifest


def test_dataset_scale_and_manifest_counts():
    accounts, edges, manifest = _load()
    assert 3000 <= len(accounts) <= 5000
    assert 20000 <= len(edges) <= 40000
    assert manifest["seed"] == 26
    assert manifest["nodes"]["total"] == len(accounts)
    assert manifest["edges"]["total"] == len(edges)
    pre = edges[edges["ts_ms"] < T_MS]
    post = edges[edges["ts_ms"] >= T_MS]
    assert manifest["edges"]["pre_split"] == len(pre)
    assert manifest["edges"]["post_split"] == len(post)
    assert len(pre) + len(post) == len(edges)
    assert set(edges["channel"]) <= {"app", "card", "p2p", "bank"}
    assert (edges["amount_usd"] > 0).all()
    assert edges["device_id"].notna().all()
    assert len(manifest["rings"]) == 17
    assert sum(r["size"] for r in manifest["rings"]) == 272
    assert edges["is_ring_edge"].sum() == manifest["edges"]["ring_edges"]


def test_labels_match_ring_membership_and_roles():
    accounts, _, manifest = _load()
    assert ((accounts["label"] == 1) == (accounts["role"] == "ring")).all()
    ring_members = accounts[accounts["label"] == 1]
    assert (ring_members["ring_id"] != "").all()
    assert (accounts.loc[accounts["label"] == 0, "ring_id"].fillna("") == "").all()
    counts = ring_members.groupby("ring_id").size().to_dict()
    assert counts == {r["ring_id"]: r["size"] for r in manifest["rings"]}
    exchanges = accounts[accounts["role"] == "exchange"]
    assert len(exchanges) == 40
    assert (exchanges["label"] == 0).all()
    assert (exchanges["cohort"] == "exchange").all()


def test_temporal_split_has_no_late_accounts_or_edges_in_train():
    accounts, edges, _ = _load()
    pre = edges[edges["ts_ms"] < T_MS]
    post = edges[edges["ts_ms"] >= T_MS]
    late = set(accounts.loc[accounts["cohort"] == "late", "account_id"])
    pre_nodes = set(pre["src"]) | set(pre["dst"])
    post_nodes = set(post["src"]) | set(post["dst"])
    assert not (late & pre_nodes), "late accounts must not appear in pre-split edges"
    assert late <= post_nodes, "every late account should have post-split activity"
    late_edges = edges[edges["src"].isin(late) | edges["dst"].isin(late)]
    assert (late_edges["ts_ms"] >= T_MS).all()
    # nothing post-split leaks into the train snapshot
    assert pre["ts_ms"].max() < T_MS
    assert post["ts_ms"].min() >= T_MS


def test_train_features_have_zero_late_degree():
    accounts, edges, _ = _load()
    pre = edges[edges["ts_ms"] < T_MS]
    feats, graph = build_features(pre, accounts, snapshot_end_day=15.0)
    late_idxs = accounts.index[accounts["cohort"] == "late"]
    deg = graph["edge_counts"]["in"] + graph["edge_counts"]["out"]
    assert np.all(deg[late_idxs] == 0)
    assert np.all(feats.loc[accounts.loc[late_idxs, "account_id"], "degree_log"].to_numpy() == 0)
    early_idxs = accounts.index[accounts["cohort"] == "early"]
    assert int((deg[early_idxs] > 0).sum()) >= 2400


def test_feature_builder_ignores_labels_and_ring_ids():
    accounts, edges, _ = _load()
    pre = edges[edges["ts_ms"] < T_MS]
    f1, _ = build_features(pre, accounts, 15.0)
    changed = accounts.copy()
    changed["label"] = 1 - changed["label"]
    changed["ring_id"] = "R00"
    f2, _ = build_features(pre, changed, 15.0)
    pd.testing.assert_frame_equal(f1, f2)
