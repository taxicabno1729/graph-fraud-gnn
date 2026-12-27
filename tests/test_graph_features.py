"""Graph features, adjacency normalisation, PageRank and label independence."""
import numpy as np
import pandas as pd
from scipy import sparse

from src.graph_features import (
    FEATURE_COLUMNS,
    build_features,
    normalized_adjacency,
    pagerank,
)


def _toy_edges():
    return pd.DataFrame(
        [
            {"src": "a", "dst": "b", "amount_usd": 100.0, "channel": "p2p", "device_id": "Da"},
            {"src": "b", "dst": "a", "amount_usd": 250.0, "channel": "app", "device_id": "Db"},
            {"src": "b", "dst": "c", "amount_usd": 37.5, "channel": "card", "device_id": "Db"},
        ]
    )


def _toy_accounts():
    return pd.DataFrame(
        [
            {"account_id": "a", "created_day": 0.0, "kyc_tier": 1, "label": 1, "ring_id": "R01"},
            {"account_id": "b", "created_day": 1.0, "kyc_tier": 0, "label": 0, "ring_id": ""},
            {"account_id": "c", "created_day": 2.0, "kyc_tier": 2, "label": 0, "ring_id": ""},
        ]
    )


def test_normalized_adjacency_expected_values():
    a_dir = sparse.coo_matrix(
        (np.ones(3), ([0, 1, 1], [1, 0, 2])), shape=(3, 3)
    ).tocsr()
    a_norm, a_und = normalized_adjacency(a_dir)
    # undirected edges: 0-1 and 1-2; degrees with self loops: [2, 3, 2]
    dense = a_norm.toarray()
    expected = np.array(
        [
            [1 / 2, 1 / np.sqrt(6), 0.0],
            [1 / np.sqrt(6), 1 / 3, 1 / np.sqrt(6)],
            [0.0, 1 / np.sqrt(6), 1 / 2],
        ]
    )
    assert np.allclose(dense, expected, atol=1e-12)
    assert np.allclose(dense, dense.T, atol=1e-12)
    assert np.all(np.diag(dense) > 0)
    assert a_und.toarray().sum() == 4  # two undirected edges, zero diagonal


def test_normalized_adjacency_eigenvector():
    a_dir = sparse.coo_matrix(
        (np.ones(3), ([0, 1, 1], [1, 0, 2])), shape=(3, 3)
    ).tocsr()
    a_norm, _ = normalized_adjacency(a_dir)
    deg = np.asarray(a_norm.sum(axis=1)).ravel()  # not degree; compute degree explicitly
    deg = np.array([2.0, 3.0, 2.0])
    sqrt_d = np.sqrt(deg)
    # symmetric normalised adjacency has sqrt(d) as eigenvector with eigenvalue 1
    assert np.allclose(a_norm @ sqrt_d, sqrt_d, atol=1e-12)


def test_normalized_adjacency_ignores_parallel_edges_and_direction():
    a_dir = sparse.coo_matrix(
        (np.array([1.0, 1.0, 1.0]), ([0, 1, 0], [1, 0, 1])), shape=(2, 2)
    ).tocsr()
    a_norm, a_und = normalized_adjacency(a_dir)
    assert a_und.toarray().tolist() == [[0.0, 1.0], [1.0, 0.0]]
    assert np.allclose(a_norm.toarray(), np.array([[0.5, 0.5], [0.5, 0.5]]))


def test_features_no_label_or_ring_dependence():
    edges = _toy_edges()
    accounts = _toy_accounts()
    feats, _ = build_features(edges, accounts, snapshot_end_day=15.0)
    flipped = accounts.copy()
    flipped["label"] = 1 - flipped["label"]
    flipped["ring_id"] = flipped["ring_id"].map(lambda r: r or "R99")
    stripped = accounts.drop(columns=["label", "ring_id"])
    feats_flip, _ = build_features(edges, flipped, snapshot_end_day=15.0)
    feats_strip, _ = build_features(edges, stripped, snapshot_end_day=15.0)
    pd.testing.assert_frame_equal(feats, feats_flip)
    pd.testing.assert_frame_equal(feats, feats_strip)


def test_feature_columns_and_values():
    feats, graph = build_features(_toy_edges(), _toy_accounts(), snapshot_end_day=15.0)
    assert list(feats.columns) == FEATURE_COLUMNS
    assert feats.index.tolist() == ["a", "b", "c"]
    assert not feats.isna().any().any()

    # reciprocity: a's only out-edge is reciprocated; b has one of two reciprocated
    assert feats.loc["a", "reciprocity"] == 1.0
    assert feats.loc["b", "reciprocity"] == 0.5
    assert feats.loc["c", "reciprocity"] == 0.0
    # round amounts: 100 and 250 are multiples of 50, 37.5 is not
    assert feats.loc["a", "round_amount_share"] == 1.0
    assert feats.loc["b", "round_amount_share"] == 0.5
    assert feats.loc["c", "round_amount_share"] == 0.0
    # no triangles in the undirected path a-b-c
    assert feats.loc[["a", "b", "c"], "clustering"].tolist() == [0.0, 0.0, 0.0]
    # account age at snapshot end (15 - created_day)
    assert feats.loc["a", "account_age_days"] == 15.0
    assert feats.loc["c", "account_age_days"] == 13.0
    assert feats.loc["a", "kyc_tier"] == 1.0
    # a uses one device; b uses one device; c has no outgoing edges
    assert feats.loc["a", "n_devices"] == 1.0
    assert feats.loc["c", "n_devices"] == 0.0
    assert graph["adj_norm"].shape == (3, 3)


def test_clustering_coefficient_on_triangle():
    edges = pd.DataFrame(
        [
            {"src": "a", "dst": "b", "amount_usd": 10.0, "channel": "p2p", "device_id": "D1"},
            {"src": "b", "dst": "c", "amount_usd": 10.0, "channel": "p2p", "device_id": "D1"},
            {"src": "c", "dst": "a", "amount_usd": 10.0, "channel": "p2p", "device_id": "D1"},
        ]
    )
    accounts = pd.DataFrame(
        [
            {"account_id": "a", "created_day": 0.0, "kyc_tier": 0, "label": 0, "ring_id": ""},
            {"account_id": "b", "created_day": 0.0, "kyc_tier": 0, "label": 0, "ring_id": ""},
            {"account_id": "c", "created_day": 0.0, "kyc_tier": 0, "label": 0, "ring_id": ""},
        ]
    )
    feats, _ = build_features(edges, accounts, snapshot_end_day=15.0)
    assert np.allclose(feats["clustering"].to_numpy(), 1.0)


def test_shared_device_count():
    edges = pd.DataFrame(
        [
            {"src": "a", "dst": "b", "amount_usd": 10.0, "channel": "p2p", "device_id": "D_shared"},
            {"src": "b", "dst": "a", "amount_usd": 10.0, "channel": "p2p", "device_id": "D_shared"},
            {"src": "c", "dst": "a", "amount_usd": 10.0, "channel": "p2p", "device_id": "D_own"},
        ]
    )
    accounts = pd.DataFrame(
        [
            {"account_id": "a", "created_day": 0.0, "kyc_tier": 0},
            {"account_id": "b", "created_day": 0.0, "kyc_tier": 0},
            {"account_id": "c", "created_day": 0.0, "kyc_tier": 0},
        ]
    )
    feats, _ = build_features(edges, accounts, snapshot_end_day=15.0)
    assert feats.loc["a", "shared_device_count"] == 1.0
    assert feats.loc["b", "shared_device_count"] == 1.0
    assert feats.loc["c", "shared_device_count"] == 0.0


def test_component_size_and_pagerank():
    edges = pd.DataFrame(
        [
            {"src": "a", "dst": "b", "amount_usd": 10.0, "channel": "p2p", "device_id": "D1"},
            {"src": "c", "dst": "d", "amount_usd": 10.0, "channel": "p2p", "device_id": "D2"},
        ]
    )
    accounts = pd.DataFrame(
        [
            {"account_id": x, "created_day": 0.0, "kyc_tier": 0} for x in ("a", "b", "c", "d")
        ]
    )
    feats, graph = build_features(edges, accounts, snapshot_end_day=15.0)
    # log1p(2) for every node in two components of size 2
    assert np.allclose(feats["component_size_log"].to_numpy(), np.log1p(2))
    p = pagerank(graph["adj_dir"])
    assert abs(p.sum() - 1.0) < 1e-9
    assert np.all(p > 0)
