"""GCN forward pass, deterministic training smoke test, label spreading."""
import numpy as np
import torch
from scipy import sparse

from src.gnn import GCN, label_spreading, scipy_to_torch_sparse, train_gcn
from src.graph_features import normalized_adjacency


def _norm_adj(n, pairs):
    rows = [p[0] for p in pairs]
    cols = [p[1] for p in pairs]
    a = sparse.coo_matrix((np.ones(len(pairs)), (rows, cols)), shape=(n, n)).tocsr()
    a_norm, _ = normalized_adjacency(a)
    return a_norm


def test_gcn_forward_shape_determinism():
    torch.manual_seed(0)
    x = torch.randn(6, 4)
    adj = torch.eye(6).to_sparse()
    model = GCN(4, hidden=8, dropout=0.3)
    model.eval()
    out1 = model(x, adj)
    out2 = model(x, adj)
    assert out1.shape == (6,)
    assert torch.isfinite(out1).all()
    torch.testing.assert_close(out1, out2)
    assert sum(p.numel() for p in model.parameters()) == 4 * 8 + 8 + 8 + 1


def test_gcn_respects_adjacency():
    # node 2 is disconnected: its logit must not depend on nodes 0/1 features
    torch.manual_seed(1)
    model = GCN(2, hidden=4, dropout=0.0)
    model.eval()
    adj = torch.eye(3).to_sparse()
    x1 = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]])
    x2 = x1.clone()
    x2[0] = torch.tensor([99.0, -99.0])
    out1 = model(x1, adj)
    out2 = model(x2, adj)
    torch.testing.assert_close(out1[1], out2[1])
    torch.testing.assert_close(out1[2], out2[2])


def test_label_spreading_bounds_and_direction():
    n = 5
    adj_norm = _norm_adj(n, [(0, 1), (1, 2), (2, 3), (3, 4)])
    scores = label_spreading(adj_norm, np.array([0, 4]), np.array([1, 0]), alpha=0.85, iters=30)
    assert scores.shape == (5,)
    assert np.all((scores >= 0.0) & (scores <= 1.0))
    assert scores[0] > 0.5 and scores[4] < 0.5
    # node 1 is closer to the fraud seed than node 3
    assert scores[1] > scores[3]


def test_label_spreading_isolated_node_scores_zero():
    adj_norm = _norm_adj(4, [(0, 1), (1, 2)])
    scores = label_spreading(adj_norm, np.array([0]), np.array([1]), alpha=0.85, iters=30)
    assert scores[3] == 0.0
    assert scores[1] > 0.0


def test_train_gcn_deterministic_smoke():
    rng = np.random.default_rng(0)
    n, n_cls = 40, 20
    x = rng.normal(size=(n, 4)).astype(np.float32)
    y = np.zeros(n, dtype=int)
    y[n_cls:] = 1
    x[y == 1, 0] += 1.5
    pairs = []
    for start in (0, n_cls):
        for i in range(n_cls):
            pairs.append((start + i, start + (i + 1) % n_cls))
            pairs.append((start + (i + 1) % n_cls, start + i))
    pairs.append((n_cls - 1, n_cls))
    pairs.append((n_cls, n_cls - 1))
    adj_norm = _norm_adj(n, pairs)
    x_t = torch.from_numpy(x)
    adj_t = scipy_to_torch_sparse(adj_norm)
    train_idx = np.array([0, 1, 2, 3, 4, 5, 20, 21, 22, 23, 24, 25])
    val_idx = np.array([6, 7, 8, 9, 26, 27, 28, 29])
    test_idx = np.array([10, 11, 30, 31])
    kwargs = dict(seed=26, hidden=8, dropout=0.2, epochs=12, patience=4)
    m1, v1, t1, info1 = train_gcn(x_t, adj_t, y, train_idx, val_idx, x_t, adj_t, test_idx, **kwargs)
    m2, v2, t2, info2 = train_gcn(x_t, adj_t, y, train_idx, val_idx, x_t, adj_t, test_idx, **kwargs)
    assert t1.shape == (len(test_idx),) and v1.shape == (len(val_idx),)
    assert np.allclose(t1, t2) and np.allclose(v1, v2)
    assert np.all((t1 >= 0.0) & (t1 <= 1.0))
    assert info1["n_parameters"] == 4 * 8 + 8 + 8 + 1
    assert info1["best_epoch"] >= 1
    assert info1["epochs_run"] <= 12
    assert len(info1["history"]) == info1["epochs_run"]
    assert abs(info1["pos_weight"] - 1.0) < 1e-9  # balanced train split
