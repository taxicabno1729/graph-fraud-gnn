"""Graph models: a 2-layer GCN in plain PyTorch and a label-spreading baseline."""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import sparse
from sklearn.metrics import average_precision_score


def scipy_to_torch_sparse(mat: sparse.csr_matrix) -> torch.Tensor:
    coo = mat.tocoo()
    idx = torch.from_numpy(np.vstack([coo.row, coo.col]).astype(np.int64))
    vals = torch.from_numpy(coo.data.astype(np.float32))
    return torch.sparse_coo_tensor(idx, vals, size=coo.shape).coalesce()


class GCN(nn.Module):
    """Two-layer GCN: H1 = ReLU(A_norm X W1), logits = A_norm H1 W2."""

    def __init__(self, in_dim: int, hidden: int = 32, dropout: float = 0.3):
        super().__init__()
        self.lin1 = nn.Linear(in_dim, hidden)
        self.lin2 = nn.Linear(hidden, 1)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        h = torch.sparse.mm(adj, x)
        h = self.lin1(h)
        h = F.relu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = torch.sparse.mm(adj, h)
        return self.lin2(h).squeeze(-1)


def train_gcn(
    x_train: torch.Tensor,
    adj_train: torch.Tensor,
    y_all: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    x_test: torch.Tensor,
    adj_test: torch.Tensor,
    test_idx: np.ndarray,
    seed: int = 26,
    hidden: int = 32,
    dropout: float = 0.3,
    lr: float = 0.01,
    weight_decay: float = 5e-4,
    epochs: int = 200,
    patience: int = 20,
    threads: int = 1,
) -> tuple[GCN, np.ndarray, np.ndarray, dict]:
    """Full-batch training with class-weighted BCE, early stopping on val PR-AUC."""
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    model = GCN(x_train.shape[1], hidden=hidden, dropout=dropout)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    y_t = torch.from_numpy(np.asarray(y_all, dtype=np.float32))
    train_idx_t = torch.from_numpy(np.asarray(train_idx, dtype=np.int64))
    val_idx_t = torch.from_numpy(np.asarray(val_idx, dtype=np.int64))
    n_pos = float(y_all[train_idx].sum())
    n_neg = float(len(train_idx) - n_pos)
    pos_weight = torch.tensor([n_neg / max(n_pos, 1.0)], dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best_state = None
    best_pr = -1.0
    best_epoch = 0
    stale = 0
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        logits = model(x_train, adj_train)
        loss = loss_fn(logits[train_idx_t], y_t[train_idx_t])
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            logits_eval = model(x_train, adj_train)
            val_p = torch.sigmoid(logits_eval[val_idx_t]).cpu().numpy()
        val_pr = float(average_precision_score(y_all[val_idx], val_p))
        history.append(
            {"epoch": epoch, "train_loss": round(float(loss.detach()), 4), "val_pr_auc": round(val_pr, 4)}
        )
        if val_pr > best_pr + 1e-6:
            best_pr = val_pr
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_prob = torch.sigmoid(model(x_train, adj_train)[val_idx_t]).cpu().numpy()
        test_idx_t = torch.from_numpy(np.asarray(test_idx, dtype=np.int64))
        test_prob = torch.sigmoid(model(x_test, adj_test)[test_idx_t]).cpu().numpy()
    info = {
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "best_val_pr_auc": round(best_pr, 4),
        "n_parameters": int(sum(p.numel() for p in model.parameters())),
        "pos_weight": round(float(pos_weight), 4),
        "history": history,
    }
    return model, val_prob, test_prob, info


def label_spreading(
    adj_norm: sparse.csr_matrix,
    known_idx: np.ndarray,
    known_y: np.ndarray,
    alpha: float = 0.85,
    iters: int = 30,
) -> np.ndarray:
    """Label spreading with a two-class prior; returns a fraud score in [0, 1].

    F <- alpha * S F + (1 - alpha) Y, where Y is one-hot for known labels and
    zero elsewhere; score = F[:, 1] / (F[:, 0] + F[:, 1]). Unlabeled nodes with
    no label mass (isolated) score 0.
    """
    n = adj_norm.shape[0]
    y = np.asarray(known_y, dtype=int)
    Y = np.zeros((n, 2), dtype=np.float64)
    for i, yi in zip(known_idx, y):
        Y[int(i), 1 if int(yi) == 1 else 0] = 1.0
    spread = Y.copy()
    for _ in range(iters):
        spread = alpha * (adj_norm @ spread) + (1.0 - alpha) * Y
    tot = spread.sum(axis=1)
    score = np.where(tot > 0, spread[:, 1] / np.maximum(tot, 1e-12), 0.0)
    return score.astype(float)
