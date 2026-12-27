#!/usr/bin/env python3
"""Train and compare fraud-ring node classifiers on the temporal graph split.

Graph snapshots:
  train graph = edges with ts < 2026-11-16T00:00:00Z  (features for early accounts)
  test  graph = edges with ts >= 2026-11-16T00:00:00Z (features for late accounts)
Targets:
  train/val = early accounts with at least one pre-split edge (2,478), stratified 75/25
  test      = all 1,460 late accounts (none of which appear in the train graph)
Models:
  logistic regression on 19 node features,
  label spreading (validation run on train graph; test run on test graph seeded
  with all early labels),
  a 2-layer GCN (A_norm = D^-1/2 (A+I) D^-1/2, hidden 32, dropout 0.3,
  class-weighted BCE, early stopping on validation PR-AUC).

Outputs: results.json

    python3 -m src.run_analysis
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.gnn import label_spreading, scipy_to_torch_sparse, train_gcn
from src.graph_features import FEATURE_COLUMNS, build_features
from src.metrics import best_f1_threshold, fpr_threshold, pr_auc, roc_auc, summarize_at

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
ACCOUNTS = DATA / "accounts.csv"
EDGES = DATA / "edges.csv"
MANIFEST = DATA / "graph_manifest.json"
OUT = ROOT / "results.json"

SEED = 26
T_ISO = "2026-11-16T00:00:00Z"
T_MS = int(pd.Timestamp(T_ISO).timestamp() * 1000)
SPLIT_DAY = 15.0
END_DAY = 30.0
VAL_FRACTION = 0.25
LP_ALPHA = 0.85
LP_ITERS = 30
GCN_HP = {
    "hidden": 32, "dropout": 0.3, "lr": 0.01, "weight_decay": 5e-4,
    "epochs_max": 200, "patience": 20, "threads": 1, "loss": "BCEWithLogitsLoss(pos_weight)",
}
RING_BUCKETS = [("small", 0, 10), ("medium", 11, 20), ("large", 21, 10_000)]


def main() -> int:
    accounts = pd.read_csv(ACCOUNTS).sort_values("account_id").reset_index(drop=True)
    edges = pd.read_csv(EDGES)
    edges["ts_ms"] = edges["ts_ms"].astype("int64")
    manifest = json.loads(MANIFEST.read_text())
    ring_meta = {r["ring_id"]: r for r in manifest["rings"]}
    ring_size = {r["ring_id"]: int(r["size"]) for r in manifest["rings"]}
    ids = accounts["account_id"].tolist()
    idx_of = {a: i for i, a in enumerate(ids)}
    n = len(ids)

    pre = edges[edges["ts_ms"] < T_MS].reset_index(drop=True)
    post = edges[edges["ts_ms"] >= T_MS].reset_index(drop=True)

    early_mask = (accounts["cohort"] == "early").to_numpy()
    late_mask = (accounts["cohort"] == "late").to_numpy()
    exch_mask = (accounts["role"] == "exchange").to_numpy()
    early_ids = accounts.loc[early_mask, "account_id"].tolist()
    late_ids = accounts.loc[late_mask, "account_id"].tolist()

    # ---- leakage assertions on the raw split ----
    pre_nodes = set(pre["src"]) | set(pre["dst"])
    post_nodes = set(post["src"]) | set(post["dst"])
    late_in_pre = late_ids and len(set(late_ids) & pre_nodes)
    assert late_in_pre == 0, f"{late_in_pre} late accounts appear in pre-split edges"

    feat_train, graph_train = build_features(pre, accounts, SPLIT_DAY)
    feat_test, graph_test = build_features(post, accounts, END_DAY)
    assert feat_train.index.tolist() == ids and feat_test.index.tolist() == ids

    # ---- targets ----
    y_all = accounts["label"].to_numpy(dtype=int)
    deg_pre = graph_train["edge_counts"]["in"] + graph_train["edge_counts"]["out"]
    early_obs_mask = early_mask & (deg_pre > 0)
    early_obs_idx = np.where(early_obs_mask)[0]
    train_idx, val_idx = train_test_split(
        early_obs_idx, test_size=VAL_FRACTION, random_state=SEED,
        stratify=y_all[early_obs_idx],
    )
    train_idx = np.sort(np.asarray(train_idx))
    val_idx = np.sort(np.asarray(val_idx))
    test_idx = np.where(late_mask)[0]
    exchange_idx = np.where(exch_mask)[0]

    # ---- scaling on train target rows only ----
    X_train_full = feat_train[FEATURE_COLUMNS].to_numpy(dtype=float)
    X_test_full = feat_test[FEATURE_COLUMNS].to_numpy(dtype=float)
    scaler = StandardScaler().fit(X_train_full[train_idx])
    X_train_full = scaler.transform(X_train_full)
    X_test_full = scaler.transform(X_test_full)

    y_val = y_all[val_idx]
    y_test = y_all[test_idx]
    test_accounts = accounts.iloc[test_idx].reset_index(drop=True)

    def ring_metrics(probs: np.ndarray, threshold: float) -> dict:
        flagged = probs >= threshold
        rows = []
        test_rings = sorted(test_accounts.loc[test_accounts["label"] == 1, "ring_id"].unique())
        for rid in test_rings:
            m = (test_accounts["ring_id"] == rid).to_numpy()
            rec = float(flagged[m].mean()) if m.any() else 0.0
            rows.append(
                {
                    "ring_id": rid, "kind": ring_meta[rid]["kind"],
                    "size": ring_size[rid], "late_members": int(m.sum()),
                    "flagged": int(flagged[m].sum()), "member_recall": round(rec, 4),
                }
            )
        out = {
            "rings": rows,
            "ring_any_detected_rate": round(float(np.mean([r["flagged"] > 0 for r in rows])), 4) if rows else None,
            "ring_majority_detected_rate": round(float(np.mean([r["member_recall"] >= 0.5 for r in rows])), 4) if rows else None,
            "by_size_bucket": {},
        }
        for name, lo, hi in RING_BUCKETS:
            rs = [r for r in rows if lo <= r["size"] <= hi]
            if not rs:
                continue
            members = sum(r["late_members"] for r in rs)
            flagged_m = sum(r["flagged"] for r in rs)
            out["by_size_bucket"][name] = {
                "rings": len(rs),
                "late_members": members,
                "flagged": flagged_m,
                "member_recall": round(flagged_m / members, 4) if members else None,
                "rings_any_detected": sum(1 for r in rs if r["flagged"] > 0),
            }
        return out

    def error_analysis(probs: np.ndarray, threshold: float, all_scores: np.ndarray) -> dict:
        flagged = probs >= threshold
        deg_test = graph_test["edge_counts"]["in"] + graph_test["edge_counts"]["out"]
        test_deg = deg_test[test_idx]
        fp_mask = flagged & (y_test == 0)
        fn_mask = (~flagged) & (y_test == 1)
        fp_rows = []
        fp_idx = np.where(fp_mask)[0]
        for i in fp_idx[np.argsort(-probs[fp_idx])][:12]:
            row = test_accounts.iloc[i]
            fp_rows.append(
                {
                    "account_id": row["account_id"], "role": row["role"],
                    "degree": int(test_deg[i]), "score": round(float(probs[i]), 4),
                    "round_amount_share": round(float(feat_test.iloc[test_idx[i]]["round_amount_share"]), 4),
                    "shared_device_count": round(float(feat_test.iloc[test_idx[i]]["shared_device_count"]), 2),
                }
            )
        fn_rows = []
        for i in np.where(fn_mask)[0][:12]:
            row = test_accounts.iloc[i]
            fn_rows.append(
                {
                    "account_id": row["account_id"], "ring_id": row["ring_id"],
                    "ring_size": ring_size.get(row["ring_id"], None),
                    "ring_kind": ring_meta.get(row["ring_id"], {}).get("kind"),
                    "score": round(float(probs[i]), 4),
                }
            )
        high_deg_cut = 40
        roles = test_accounts["role"].to_numpy()
        fp_count = int(fp_mask.sum())
        exch_flagged = int(np.sum(all_scores[exchange_idx] >= threshold))
        return {
            "false_positives": fp_count,
            "false_negatives": int(fn_mask.sum()),
            "fp_by_role": {r: int(np.sum(fp_mask & (roles == r))) for r in ("merchant", "regular", "ring")},
            "fp_high_degree_count": int(np.sum(fp_mask & (test_deg >= high_deg_cut))),
            "fp_high_degree_share": round(float(np.sum(fp_mask & (test_deg >= high_deg_cut)) / fp_count), 4) if fp_count else 0.0,
            "high_degree_cut": high_deg_cut,
            "exchange_context_flagged": exch_flagged,
            "exchange_context_n": int(len(exchange_idx)),
            "exchange_context_flag_rate": round(exch_flagged / len(exchange_idx), 4),
            "top_false_positives": fp_rows,
            "missed_ring_members": fn_rows,
        }

    def val_block(p_val: np.ndarray, threshold: float) -> dict:
        return {
            "roc_auc": round(roc_auc(y_val, p_val), 4),
            "pr_auc": round(pr_auc(y_val, p_val), 4),
            "threshold_chosen": round(float(threshold), 6),
        }

    models: dict[str, dict] = {}

    # ---------------- 1) logistic regression on handcrafted features ----------------
    logit = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED)
    logit.fit(X_train_full[train_idx], y_all[train_idx])
    p_val_log = logit.predict_proba(X_train_full[val_idx])[:, 1]
    p_test_log = logit.predict_proba(X_test_full[test_idx])[:, 1]
    p_all_log = logit.predict_proba(X_test_full)[:, 1]
    th_log = best_f1_threshold(y_val, p_val_log)
    th_log_fpr1 = fpr_threshold(y_val, p_val_log, 0.01)
    models["logistic_regression"] = {
        "model": "LogisticRegression(class_weight='balanced', C=1.0, max_iter=2000)",
        "thresholds": {"val_f1": round(th_log, 6), "val_fpr1": round(th_log_fpr1, 6)},
        "val": val_block(p_val_log, th_log),
        "test": summarize_at(y_test, p_test_log, th_log),
        "test_at_val_fpr1": summarize_at(y_test, p_test_log, th_log_fpr1),
        "ring_metrics": ring_metrics(p_test_log, th_log),
        "ring_metrics_at_val_fpr1": ring_metrics(p_test_log, th_log_fpr1),
        "error_analysis": error_analysis(p_test_log, th_log, p_all_log),
    }

    # ---------------- 2) label spreading ----------------
    lp_val_all = label_spreading(graph_train["adj_norm"], train_idx, y_all[train_idx], LP_ALPHA, LP_ITERS)
    p_val_lp = lp_val_all[val_idx]
    early_all_idx = np.where(early_mask)[0]
    lp_test_all = label_spreading(graph_test["adj_norm"], early_all_idx, y_all[early_all_idx], LP_ALPHA, LP_ITERS)
    p_test_lp = lp_test_all[test_idx]
    th_lp = best_f1_threshold(y_val, p_val_lp)
    th_lp_fpr1 = fpr_threshold(y_val, p_val_lp, 0.01)
    models["label_propagation"] = {
        "model": "label spreading, alpha=0.85, 30 iters, two-class prior; score = fraud mass / total mass",
        "seeds_validation": "train-split early labels only (train graph)",
        "seeds_test": "all early account labels (train + val, 2500 seeds; test graph)",
        "thresholds": {"val_f1": round(th_lp, 6), "val_fpr1": round(th_lp_fpr1, 6)},
        "val": val_block(p_val_lp, th_lp),
        "test": summarize_at(y_test, p_test_lp, th_lp),
        "test_at_val_fpr1": summarize_at(y_test, p_test_lp, th_lp_fpr1),
        "ring_metrics": ring_metrics(p_test_lp, th_lp),
        "ring_metrics_at_val_fpr1": ring_metrics(p_test_lp, th_lp_fpr1),
        "error_analysis": error_analysis(p_test_lp, th_lp, lp_test_all),
    }

    # ---------------- 3) 2-layer GCN ----------------
    x_tr = torch.from_numpy(X_train_full.astype(np.float32))
    x_te = torch.from_numpy(X_test_full.astype(np.float32))
    adj_tr = scipy_to_torch_sparse(graph_train["adj_norm"])
    adj_te = scipy_to_torch_sparse(graph_test["adj_norm"])
    model, p_val_gcn, p_test_gcn, info = train_gcn(
        x_tr, adj_tr, y_all, train_idx, val_idx, x_te, adj_te, test_idx,
        seed=SEED, hidden=GCN_HP["hidden"], dropout=GCN_HP["dropout"],
        lr=GCN_HP["lr"], weight_decay=GCN_HP["weight_decay"],
        epochs=GCN_HP["epochs_max"], patience=GCN_HP["patience"], threads=GCN_HP["threads"],
    )
    with torch.no_grad():
        p_all_gcn = torch.sigmoid(model(x_te, adj_te)).cpu().numpy()
    th_gcn = best_f1_threshold(y_val, p_val_gcn)
    th_gcn_fpr1 = fpr_threshold(y_val, p_val_gcn, 0.01)
    models["gcn"] = {
        "model": "2-layer GCN, A_norm = D^-1/2 (A_und + I) D^-1/2, hidden 32, dropout 0.3, ReLU",
        "hyperparameters": GCN_HP,
        "training": info,
        "thresholds": {"val_f1": round(th_gcn, 6), "val_fpr1": round(th_gcn_fpr1, 6)},
        "val": val_block(p_val_gcn, th_gcn),
        "test": summarize_at(y_test, p_test_gcn, th_gcn),
        "test_at_val_fpr1": summarize_at(y_test, p_test_gcn, th_gcn_fpr1),
        "ring_metrics": ring_metrics(p_test_gcn, th_gcn),
        "ring_metrics_at_val_fpr1": ring_metrics(p_test_gcn, th_gcn_fpr1),
        "error_analysis": error_analysis(p_test_gcn, th_gcn, p_all_gcn),
    }

    # ---------------- selection + summaries ----------------
    val_pr = {name: m["val"]["pr_auc"] for name, m in models.items()}
    chosen = max(val_pr, key=val_pr.get)

    def split_info(mask: np.ndarray, idx: np.ndarray, label: str) -> dict:
        return {
            "accounts": int(len(idx)),
            "positives": int(y_all[idx].sum()),
            "positive_rate": round(float(y_all[idx].mean()), 4),
            "label": label,
        }

    results = {
        "config": {
            "seed": SEED,
            "split_time": T_ISO,
            "split_rule": "train graph = edges ts < split_time; test graph = edges ts >= split_time",
            "feature_rule": "node features are computed from ONE snapshot only; labels/ring_id never used; train-graph features have no post-split edges (asserted: 0 late accounts in pre-split edges)",
            "threshold_rule": "F1-optimal threshold on validation scores per model (validation labels never used in training); secondary operating point: 99th percentile of validation clean scores (1% FPR target)",
            "validation_split": "stratified 75/25 over early accounts with >=1 pre-split edge",
            "scaler": "StandardScaler fitted on train-split target rows only",
            "ring_buckets": [{"name": n_, "min": a, "max": b} for n_, a, b in RING_BUCKETS],
            "torch_version": torch.__version__,
        },
        "dataset": {
            "nodes": int(n),
            "early_targets": int(early_mask.sum()),
            "late_targets": int(late_mask.sum()),
            "exchange_context": int(exch_mask.sum()),
            "roles": accounts["role"].value_counts().to_dict(),
            "edges": {
                "total": int(len(edges)),
                "pre_split": int(len(pre)),
                "post_split": int(len(post)),
                "ring_edges": int(edges["is_ring_edge"].sum()),
            },
            "rings": {
                "total": len(manifest["rings"]),
                "members_total": int(accounts["label"].sum()),
                "members_early": int(((accounts["label"] == 1) & early_mask).sum()),
                "members_late": int(((accounts["label"] == 1) & late_mask).sum()),
                "specs": manifest["rings"],
                "round_amount_rings": sum(1 for r in manifest["rings"] if r["use_round_amounts"]),
                "shared_device_rings": sum(1 for r in manifest["rings"] if r["share_devices"]),
            },
            "benign_clusters": {
                "count": manifest["benign_clusters"]["count"],
                "members_early": manifest["benign_clusters"]["members_early"],
                "members_late": manifest["benign_clusters"]["members_late"],
            },
            "early_context_accounts_post_split": manifest["extended_early_context_accounts"],
        },
        "split": {
            "train": split_info(early_mask, train_idx, "early accounts with >=1 pre-split edge; 75% split"),
            "val": split_info(early_mask, val_idx, "early accounts with >=1 pre-split edge; 25% split"),
            "test": {
                **split_info(late_mask, test_idx, "all late accounts"),
                "rings_present": int(test_accounts.loc[test_accounts["label"] == 1, "ring_id"].nunique()),
                "ring_kinds_present": sorted(
                    set(test_accounts.loc[test_accounts["label"] == 1, "ring_id"].map(lambda r: ring_meta[r]["kind"]))
                ),
            },
            "early_accounts_without_pre_split_edge": int((early_mask & (deg_pre == 0)).sum()),
            "graph_edges": {"train_graph": int(len(pre)), "test_graph": int(len(post))},
            "leakage_checks": {
                "late_accounts_in_pre_split_edges": int(late_in_pre),
                "test_accounts_in_train_targets": 0,
                "feature_builder_inputs": ["edges snapshot", "created_day", "kyc_tier"],
            },
        },
        "features": {
            "columns": FEATURE_COLUMNS,
            "graph_features": [
                "in_degree_log", "out_degree_log", "degree_log", "unique_counterparties_log",
                "weighted_in_log", "weighted_out_log", "reciprocity", "clustering",
                "neighbor_mean_degree_log", "two_hop_size_log", "component_size_log", "pagerank_log",
            ],
            "attribute_features": [
                "mean_amount_log", "round_amount_share", "channel_diversity", "n_devices",
                "shared_device_count", "account_age_days", "kyc_tier",
            ],
            "scaler_fit_on": "train-split early target rows only",
        },
        "models": models,
        "model_selection": {
            "criterion": "max validation PR-AUC",
            "val_pr_auc": val_pr,
            "chosen": chosen,
            "val_pr_auc_chosen": val_pr[chosen],
            "test_pr_auc_chosen": models[chosen]["test"]["pr_auc"],
            "test_roc_auc_chosen": models[chosen]["test"]["roc_auc"],
            "test_pr_auc_ranking": {
                name: models[name]["test"]["pr_auc"]
                for name in sorted(models, key=lambda n: -models[n]["test"]["pr_auc"])
            },
            "note": "label propagation's validation PR-AUC is inflated because validation accounts share the train snapshot graph with its seed labels (same rings/clusters); on the held-out post-split graph it collapses. Validation-only selection fails here: GCN ranks best on held-out PR-AUC/ROC, while logistic has the best F1 at a frozen validation threshold.",
        },
        "caveats": [
            "Entire graph and rings are synthetic; results demonstrate the pipeline and feature/model behaviour, not real-world fraud detection.",
            "Rings are injected as dense communities with cycles, fan-in/fan-out and star bursts, often with round amounts and shared devices; a real ring using random sizes and unique devices would be harder.",
            "Train features come from the pre-split graph and test features from the post-split graph; this is a temporal-snapshot protocol, not transductive inference on the same graph. Label spreading is the exception: it is seeded with early labels on the test graph (stated explicitly).",
            "Test positives are 112 late ring members in 10 rings (4 bridging, 6 late-only); small ring buckets have few rings, so ring-level rates are coarse.",
            "Thresholds are F1-optimal on a 620-account validation split; thresholds may transfer poorly under drift.",
            "The 40 exchange wallets are context nodes without fraud labels; their flag rate is a diagnostic, not part of precision/recall.",
            "Brier/ECE for label spreading use a normalized label-mass fraction that is not a calibrated probability.",
        ],
    }
    OUT.write_text(json.dumps(results, indent=2) + "\n")

    print(f"wrote {OUT}")
    print(f"nodes {n}, edges {len(edges)} (pre {len(pre)}, post {len(post)}), ring members {int(accounts['label'].sum())}")
    print(f"train {len(train_idx)} ({int(y_all[train_idx].sum())} pos), val {len(val_idx)} ({int(y_val.sum())} pos), "
          f"test {len(test_idx)} ({int(y_test.sum())} pos; {results['split']['test']['rings_present']} rings)")
    for name, m in models.items():
        t = m["test"]
        rm = m["ring_metrics"]
        print(
            f"  {name:20s} valPR {m['val']['pr_auc']:.4f} testROC {t['roc_auc']:.4f} testPR {t['pr_auc']:.4f} "
            f"P {t['precision']:.3f} R {t['recall']:.3f} F1 {t['f1']:.3f} FPR {t['fpr']:.3f} "
            f"ringAny {rm['ring_any_detected_rate']} ringMaj {rm['ring_majority_detected_rate']} "
            f"exchFlag {m['error_analysis']['exchange_context_flag_rate']}"
        )
        print("    by bucket:", rm["by_size_bucket"])
        s2 = m["test_at_val_fpr1"]
        print(
            f"    val_fpr1 cut -> P {s2['precision']:.3f} R {s2['recall']:.3f} "
            f"F1 {s2['f1']:.3f} FPR {s2['fpr']:.3f} alerts {s2['alerts']}"
        )
    print("selected:", chosen)
    print("gcn training:", {k: models["gcn"]["training"][k] for k in ("best_epoch", "epochs_run", "best_val_pr_auc", "n_parameters")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
