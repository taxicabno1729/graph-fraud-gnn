"""results.json: schema, confusion counts, ring metrics, error analysis, headline checks."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _results():
    return json.loads((ROOT / "results.json").read_text())


def test_structure_and_dataset_counts():
    r = _results()
    assert set(r["models"]) == {"logistic_regression", "label_propagation", "gcn"}
    assert r["dataset"]["nodes"] == 4000
    assert r["dataset"]["early_targets"] == 2500
    assert r["dataset"]["late_targets"] == 1460
    assert r["dataset"]["exchange_context"] == 40
    assert r["dataset"]["rings"]["total"] == 17
    assert r["dataset"]["rings"]["members_late"] == 112
    assert r["dataset"]["benign_clusters"]["count"] == 34
    sp = r["split"]
    assert sp["test"]["accounts"] == 1460
    assert sp["test"]["positives"] == 112
    assert sp["test"]["rings_present"] == 10
    assert sp["train"]["positives"] + sp["val"]["positives"] == 160
    assert (
        sp["train"]["accounts"] + sp["val"]["accounts"] + sp["early_accounts_without_pre_split_edge"]
        == 2500
    )
    assert sp["leakage_checks"]["late_accounts_in_pre_split_edges"] == 0


def test_metric_consistency_for_every_model():
    r = _results()
    n_pos, n_neg = 112, 1348
    for name, m in r["models"].items():
        t = m["test"]
        for key in ("roc_auc", "pr_auc", "brier", "ece"):
            assert 0.0 <= t[key] <= 1.0, (name, key)
        assert t["tp"] + t["fn"] == n_pos, name
        assert t["fp"] + t["tn"] == n_neg, name
        assert abs(t["precision"] - t["tp"] / (t["tp"] + t["fp"])) < 1e-3
        assert abs(t["recall"] - t["tp"] / n_pos) < 1e-3
        assert abs(t["fpr"] - t["fp"] / n_neg) < 1e-3
        assert m["error_analysis"]["false_positives"] == t["fp"]
        assert m["error_analysis"]["false_negatives"] == t["fn"]
        assert m["error_analysis"]["fp_by_role"]["ring"] == 0
        assert m["error_analysis"]["exchange_context_n"] == 40
        assert "test_at_val_fpr1" in m
        # ring metrics
        rings = m["ring_metrics"]["rings"]
        assert len(rings) == 10
        assert sum(x["late_members"] for x in rings) == n_pos
        assert sum(x["flagged"] for x in rings) == t["tp"]
        buckets = m["ring_metrics"]["by_size_bucket"]
        assert set(buckets) == {"small", "medium", "large"}
        assert sum(b["late_members"] for b in buckets.values()) == n_pos
        assert sum(b["flagged"] for b in buckets.values()) == t["tp"]


def test_held_out_ranking_and_selection_caveat():
    r = _results()
    models = r["models"]
    val_pr = {n: m["val"]["pr_auc"] for n, m in models.items()}
    sel = r["model_selection"]
    assert sel["chosen"] == max(val_pr, key=val_pr.get)
    assert sel["val_pr_auc"] == val_pr
    assert sel["test_pr_auc_chosen"] == models[sel["chosen"]]["test"]["pr_auc"]
    ranking = sel["test_pr_auc_ranking"]
    assert list(ranking.values()) == sorted(ranking.values(), reverse=True)
    assert "label propagation" in sel["note"]
    # held-out ordering observed on the committed models
    assert ranking["gcn"] > ranking["logistic_regression"] > ranking["label_propagation"]
    assert models["gcn"]["test"]["roc_auc"] >= 0.99
    assert models["gcn"]["test"]["recall"] > 0.95
    assert models["gcn"]["test"]["pr_auc"] > 0.95
    assert models["logistic_regression"]["test"]["f1"] > models["label_propagation"]["test"]["f1"]


def test_gcn_details_and_error_analysis():
    r = _results()
    g = r["models"]["gcn"]
    tr = g["training"]
    assert tr["n_parameters"] == 673  # 19*32+32 + 32*1+1
    assert tr["best_epoch"] >= 1
    assert len(tr["history"]) == tr["epochs_run"]
    assert tr["pos_weight"] > 1.0  # class-weighted BCE
    ea = g["error_analysis"]
    assert ea["fp_high_degree_count"] <= ea["false_positives"]
    assert ea["fp_by_role"]["merchant"] >= 0
    assert g["test"]["fpr"] <= 0.15
    # every exchange wallet flagged by both inductive models at their val-F1 thresholds
    assert r["models"]["logistic_regression"]["error_analysis"]["exchange_context_flagged"] == 40
    assert g["error_analysis"]["exchange_context_flagged"] == 40
    # label spreading flags far fewer exchange wallets
    assert r["models"]["label_propagation"]["error_analysis"]["exchange_context_flagged"] < 10


def test_thresholds_and_caveats_present():
    r = _results()
    for m in r["models"].values():
        assert "val_f1" in m["thresholds"] and "val_fpr1" in m["thresholds"]
        assert 0.0 <= m["thresholds"]["val_f1"] <= 1.0
    assert len(r["caveats"]) >= 5
    assert "synthetic" in " ".join(r["caveats"]).lower()
