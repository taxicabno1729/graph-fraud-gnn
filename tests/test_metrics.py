"""Metric maths: confusion counts, ranking, calibration, threshold helpers."""
import numpy as np

from src.metrics import (
    best_f1_threshold,
    brier_score,
    confusion_at,
    expected_calibration_error,
    fpr_threshold,
    pr_auc,
    reliability_curve,
    roc_auc,
    summarize_at,
)


def test_confusion_at_hand_computed():
    y = np.array([0, 0, 1, 1])
    s = np.array([0.1, 0.6, 0.7, 0.2])
    c = confusion_at(y, s, 0.5)
    assert (c["tp"], c["fp"], c["fn"], c["tn"]) == (1, 1, 1, 1)
    assert c["precision"] == 0.5 and c["recall"] == 0.5 and c["f1"] == 0.5
    assert c["fpr"] == 0.5 and c["tpr"] == 0.5
    assert c["alerts"] == 2 and c["alert_rate"] == 0.5


def test_confusion_threshold_is_inclusive():
    c = confusion_at(np.array([1, 0]), np.array([0.5, 0.4999]), 0.5)
    assert c["tp"] == 1 and c["fp"] == 0


def test_ranking_and_calibration_perfect():
    y = np.array([0, 0, 0, 1, 1])
    s = np.array([0.0, 0.0, 0.0, 1.0, 1.0])
    assert roc_auc(y, s) == 1.0
    assert pr_auc(y, s) == 1.0
    assert brier_score(y, s) == 0.0
    assert expected_calibration_error(y, s) == 0.0
    curve = reliability_curve(y, s)
    assert sum(r["n"] for r in curve) == 5


def test_brier_known_value():
    assert abs(brier_score(np.array([0, 1]), np.array([0.2, 0.8])) - 0.04) < 1e-12


def test_ece_penalises_overconfidence():
    y = np.array([0, 0, 0, 1])
    good = np.array([0.05, 0.1, 0.1, 0.9])
    bad = np.array([0.45, 0.45, 0.45, 0.45])
    assert expected_calibration_error(y, good) < expected_calibration_error(y, bad)


def test_best_f1_threshold_separable():
    y = np.array([0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.8, 0.9])
    assert best_f1_threshold(y, s) == 0.8


def test_best_f1_threshold_prefers_lower_cut_on_ties():
    # identical scores: every cut that splits the tie gives the same F1
    y = np.array([0, 1])
    s = np.array([0.5, 0.5])
    assert best_f1_threshold(y, s) == 0.5


def test_fpr_threshold_controls_clean_rate():
    clean = np.linspace(0.0, 0.99, 100)
    weird = np.linspace(0.995, 1.0, 20)
    s = np.concatenate([clean, weird])
    y = np.concatenate([np.zeros(100), np.ones(20)]).astype(int)
    for target in (0.01, 0.05, 0.10):
        th = fpr_threshold(y, s, target)
        c = confusion_at(y, s, th)
        assert abs(c["fpr"] - target) <= 0.02


def test_summarize_at_contains_all_fields():
    y = np.array([0, 1, 0, 1])
    s = np.array([0.1, 0.9, 0.4, 0.6])
    out = summarize_at(y, s, 0.5)
    for key in ("roc_auc", "pr_auc", "brier", "ece", "precision", "recall", "f1", "fpr", "tp", "fp", "fn", "tn"):
        assert key in out
    assert out["tp"] == 2 and out["fp"] == 0 and out["f1"] == 1.0
