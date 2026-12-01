"""Classification reports that keep discrimination and calibration apart (ECON 5200 Lab 17).

A model can rank well and still give probabilities that are miscalibrated, which matters to any rule
that compares a probability with a threshold. So the two are measured by separate functions.
"""
import numpy as np
import pandas as pd
from sklearn import metrics


def discrimination(y_true, y_prob) -> dict:
    """How well the probabilities rank: AUC and average precision. Order-keeping changes leave both."""
    return {"auc": metrics.roc_auc_score(y_true, y_prob),
            "avg_precision": metrics.average_precision_score(y_true, y_prob)}


def calibration(y_true, y_prob, n_bins: int = 10) -> dict:
    """Whether the probabilities are calibrated: Brier, mean predicted against observed, ECE."""
    return {"brier": metrics.brier_score_loss(y_true, y_prob),
            "mean_predicted": float(np.mean(y_prob)),
            "observed_rate": float(np.mean(y_true)),
            "ece": calibration_error(y_true, y_prob, n_bins)}


def cost_per_1000(y_true, y_prob, threshold: float, fn_cost: float = 8, fp_cost: float = 1) -> float:
    """Cost per 1,000 decisions of flagging every row with a probability of at least threshold."""
    flag = y_prob >= threshold
    missed = np.sum(~flag & (y_true == 1))
    false_alarms = np.sum(flag & (y_true == 0))
    return 1000 * (fn_cost * missed + fp_cost * false_alarms) / len(y_true)


def report(y_true, probs: dict, fn_cost: float = 8, fp_cost: float = 1) -> pd.DataFrame:
    """One row per set of probabilities: discrimination, calibration, and the cost at t = C_FP/(C_FP+C_FN)."""
    rule_t = fp_cost / (fp_cost + fn_cost)
    rows = {name: {**discrimination(y_true, p), **calibration(y_true, p),
                   "cost_at_rule": cost_per_1000(y_true, p, rule_t, fn_cost, fp_cost)}
            for name, p in probs.items()}
    return pd.DataFrame(rows).T


# Paste your calibration_error function from Write it yourself below this line, unchanged.
def calibration_error(y_true, y_prob, n_bins=10):
    bin_num = np.minimum(np.floor(y_prob * n_bins).astype(int), n_bins - 1)
    total = 0
    for b in range(n_bins):
        mask = bin_num == b
        if np.sum(mask) > 0:
            gap = abs(y_true[mask].mean() - y_prob[mask].mean())
            total = total + mask.mean() * gap
    return total
