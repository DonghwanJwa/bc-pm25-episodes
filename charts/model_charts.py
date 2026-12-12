"""Figures for the episode classifier.

A single two-panel figure: the ROC curve on the test set (left) and the
standardized logistic-regression coefficients (right). Reads the arrays the
model writes to model/results/eval_arrays.npz, so it needs no raw data.

Run: python3 model_charts.py
"""
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_curve, roc_auc_score
import matplotlib.pyplot as plt

import style

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
MODEL_RESULTS = PROJECT / "model" / "results"

LABELS = {
    "temp_c": "Temperature",
    "wspd_ms": "Wind speed",
    "rh_pct": "Humidity",
    "season_Spring": "Spring",
    "season_Summer": "Summer",
    "season_Fall": "Fall",
}


def main():
    style.apply_style()
    arr = np.load(MODEL_RESULTS / "eval_arrays.npz", allow_pickle=True)
    y, prob = arr["y_true"], arr["prob"]
    weights = arr["weights"]
    feat_cols = [str(c) for c in arr["feat_cols"]]
    auc = roc_auc_score(y.astype(int), prob)
    fpr, tpr, _ = roc_curve(y.astype(int), prob)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.5))

    # ROC
    ax1.plot(fpr, tpr, color=style.PRIMARY, linewidth=2.2,
             label=f"Classifier (AUC {auc:.2f})")
    ax1.plot([0, 1], [0, 1], color=style.MUTED, linewidth=1.0, linestyle="--",
             label="Chance")
    ax1.set_xlabel("False positive rate")
    ax1.set_ylabel("True positive rate")
    ax1.set_xlim(0, 1); ax1.set_ylim(0, 1)
    ax1.legend(loc="lower right", fontsize=9)
    ax1.set_title("ROC curve (test set)", fontsize=11, loc="left")
    style.despine(ax1)

    # coefficients
    names = [LABELS.get(c, c) for c in feat_cols]
    order = np.argsort(weights)
    w = weights[order]
    nm = [names[i] for i in order]
    colors = [style.PALETTE["vermillion"] if v < 0 else style.PALETTE["blue"] for v in w]
    ax2.barh(range(len(w)), w, color=colors)
    ax2.set_yticks(range(len(w))); ax2.set_yticklabels(nm, fontsize=9)
    ax2.axvline(0, color=style.MUTED, linewidth=0.9)
    ax2.set_xlabel("Standardized weight (log-odds)")
    ax2.set_title("What raises episode odds", fontsize=11, loc="left")
    style.despine(ax2, keep=("bottom",))

    style.fig_title(fig, "Episode classifier: performance and drivers",
                    "Logistic regression on weather and season. Positive weight raises episode odds.")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    paths = style.save_fig(fig, "model_performance")
    print("wrote", [str(p) for p in paths])


if __name__ == "__main__":
    main()
