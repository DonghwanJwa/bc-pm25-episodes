"""Episode classifier: predict an episode day from weather and season.

Logistic regression (PyTorch). Target is is_episode (national 27 ug/m3), features
are the daily weather means and the season. Reads
cleaning/output/daily_weather_episode_2015_2024.csv.gz and writes the metrics
summary and eval arrays to results/.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
DATA = PROJECT / "cleaning" / "output" / "daily_weather_episode_2015_2024.csv.gz"
RESULTS = HERE / "results"

SEED = 42
TEST_FRAC = 0.20
EPOCHS = 400
LR = 0.05
WEATHER = ["temp_c", "wspd_ms", "rh_pct"]
SEASONS = ["Spring", "Summer", "Fall"]  # Winter is the reference level


def load_features():
    df = pd.read_csv(DATA, dtype={"EMS_ID": str})
    df = df.dropna(subset=WEATHER).reset_index(drop=True)  # keep complete weather rows
    # one-hot season (Winter = reference)
    for s in SEASONS:
        df[f"season_{s}"] = (df["season"] == s).astype("float64")
    feat_cols = WEATHER + [f"season_{s}" for s in SEASONS]
    X = df[feat_cols].to_numpy(dtype="float64")
    y = df["is_episode"].to_numpy(dtype="float64")
    return X, y, feat_cols, len(df)


def stratified_split(y, test_frac, seed):
    rng = np.random.default_rng(seed)
    idx_test, idx_train = [], []
    for cls in (0.0, 1.0):
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        cut = int(round(len(idx) * test_frac))
        idx_test.append(idx[:cut])
        idx_train.append(idx[cut:])
    return np.concatenate(idx_train), np.concatenate(idx_test)


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    X, y, feat_cols, n = load_features()
    n_weather = len(WEATHER)

    tr, te = stratified_split(y, TEST_FRAC, SEED)
    Xtr, Xte, ytr, yte = X[tr], X[te], y[tr], y[te]

    # standardize weather on train stats
    mu = Xtr[:, :n_weather].mean(axis=0)
    sd = Xtr[:, :n_weather].std(axis=0)
    sd[sd == 0] = 1.0
    Xtr = Xtr.copy(); Xte = Xte.copy()
    Xtr[:, :n_weather] = (Xtr[:, :n_weather] - mu) / sd
    Xte[:, :n_weather] = (Xte[:, :n_weather] - mu) / sd

    Xtr_t = torch.tensor(Xtr, dtype=torch.float32)
    ytr_t = torch.tensor(ytr, dtype=torch.float32).unsqueeze(1)
    Xte_t = torch.tensor(Xte, dtype=torch.float32)

    model = nn.Linear(X.shape[1], 1)  # logistic regression
    # weight the rare episode class
    n_pos = float((ytr == 1).sum()); n_neg = float((ytr == 0).sum())
    pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.Adam(model.parameters(), lr=LR)

    for _ in range(EPOCHS):
        opt.zero_grad()
        logits = model(Xtr_t)
        loss = loss_fn(logits, ytr_t)
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        prob = torch.sigmoid(model(Xte_t)).numpy().ravel()
    pred = (prob >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(yte.astype(int), pred).ravel()
    acc = (tp + tn) / len(yte)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    auc = roc_auc_score(yte.astype(int), prob)

    weights = model.weight.detach().numpy().ravel()
    bias = float(model.bias.detach().numpy().ravel()[0])
    coef = {c: float(w) for c, w in zip(feat_cols, weights)}

    summary = {
        "model": "logistic regression (PyTorch, single linear layer)",
        "task": "binary classification of episode day (national 27 ug/m3)",
        "features": feat_cols,
        "n_rows_complete_cases": n,
        "n_train": int(len(tr)),
        "n_test": int(len(te)),
        "episode_rate_overall": round(float(y.mean()), 4),
        "test_positives": int(tp + fn),
        "epochs": EPOCHS,
        "learning_rate": LR,
        "pos_weight": round(float(pos_weight.item()), 2),
        "metrics": {
            "accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "roc_auc": round(float(auc), 4),
        },
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "coefficients_standardized": coef,
        "bias": round(bias, 4),
    }

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "model_summary.json").write_text(json.dumps(summary, indent=2))

    md = [
        "# Episode classifier (logistic regression, PyTorch)",
        "",
        f"- Complete-case station-days: {n:,} (train {len(tr):,} / test {len(te):,})",
        f"- Episode rate (overall): {y.mean()*100:.2f}%",
        "",
        "## Test-set metrics",
        "| Metric | Value |",
        "|---|---|",
        f"| Accuracy | {acc:.3f} |",
        f"| Precision | {prec:.3f} |",
        f"| Recall | {rec:.3f} |",
        f"| F1 | {f1:.3f} |",
        f"| ROC-AUC | {auc:.3f} |",
        "",
        "## Confusion matrix (test, threshold 0.5)",
        "| | pred ordinary | pred episode |",
        "|---|---|---|",
        f"| actual ordinary | {tn:,} | {fp:,} |",
        f"| actual episode | {fn:,} | {tp:,} |",
        "",
        "## Standardized coefficients",
        "| Feature | Weight |",
        "|---|---|",
    ]
    for c, w in coef.items():
        md.append(f"| {c} | {w:+.3f} |")
    md.append(f"| (bias) | {bias:+.3f} |")
    (RESULTS / "model_summary.md").write_text("\n".join(md) + "\n")

    # arrays for the figure script
    np.savez(RESULTS / "eval_arrays.npz", y_true=yte, prob=prob,
             weights=weights, feat_cols=np.array(feat_cols))

    print(json.dumps(summary["metrics"], indent=2))
    print("confusion", summary["confusion_matrix"])
    print("coef", {k: round(v, 3) for k, v in coef.items()})


if __name__ == "__main__":
    main()
