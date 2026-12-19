"""Reproduce the backtest, retention-queue evaluation and reliability checks."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from cohorts import simulate
from models import backtest
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def capture(y, p):
    """Fraction of churners reached as the queue grows from 0 to N."""
    ranked = y[np.argsort(-p, kind="stable")]
    return np.r_[0.0, ranked.cumsum() / y.sum()]


def score(y, p):
    if np.unique(y).size != 2:
        raise ValueError("Both classes are required for evaluation")
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "average_precision": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "recall_at_10pct": float(capture(y, p)[len(y) // 10]),
    }


def bootstrap_ap(y, predictions, seed, repeats=1000):
    """Paired bootstrap on test subscribers, conditional on fitted models."""
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(repeats):
        i = rng.integers(len(y), size=len(y))
        if np.unique(y[i]).size < 2:
            continue
        ap = [average_precision_score(y[i], predictions[key][i]) for key in ("Stack", "Logistic")]
        values.append(ap[0] - ap[1])
    return np.quantile(values, [0.025, 0.975]).tolist()


def plot(y, predictions, path):
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
    fig.suptitle(
        "Churn prediction   /   held-out cohort · synthetic data",
        fontsize=15,
        fontweight="bold",
        color="#163452",
    )
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.plot([0, 1], [0, 1], "--", color="#a6b0bd", lw=1.2)
        ax.grid(axis="y", alpha=0.15)
    for (name, p), c in zip(predictions.items(), ["#174d87", "#d06b22", "#008675"]):
        left.plot(np.linspace(0, 1, len(y) + 1), capture(y, p), color=c, label=name)
        bins = np.array_split(np.argsort(p), 8)
        right.plot(
            [p[b].mean() for b in bins],
            [y[b].mean() for b in bins],
            "o-",
            color=c,
            markersize=4,
            lw=1.6,
        )
    left.axvline(0.10, color="#6a7987", alpha=0.6, linestyle=":", lw=1.5)
    left.text(0.115, 0.88, "10% capacity", color="#526579", fontsize=9)
    left.set(
        title="Who gets reached first?",
        xlabel="Fraction contacted",
        ylabel="Fraction of churners reached",
        xlim=(0, 1),
        ylim=(0, 1.02),
    )
    left.legend(loc="lower right", frameon=False)
    right.set(
        title="Do predicted risks match outcomes?",
        xlabel="Mean predicted risk",
        ylabel="Observed churn rate",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    fig.savefig(path, dpi=145)
    plt.close(fig)


def run(seed, output):
    torch.set_num_threads(1)
    panel = simulate(seed)
    idx, predictions, audit = backtest(panel, seed)
    y = panel.churn[idx]
    report = {
        "seed": seed,
        "synthetic": True,
        "folds": audit,
        "test_churners": int(y.sum()),
        "test_prevalence": float(y.mean()),
        "metrics": {key: score(y, p) for key, p in predictions.items()},
        "stack_minus_logistic_ap_95pct": bootstrap_ap(y, predictions, seed + 1),
    }
    output.mkdir(exist_ok=True, parents=True)
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    plot(y, predictions, output / "evaluation.png")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    print(json.dumps(run(args.seed, args.output), indent=2))
