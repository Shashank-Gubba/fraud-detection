"""Generate README charts from the two models' saved test outputs."""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import precision_recall_curve

ROOT = Path(__file__).resolve().parent
MODELS = (
    ("Logistic regression", "", "#175cd3"),
    ("Decision tree", "decision_tree_", "#a34409"),
)


def main():
    docs = ROOT / "docs"
    docs.mkdir(exist_ok=True)
    plt.rcParams.update({
        "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
        "axes.titleweight": "bold",
    })
    pr_fig, pr = plt.subplots(figsize=(7.4, 4.7), layout="constrained")
    review_fig, review = plt.subplots(figsize=(7.4, 3.4), layout="constrained")
    imp_fig, imp = plt.subplots(figsize=(7.4, 4.3), layout="constrained")

    for index, (name, prefix, color) in enumerate(MODELS):
        data = json.loads((ROOT / "results" / f"{prefix}metrics.json").read_text())
        with (ROOT / "results" / f"{prefix}predictions.csv").open(newline="") as file:
            rows = list(csv.DictReader(file))
        test = data["test"]
        precision, recall, _ = precision_recall_curve(
            [int(row["is_fraud"]) for row in rows], [float(row["risk_score"]) for row in rows]
        )
        pr.step(recall, precision, where="post", color=color,
                label=f'{name} · AP {test["average_precision"]:.3f}')
        if data["threshold"] is not None:
            pr.scatter(test["recall"], test["precision"], color=color, edgecolor="white", zorder=5)

        caught, false_alerts = test["true_positives"], test["false_positives"]
        review.barh(index, caught, color="#175cd3", height=.48,
                    label="Fraud caught" if index == 0 else None)
        review.barh(index, false_alerts, left=caught, color="#d2dce9", height=.48,
                    label="Legitimate flagged" if index == 0 else None)
        review.text(caught / 2, index, str(caught), ha="center", va="center", color="white")
        review.text(caught + false_alerts / 2, index, str(false_alerts), ha="center", va="center")

        importance = data["feature_importance_ap_drop"]
        positions = np.arange(len(importance))
        imp.barh(
            positions + (index - .5) * .36, [v["mean"] for v in importance.values()],
            xerr=[v["std"] for v in importance.values()], capsize=3,
            height=.32, color=color, label=name,
        )

    pr.axhline(test["fraud_prevalence"], ls="--", color="#64748b", label="Fraud prevalence")
    pr.set(title="Fraud ranking across thresholds", xlabel="Recall", ylabel="Precision",
           xlim=(0, 1.02), ylim=(0, 1.03))
    pr.xaxis.set_major_formatter(PercentFormatter(1))
    pr.yaxis.set_major_formatter(PercentFormatter(1))
    pr.legend(loc="upper right")

    review.set_yticks([0, 1], [model[0] for model in MODELS])
    review.invert_yaxis()
    review.set(title="Review queue at each model’s selected cutoff", xlabel="Transactions flagged")
    review.legend(loc="upper center", bbox_to_anchor=(.5, -.24), ncol=2)

    imp.set_yticks(positions, list(importance))
    imp.invert_yaxis()
    imp.set(title="Feature importance on held-out transactions",
            xlabel="Average precision lost after shuffling one feature")
    imp.legend(loc="upper center", bbox_to_anchor=(.5, -.19), ncol=2)

    for fig, filename in (
        (pr_fig, "precision-recall.png"), (review_fig, "triage-outcomes.png"),
        (imp_fig, "feature-importance.png"),
    ):
        fig.savefig(docs / filename, dpi=160)
        plt.close(fig)


if __name__ == "__main__":
    main()
