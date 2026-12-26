"""Train two fraud classifiers and evaluate them on a chronological transaction replay."""

import argparse
import csv
import json
import math
from collections import defaultdict, deque
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, precision_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent
WINDOW = timedelta(minutes=10)
TARGET_PRECISION = 0.35
FEATURE_NAMES = ("Log amount", "City mismatch", "New device", "10-minute velocity")


def load_transactions(path):
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        row["timestamp"] = datetime.fromisoformat(row["timestamp"])
    rows.sort(key=lambda row: (row["timestamp"], row["transaction_id"]))
    return rows


def payment_features(row, velocity):
    return [
        math.log1p(float(row["amount_usd"])),
        int(row["home_city"] != row["merchant_city"]),
        int(row["new_device"]),
        velocity,
    ]


def transaction_features(rows, window=WINDOW):
    """Yield features using only transactions already seen in the replay."""
    recent = defaultdict(deque)
    for row in rows:
        timestamp = row["timestamp"]
        history = recent[row["account_id"]]
        while history and history[0] <= timestamp - window:
            history.popleft()
        yield payment_features(row, len(history))
        history.append(timestamp)


def select_threshold(labels, scores, target=TARGET_PRECISION):
    """Maximize validation recall while meeting the review precision target."""
    candidates = []
    for threshold in np.unique(scores):
        alerts = scores >= threshold
        true_positives = int(labels[alerts].sum())
        precision = true_positives / int(alerts.sum())
        if precision >= target:
            candidates.append((true_positives, precision, float(threshold)))
    return max(candidates)[2] if candidates else None


def evaluate(path, output, *, depth=4, leaf=30, target=TARGET_PRECISION, minutes=10):
    rows = load_transactions(path)
    features = np.asarray(list(transaction_features(rows, timedelta(minutes=minutes))))
    labels = np.asarray([int(row["is_fraud"]) for row in rows])
    train_end = len(rows) * 6 // 10
    validation_end = len(rows) * 8 // 10
    train = slice(0, train_end)
    validation = slice(train_end, validation_end)
    test = slice(validation_end, None)
    if any(set(labels[split]) != {0, 1} for split in (train, validation, test)):
        raise ValueError("Each chronological split needs both fraud and legitimate rows.")

    models = {
        "logistic_regression": make_pipeline(
            StandardScaler(), LogisticRegression(class_weight="balanced", random_state=42)
        ),
        "decision_tree": DecisionTreeClassifier(
            criterion="gini", max_depth=depth, min_samples_leaf=leaf,
            class_weight="balanced", random_state=42,
        ),
    }
    output.mkdir(parents=True, exist_ok=True)
    results = {}
    for name, model in models.items():
        results[name] = evaluate_model(
            model, features, labels, train, validation, test, rows, output, name, target, minutes
        )
    return results


def evaluate_model(model, features, labels, train, validation, test, rows, output, name, target, minutes):
    model.fit(features[train], labels[train])
    validation_scores = model.predict_proba(features[validation])[:, 1]
    threshold = select_threshold(labels[validation], validation_scores, target)
    scores = model.predict_proba(features[test])[:, 1]
    if threshold is None:
        alerts = np.zeros(len(scores), dtype=bool)
        validation_alerts = np.zeros(len(validation_scores), dtype=bool)
    else:
        alerts = scores >= threshold
        validation_alerts = validation_scores >= threshold
    importance = permutation_importance(
        model, features[test], labels[test], scoring="average_precision",
        n_repeats=30, random_state=42,
    )
    tn, fp, fn, tp = confusion_matrix(labels[test], alerts, labels=[0, 1]).ravel()

    results = {
        "split_rows": {"train": train.stop, "validation": validation.stop - validation.start, "test": len(scores)},
        "validation_precision_target": target,
        "threshold": threshold,
        "validation_fraud": int(labels[validation].sum()),
        "validation_alerts": int(validation_alerts.sum()),
        "validation_true_positives": int(labels[validation][validation_alerts].sum()),
        "validation_precision": (
            float(precision_score(labels[validation], validation_alerts))
            if validation_alerts.any() else None
        ),
        "feature_importance_ap_drop": {
            feature: {"mean": float(mean), "std": float(std)}
            for feature, mean, std in zip(
                (*FEATURE_NAMES[:-1], f"{minutes}-minute velocity"), importance.importances_mean, importance.importances_std
            )
        },
        "test": {
            "fraud_count": int(labels[test].sum()),
            "fraud_prevalence": float(labels[test].mean()),
            "average_precision": float(average_precision_score(labels[test], scores)),
            "precision": float(precision_score(labels[test], alerts, zero_division=0)),
            "recall": float(recall_score(labels[test], alerts)),
            "alert_rate": float(alerts.mean()),
            "true_negatives": int(tn),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "true_positives": int(tp),
        },
    }
    prefix = "" if name == "logistic_regression" else "decision_tree_"
    (output / f"{prefix}metrics.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    with (output / f"{prefix}predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["transaction_id", "timestamp", "risk_score", "alert", "is_fraud"])
        for row, score, alert in zip(rows[test], scores, alerts):
            writer.writerow([
                row["transaction_id"], row["timestamp"].isoformat(), repr(float(score)),
                int(alert), row["is_fraud"],
            ])
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data" / "sample_transactions.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    print(json.dumps(evaluate(args.input, args.output), indent=2))
