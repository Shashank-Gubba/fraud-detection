"""Train the streaming classifier and export its inference parameters."""

import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import average_precision_score, precision_score, recall_score
from sklearn.preprocessing import StandardScaler

from fraud_detection import (
    FEATURE_NAMES, ROOT, load_transactions, select_threshold, transaction_features,
)
from streaming.score import FraudModel


def train(input_path, output):
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.keras.utils.set_random_seed(42)
    rows = load_transactions(input_path)
    features = np.asarray(list(transaction_features(rows)), dtype=np.float32)
    labels = np.asarray([int(row["is_fraud"]) for row in rows])
    train_end = len(rows) * 6 // 10
    val_end = len(rows) * 8 // 10
    train_labels, val_labels, test_labels = np.split(labels, [train_end, val_end])
    if any(set(part) != {0, 1} for part in (train_labels, val_labels, test_labels)):
        raise ValueError("Each chronological split needs both fraud and legitimate rows.")

    scaler = StandardScaler().fit(features[:train_end])
    scaled = scaler.transform(features)
    model = tf.keras.Sequential([
        tf.keras.Input(shape=(len(FEATURE_NAMES),)),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy")
    weights = len(train_labels) / (2 * np.bincount(train_labels))
    rng = np.random.default_rng(42)
    for _ in range(15):
        permutation = rng.permutation(train_end)
        for start in range(0, train_end, 128):
            batch = permutation[start:start + 128]
            model.train_on_batch(scaled[batch], labels[batch], sample_weight=weights[labels[batch]])

    hidden_kernel, hidden_bias, output_kernel, output_bias = model.get_weights()
    artifact = {
        "version": 1,
        "feature_names": list(FEATURE_NAMES),
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "hidden_kernel": hidden_kernel.tolist(),
        "hidden_bias": hidden_bias.tolist(),
        "output_kernel": output_kernel[:, 0].tolist(),
        "output_bias": float(output_bias[0]),
    }
    scorer = FraudModel(artifact)
    # Use the same inference code for threshold selection and streaming.
    scores = np.asarray([scorer.score(row) for row in features[train_end:]])
    np.testing.assert_allclose(scores, model(scaled[train_end:]).numpy()[:, 0], atol=1e-6)
    val_scores, test_scores = np.split(scores, [len(val_labels)])
    threshold = select_threshold(val_labels, val_scores)
    artifact["threshold"] = threshold
    alerts = test_scores >= threshold if threshold is not None else np.zeros(len(test_scores), dtype=bool)
    artifact["test"] = {
        "transactions": len(test_labels),
        "average_precision": float(average_precision_score(test_labels, test_scores)),
        "precision": float(precision_score(test_labels, alerts, zero_division=0)),
        "recall": float(recall_score(test_labels, alerts)),
        "alerts": int(alerts.sum()),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(artifact["test"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data/sample_transactions.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/streaming-model.json")
    args = parser.parse_args()
    train(args.input, args.output)
