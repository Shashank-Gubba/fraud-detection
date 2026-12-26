"""Compare captured bounded Flink output with an offline chronological replay."""
import argparse
import json
import math
from pathlib import Path

from fraud_detection import ROOT, load_transactions, transaction_features
from streaming.score import FraudModel


def verify(rows, model, lines):
    expected = {}
    for row, features in zip(rows, transaction_features(rows)):
        key = row["transaction_id"]
        if key in expected:
            raise ValueError(f"Duplicate input {key}")
        score = model.score(features)
        alert = model.threshold is not None and score >= model.threshold
        expected[key] = (features[-1], score, alert)

    if not expected:
        raise ValueError("Empty input")
    for line in lines:
        if not line.strip():
            continue
        event = json.loads(line)
        key = event["transaction_id"]
        if key not in expected:
            raise ValueError(f"Unexpected or repeated output {key}")
        velocity, score, alert = expected.pop(key)
        if event["status"] != "scored" or event["velocity_10m"] != velocity:
            raise ValueError(f"Status or velocity mismatch for {key}")
        if not math.isclose(event["risk_score"], score, rel_tol=0, abs_tol=1e-6):
            raise ValueError(f"Score mismatch for {key}")
        if event["alert"] is not alert:
            raise ValueError(f"Alert mismatch for {key}")
    if expected:
        raise ValueError(f"Missing {len(expected)} events including {next(iter(expected))}")
    print(f"Matched velocity, score and alert for {len(rows)} transactions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    args = parser.parse_args()
    artifact = json.loads((ROOT / "artifacts/streaming-model.json").read_text())
    rows = load_transactions(ROOT / "data/sample_transactions.csv")
    with args.capture.open() as lines:
        verify(rows, FraudModel(artifact), lines)
