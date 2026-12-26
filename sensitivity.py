"""Run the chronological pipeline on independent synthetic samples."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

from fraud_detection import evaluate
from generate_sample import main as generate


def run(directory, writer):
    sample = directory / "sample.csv"
    for seed in range(50):
        generate(seed, sample)
        settings = [{}]
        if seed < 10:
            settings.extend([dict(depth=2), dict(depth=6), dict(leaf=10), dict(leaf=60),
                             dict(minutes=5), dict(minutes=20), dict(target=.25), dict(target=.45)])
        for options in settings:
            results = evaluate(sample, directory, **options)
            for model, metrics in results.items():
                test = metrics["test"]
                writer.writerow([seed, str(options), model, metrics["validation_precision"],
                                 test["precision"], test["recall"], test["average_precision"],
                                 test["true_positives"], test["false_positives"]])


if __name__ == "__main__":
    with TemporaryDirectory() as tmp, open("sensitivity.csv", "w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["seed", "settings", "model", "validation", "precision", "recall",
                         "ap", "tp", "fp"])
        run(Path(tmp), writer)
