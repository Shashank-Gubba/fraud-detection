"""Publish synthetic transactions as immutable JSONL files for Flink."""

import argparse
import json
import tempfile
import time
from pathlib import Path
from uuid import uuid4

from fraud_detection import ROOT, load_transactions


def publish(input_path, output, start, limit, batch_size, delay):
    rows = load_transactions(input_path)
    rows = rows[start:] if limit is None else rows[start:start + limit]
    output.mkdir(parents=True, exist_ok=True)
    for index in range(0, len(rows), batch_size):
        batch = rows[index:index + batch_size]
        target = output / f"{index:08d}-{uuid4().hex}.jsonl"
        # Hidden temporary files are ignored by Flink's file enumerator.
        with tempfile.NamedTemporaryFile(
            dir=output, prefix=".replay-", mode="w", encoding="utf-8", delete=False
        ) as pending:
            for row in batch:
                row["timestamp"] = row["timestamp"].isoformat()
                row.pop("is_fraud", None)
                pending.write(json.dumps(row) + "\n")
        Path(pending.name).replace(target)
        if delay and index + batch_size < len(rows):
            time.sleep(delay)
    print(f"Published {len(rows)} transactions to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--input", type=Path, default=ROOT / "data/sample_transactions.csv")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--batch-size", type=int, default=6000)
    parser.add_argument("--delay", type=float, default=0)
    args = parser.parse_args()
    if args.start < 0 or (args.limit is not None and args.limit < 1) or args.batch_size < 1 or args.delay < 0:
        parser.error("Use a nonnegative start and delay and a positive limit and batch size.")
    publish(args.input, args.output, args.start, args.limit, args.batch_size, args.delay)
