"""Score JSONL transactions using a rolling account history in Flink."""

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path

from pyflink.common import Duration, Types, WatermarkStrategy
from pyflink.datastream import KeyedProcessFunction, StreamExecutionEnvironment
from pyflink.datastream.connectors.file_system import FileSource, StreamFormat
from pyflink.datastream.state import ValueStateDescriptor

from fraud_detection import ROOT, WINDOW, payment_features
from streaming.score import FraudModel

WINDOW_MS = int(WINDOW.total_seconds() * 1000)


def parse_event(line):
    row = json.loads(line)
    timestamp = datetime.fromisoformat(row["timestamp"])
    if timestamp.utcoffset() is None or timestamp.microsecond % 1000:
        raise ValueError("Timestamps must include a timezone and use millisecond precision or coarser.")
    row["event_ms"] = round(timestamp.timestamp() * 1000)
    for field in ("transaction_id", "account_id", "home_city", "merchant_city"):
        if not isinstance(row[field], str) or not row[field].strip():
            raise ValueError(f"{field} must be a nonempty string.")
    amount = float(row["amount_usd"])
    if not math.isfinite(amount) or amount < 0 or str(row["new_device"]) not in ("0", "1"):
        raise ValueError("Expected a finite nonnegative amount and a binary new_device.")
    return row


class ScoreTransactions(KeyedProcessFunction):
    def __init__(self, artifact):
        self.artifact = artifact

    def open(self, runtime_context):
        self.model = FraudModel(self.artifact)
        self.account = runtime_context.get_state(
            ValueStateDescriptor("account", Types.PICKLED_BYTE_ARRAY())
        )

    def process_element(self, row, ctx):
        timestamp = row["event_ms"]
        transaction_id = row["transaction_id"]
        order = (timestamp, transaction_id)
        previous = self.account.value()
        result = {"transaction_id": transaction_id, "timestamp": row["timestamp"]}
        if previous is not None and order <= previous[0]:
            yield json.dumps(dict(result, status="late"))
            return

        history = [] if previous is None else previous[1]
        history = [seen for seen in history if seen > timestamp - WINDOW_MS]
        features = payment_features(row, len(history))
        score = self.model.score(features)
        self.account.update((order, history + [timestamp]))
        yield json.dumps(dict(
            result,
            status="scored",
            account_id=row["account_id"],
            velocity_10m=features[-1],
            risk_score=score,
            alert=self.model.threshold is not None and score >= self.model.threshold,
        ))


def run(input_path, model_path, watch):
    artifact = json.loads(model_path.read_text(encoding="utf-8"))
    env = StreamExecutionEnvironment.get_execution_environment()
    env.set_parallelism(1)
    env.set_python_executable(sys.executable)
    source = FileSource.for_record_stream_format(StreamFormat.text_line_format(), str(input_path.resolve()))
    if watch:
        source.monitor_continuously(Duration.of_seconds(1))
    events = env.from_source(source.build(), WatermarkStrategy.no_watermarks(), "Transactions")
    (
        events.map(parse_event)
        .key_by(lambda row: row["account_id"], key_type=Types.STRING())
        .process(ScoreTransactions(artifact), output_type=Types.STRING())
        .print()
    )
    env.execute("Streaming Fraud Detection")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--model", type=Path, default=ROOT / "artifacts/streaming-model.json")
    parser.add_argument("--watch", action="store_true", help="Keep polling the input directory for new JSONL files.")
    args = parser.parse_args()
    run(args.input, args.model, args.watch)
