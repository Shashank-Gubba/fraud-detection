# Streaming Fraud Detection

Apache Flink reads transaction events from JSONL files, keeps a rolling 10-minute payment history per account, and emits a risk score and review alert for each eligible transaction. A TensorFlow neural network uses the same four inputs as the batch models: log amount, home/merchant city mismatch, the incoming new-device flag, and prior account payments in the window. Training exports the network weights and scaler as JSON. Flink workers run the equivalent NumPy inference, which training checks against TensorFlow.

## Run from the repository root

The local setup was tested on Linux x86-64 with Python 3.12 and Java 21.

```bash
python3.12 -m venv .venv-streaming
source .venv-streaming/bin/activate
python -m pip install -r streaming/requirements.txt
```

On a Mac with Docker Desktop, run the following first and then run the demo commands inside the container. The mount makes the source and generated files available on the Mac.

```bash
docker build --platform linux/amd64 -t fraud-streaming streaming
docker run --rm -it --platform linux/amd64 -v "$PWD:/app" fraud-streaming bash
```

### Replay the full synthetic dataset

```bash
python generate_sample.py
python -m streaming.train
replay_dir=$(mktemp -d artifacts/replay.XXXXXX)
python -m streaming.replay "$replay_dir"
python -m streaming.job "$replay_dir" > artifacts/flink.jsonl
python -m streaming.verify artifacts/flink.jsonl
python -m unittest test_fraud streaming.test_job
```

The verifier compares each transaction ID against the offline replay using the same exported model. It rejects missing, repeated, unexpected or late records, velocity or alert differences, and absolute score differences above 0.000001. The full replay matched all 6,000 transactions.

The replay publishes a single file with 6,000 unlabeled events to a fresh directory. Flink prints JSON lines with transaction ID, account ID, event timestamp, velocity, risk score, and alert status. The training command prints metrics for the final 1,200 rows in chronological order and stores them with the model in `artifacts/streaming-model.json`. The cutoff is selected on the preceding validation split using the batch project's 35% precision target. These scores are from a class-weighted model trained on synthetic data.

### Score new files as they arrive

Start the job in one terminal after training. Open a second terminal at the same repo root with the same environment activated. For Docker, open a second container with the same bind mount.

```bash
mkdir -p artifacts/incoming
python -m streaming.job artifacts/incoming --watch
```

Publish to the directory from the second terminal.

```bash
python -m streaming.replay artifacts/incoming --limit 100
```

Use a fresh input directory for each demonstration. The source discovers new immutable files about once a second. Publish complete files by renaming them from a hidden temporary filename, as the publisher does. For ordered watch-mode input, publish the next file after the previous one has been read. Flink scores events immediately in arrival order. It reports a `late` record when an event's timestamp and transaction ID sort at or before the last scored event for that account. The bounded demo uses a single sorted input file. Stop watch mode with Ctrl+C.

The input contract is one JSON object per line with a unique `transaction_id`, `account_id`, an ISO 8601 `timestamp` with a UTC offset and at most millisecond precision, nonnegative `amount_usd`, `home_city`, `merchant_city`, and `new_device` as 0 or 1. Publish transactions in timestamp order, using transaction ID to break ties. Velocity includes earlier processed records strictly newer than ten minutes before the current payment. Invalid events fail the job. Watch mode is a local demonstration with stdout output and in-memory state. A fresh process reads the files still present in the source directory.
