# Fraud detection under a review budget

I built this to see how many legitimate payments a reviewer would have to check to catch one more fraud. I also wanted to see whether a streaming job could reproduce the payment history I used for training.

I started with class-weighted logistic regression to rank payments using amount, city mismatch, new device and recent account activity. I used a shallow tree to see whether combinations of those signals could shrink the review queue.

## Why precision fell to 18.2%

I trained on the first 3,600 payments and used the next 1,200 to choose the cutoff that caught the most fraud while keeping precision at or above 35%. I froze that cutoff (0.6584 for logistic regression, rounded) for the last 1,200 payments.

| Seed 42, logistic regression | Validation | Test |
| --- | ---: | ---: |
| Fraud cases | 70 | 39 |
| Fraud caught | 49 | 27 |
| Legitimate payments flagged | 89 | 121 |
| Recall | 70.0% | 69.2% |
| Precision | 35.5% | 18.2% |

The model still caught about seven in ten frauds. There were fewer frauds to catch, and the false positive rate rose from 7.9% to 10.4%. Even with the original 89 false alerts, 27 catches would have given only 23.3% precision.

I regenerated the data and refit both models for seeds 0–49. Logistic regression met the validation target every time but missed it on **27 of 50** test sets. Mean precision went from 37.7% to 36.6%. Seed 42 had the second-lowest test precision. The large drop was unusual, but missing the target was common.

On seed 42 the tree caught 23 frauds in 90 alerts. Logistic regression caught four more at the cost of 58 more reviews overall.

![Review workload by model](docs/triage-outcomes.png)

## Which settings mattered?

I kept the original defaults and changed one setting at a time on seeds 0–9. These are exploratory averages from the [individual runs](sensitivity.csv).

- **Tree depth** — Depth 2 never found a qualifying cutoff. Depth 4 caught 24.4% of frauds versus 26.3% at depth 6, with higher precision (51.0% versus 42.3%).
- **Minimum leaf size** — I tried 10, 30 and 60 rows to see how much support each rule needed. Ten beat the original 30 on recall (28.5% versus 24.4%). At 60, four runs produced no alerts.
- **Precision target** — I used 35% as a working budget of roughly three reviews per catch. At targets of 25%, 35% and 45%, logistic regression averaged 59.2%, 47.6% and 36.4% recall.
- **Velocity** — I counted prior payments on the same account to pick up bursts. Payments exactly ten minutes old drop out. At 5, 10 and 20 minutes, logistic regression averaged 0.467, 0.448 and 0.418 average precision.

## Reproduce the experiment

Run from the repo root with Python 3.12.

```bash
python -m pip install -r requirements.txt
python generate_sample.py
python fraud_detection.py
python -m unittest test_fraud
python sensitivity.py
```

The first two scripts generate the sample and local results. The sweep uses temporary data and rewrites `sensitivity.csv`. Empty settings mean defaults. Blank validation precision means no qualifying cutoff, with zero alerts and zero reported test precision and recall. Run `python plot_results.py` to refresh the charts.

In a bounded replay, all 6,000 Flink outputs matched offline velocity and alert decisions, with scores within 0.000001. Both paths used the same exported weights.

See the [Flink replay](streaming/README.md) for the separate TensorFlow model and the [comparison script](streaming/verify.py).

## Limitations and next step

Synthetic bursts and class-weighted scores limit what these numbers say about real payments. Changing seeds changes training and both evaluation samples together, so this experiment cannot isolate test-set noise. I’d compare five and ten minutes on fresh time periods with a fixed daily review capacity.

I used ChatGPT to help write code, run the experiments, check the results and edit this README.
