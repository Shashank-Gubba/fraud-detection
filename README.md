# Card Transaction Fraud Detection

This project compares **class-weighted logistic regression** and a **class-weighted decision tree** for flagging card payments for review. Both models replay the same 1,200 held-out synthetic transactions. Logistic regression caught **27 of 39 fraud cases** and flagged 121 legitimate payments. The decision tree caught **23 of 39** and flagged 67 legitimate payments.

## Streaming extension

The streaming demo uses [Apache Flink and a TensorFlow-trained classifier](streaming/README.md) to score transaction events in replay or as new files arrive. It uses the four features described below and maintains account history in Flink. In a replay of **6,000 synthetic transactions**, Flink matched the offline fraud scores and alerts for every transaction.

## From transaction to review alert

```mermaid
flowchart TD
    A["Transaction replay"] --> B["Build features from current payment and prior activity"]
    B --> C["Logistic regression score"]
    B --> D["Decision tree score"]
    C --> E["Apply logistic regression cutoff"]
    D --> F["Apply decision tree cutoff"]
    E --> G["Record each model’s review decision"]
    F --> G
```

Transactions are sorted by timestamp and transaction ID. Each row is scored using the current payment's features and earlier account activity. The replay then adds the current payment to the account history. The fraud label is reserved for model fitting and evaluation.

| Feature | What it measures |
| --- | --- |
| Log amount | `log1p(amount_usd)` reduces the influence of very large dollar values. |
| City mismatch | Whether the merchant city differs from the account's home city. |
| New device | Whether the payment arrived from a device marked as new. |
| 10-minute velocity | Number of prior payments on the same account in the previous 10 minutes. |

In each predictions CSV, **`risk_score`** ranks transactions by the model's indication of fraud. Compare it with the cutoff for that model. The logistic regression cutoff is approximately **0.6584**, and the tree cutoff is approximately **0.8533**. The code applies the full-precision cutoffs. A score at or above the cutoff sets **`alert=1`** for simulated review. **`is_fraud`** is the synthetic ground-truth label. For example, logistic regression gave `tx-04829` a score of 0.7873 and flagged it, but its label was 0, so the alert was a false positive. Scores come from class-weighted models. Reading 0.80 as an 80% chance of fraud would be misleading without calibration.

## How the models work

### Logistic regression

The pipeline standardizes the features using training-set statistics. It learns a weight for each scaled feature and an intercept. It applies the sigmoid function to the weighted sum to produce the risk score. Each coefficient describes how that feature changes the model's log-odds score with the other inputs held fixed. The inputs combine additively in log-odds, so interactions would need to be represented explicitly.

### Decision tree

The tree learns a sequence of if/else tests, such as whether the number of recent payments exceeds a learned cutoff. At each node, it chooses a split that reduces **Gini impurity**, a measure of how mixed the fraud and legitimate labels are. A transaction follows one path to a leaf. Its score is the class-weighted share of fraud in that leaf. The tree can learn interactions, since the next test can depend on earlier answers. Depth is capped at 4 with a minimum of 30 training rows per leaf to limit overfitting. Transactions in the same leaf share a score, so a cutoff can move a whole group into or out of review.

### Training and cutoff selection

Both models give the rarer fraud class more weight per example during training. The chronological split uses 3,600 rows for training, 1,200 for validation and 1,200 for testing. Each model gets its own cutoff, selected to catch the most validation fraud cases while reaching at least 35% validation precision. If no cutoff qualifies, that model issues no alerts. The test set measures performance at the chosen cutoff. Earlier account history remains available across splits.

## Held-out results

| Metric | Logistic regression | Decision tree |
| --- | ---: | ---: |
| Validation precision | 35.5% | 37.1% |
| Test average precision | 0.502 | 0.365 |
| Test alert precision | 18.2% | 25.6% |
| Test fraud recall | 69.2% | 59.0% |
| Test alert rate | 12.3% | 7.5% |
| Fraud caught / missed | 27 / 12 | 23 / 16 |
| Legitimate flagged / below cutoff | 121 / 1,040 | 67 / 1,094 |
| Total alerts | 148 | 90 |

![Precision–recall curves for both models with dots at their actual cutoffs.](docs/precision-recall.png)

The dots mark the cutoffs chosen on validation data. The dashed line is the **3.25% fraud prevalence** on the test set, a reference for random ranking. Both models' test precision fell below the validation target.

![Review queues of 148 alerts for logistic regression and 90 for decision tree, split into fraud and legitimate payments.](docs/triage-outcomes.png)

At these cutoffs, the tree generated **58 fewer alerts** and missed **four more fraud cases** than logistic regression. The trade-off is review workload versus fraud coverage. These figures describe the bundled synthetic data.

## What the metrics tell you

| Metric | What it answers | Why it matters |
| --- | --- | --- |
| Precision | Of all flagged transactions, how many were fraud? | Measures how much of the review queue is actionable. |
| Recall | Of all fraud cases, how many were flagged? | Measures coverage and shows how much fraud slips past the cutoff. |
| Average precision | How well does the model rank fraud as the cutoff moves? | Summarizes the precision–recall curve and is useful when fraud is rare. |
| Alert rate | What share of all transactions is flagged? | Translates model decisions into review workload. |
| False positives and false negatives | How many legitimate payments were flagged, and how many fraud cases were missed? | Shows the two kinds of error in counts a reviewer can interpret. |
| p-value | Under a specified null hypothesis and its assumptions, how likely is a result at least as extreme as the observed one? | Answers an inference question. This project does not compute p-values. It evaluates predictive performance on held-out data and uses permutation importance to measure feature reliance. |

## Which features matter most?

![Grouped feature importance chart showing the drop in average precision after shuffling each feature for both models.](docs/feature-importance.png)

Each feature is shuffled 30 times on the same held-out transactions while the trained model stays fixed. The table shows the **mean drop in average precision**. A larger drop indicates that the model depended more on that feature for its ranking. The chart's error bars show one standard deviation across shuffles. They describe shuffle variability rather than sampling uncertainty.

| Feature | Logistic regression AP drop | Decision tree AP drop |
| --- | ---: | ---: |
| Log amount | 0.113 | 0.114 |
| City mismatch | 0.172 | 0.193 |
| New device | 0.230 | 0.237 |
| 10-minute velocity | 0.166 | 0.023 |

New device had the largest impact on both models. Shuffling velocity hurt logistic regression substantially more than it hurt this tree. These are model-level results on the synthetic test set. A correlation between features can affect permutation importance, and the values do not establish causation or explain any single alert.

## Run locally

Use Python 3.11 or 3.12.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python generate_sample.py
python fraud_detection.py
python plot_results.py
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. The training script writes both models' outputs to `results/`, and the plotting script refreshes the README charts in `docs/`.

| File | Contents |
| --- | --- |
| [generate_sample.py](generate_sample.py) | Generates the synthetic transactions |
| [fraud_detection.py](fraud_detection.py) | Feature replay, training and evaluation for both models |
| [plot_results.py](plot_results.py) | Regenerates charts from saved predictions and metrics |
| `results/metrics.json` and `results/predictions.csv` | Logistic regression metrics and test decisions |
| `results/decision_tree_metrics.json` and `results/decision_tree_predictions.csv` | Decision tree metrics and test decisions |
