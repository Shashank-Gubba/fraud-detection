"""Generate synthetic card transactions with overlapping fraud and legitimate behavior."""

import csv
import math
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

OUTPUT = Path(__file__).resolve().parent / "data" / "sample_transactions.csv"


def main(seed=42, output=OUTPUT):
    rng = random.Random(seed)
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    cities = ("Chicago", "Denver", "Dallas", "Atlanta")
    accounts = [(rng.choice(cities), rng.lognormvariate(3.6, 0.6)) for _ in range(120)]
    bursts = {}
    timestamp = start
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow([
            "transaction_id", "timestamp", "account_id", "amount_usd",
            "home_city", "merchant_city", "new_device", "is_fraud",
        ])
        for index in range(6000):
            timestamp += timedelta(seconds=rng.randint(5, 45))
            if bursts and rng.random() < 0.38:
                account = rng.choice(list(bursts))
            else:
                account = rng.randrange(len(accounts))
            if account not in bursts and rng.random() < 0.008:
                bursts[account] = rng.randint(2, 5)
            in_burst = account in bursts
            if in_burst:
                bursts[account] -= 1
                if not bursts[account]:
                    del bursts[account]
            fraud = rng.random() < (0.65 if in_burst else 0.022)
            home, typical_amount = accounts[account]
            away = rng.random() < (0.48 if fraud else 0.12)
            merchant_city = rng.choice([city for city in cities if city != home]) if away else home
            new_device = rng.random() < (0.39 if fraud else 0.08)
            amount = typical_amount * math.exp(rng.gauss(0.85 if fraud else 0, 0.85))
            writer.writerow([
                f"tx-{index:05d}", timestamp.isoformat(), f"acct-{account:03d}",
                f"{amount:.2f}", home, merchant_city, int(new_device), int(fraud),
            ])


if __name__ == "__main__":
    main()
