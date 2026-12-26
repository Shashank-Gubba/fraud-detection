import json
import unittest
from datetime import datetime, timedelta
from unittest.mock import Mock

import numpy as np

from fraud_detection import select_threshold, transaction_features
from streaming.verify import verify


def payment(seconds, key, account="a"):
    return dict(transaction_id=key, account_id=account, amount_usd=5, new_device=0,
                home_city="Denver", merchant_city="Denver",
                timestamp=datetime(2025, 1, 1) + timedelta(seconds=seconds))


class FraudTests(unittest.TestCase):
    def test_window(self):
        rows = [payment(0, "a"), payment(1, "b", "other"),
                payment(599.999, "c"), payment(600, "d")]
        self.assertEqual([x[-1] for x in transaction_features(rows)], [0, 0, 1, 1])

    def test_maximize_catches_then_precision(self):
        labels = np.array([1, 0, 1, 0, 0, 0])
        scores = np.array([.9, .8, .7, .6, .5, .4])
        self.assertEqual(select_threshold(labels, scores), .7)

    def test_tied_scores_and_inclusive_target(self):
        labels = np.array([1] * 7 + [0] * 13)
        scores = np.full(20, .5)
        self.assertEqual(select_threshold(labels, scores), .5)
        self.assertIsNone(select_threshold(labels, scores, .36))

    def test_verify_rejects_bad_captures(self):
        model = Mock(threshold=.5)
        model.score.return_value = .5
        rows = [payment(0, "a")]
        event = dict(transaction_id="a", status="scored", velocity_10m=0,
                     risk_score=.5, alert=True)
        line = json.dumps(event)
        verify(rows, model, [line])
        for capture in ([], [line, line], [json.dumps(dict(event, alert=False))],
                        [json.dumps(dict(event, risk_score=.51))]):
            with self.assertRaises(ValueError):
                verify(rows, model, capture)
