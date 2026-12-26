import json
import unittest
from unittest.mock import Mock

from streaming.job import ScoreTransactions


class StreamingTests(unittest.TestCase):
    def test_late_and_duplicate_events_leave_history_unchanged(self):
        job = ScoreTransactions({})
        job.model = Mock(threshold=.5)
        job.model.score.return_value = .6
        job.account = Mock()
        job.account.value.return_value = None

        def process(ms, key):
            row = dict(event_ms=ms, transaction_id=key, timestamp=str(ms),
                       account_id="a", amount_usd=1, new_device=0,
                       home_city="Denver", merchant_city="Denver")
            result, = job.process_element(row, None)
            return json.loads(result)

        self.assertEqual(process(1000, "b")["velocity_10m"], 0)
        job.account.value.return_value = job.account.update.call_args.args[0]
        for ms, key in [(999, "c"), (1000, "a"), (1000, "b")]:
            self.assertEqual(process(ms, key)["status"], "late")
        job.account.update.assert_called_once()
        job.model.score.assert_called_once()
        self.assertEqual(process(600999, "d")["velocity_10m"], 1)
        job.account.value.return_value = job.account.update.call_args.args[0]
        self.assertEqual(process(601000, "e")["velocity_10m"], 1)
