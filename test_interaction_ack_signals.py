#!/usr/bin/env python3
"""
Regression: not_interested ranking signals are applied even when RL is unavailable.

The dismissal HTTP response is used as an ack by the backend before it requests a
fresh feed page. That ack is only truthful if the base MetadataEnhancer records
avoidance signals without needing the RL-enhanced subclass.
"""

import sys
import unittest

sys.path.insert(0, 'shared/components')

from AvoidedSignalTracker import AvoidedSignalTracker
from MetadataEnhancer import MetadataEnhancer
from MockRedis import MockRedis


POST_METADATA = {
    'genres': ['Action', 'Thriller'],
    'cast': [{'id': 11}, {'id': 22}],
    'crew': {'Directing': [{'id': 33}]},
}


class InteractionAckSignalsTest(unittest.TestCase):
    def setUp(self):
        # Bypass __init__: no API URL or heavyweight init is needed to exercise
        # the signal-recording path that the ack depends on.
        self.enhancer = MetadataEnhancer.__new__(MetadataEnhancer)
        self.tracker = AvoidedSignalTracker(MockRedis(), ttl=60)
        self.enhancer.avoided_signal_tracker = self.tracker
        self.enhancer._get_cached_metadata = lambda key: POST_METADATA

    def test_dismissal_records_signals_without_rl(self):
        self.enhancer.process_not_interested_feedback('42', 123, increment=True)

        self.assertEqual(self.tracker.get_counts('42', 'genre'),
                         {'Action': 1, 'Thriller': 1})
        self.assertEqual(set(self.tracker.get_counts('42', 'person')),
                         {'11', '22', '33'})

    def test_undo_retracts_signals_without_rl(self):
        self.enhancer.process_not_interested_feedback('42', 123, increment=True)
        self.enhancer.process_not_interested_feedback('42', 123, increment=False)

        self.assertEqual(self.tracker.get_counts('42', 'genre'), {})
        self.assertEqual(self.tracker.get_counts('42', 'person'), {})


if __name__ == '__main__':
    unittest.main()
