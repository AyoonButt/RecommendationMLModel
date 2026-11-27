#!/usr/bin/env python3
"""Regression tests for the not-interested -> avoided-signal feedback loop."""

import os
import sys
import threading
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'shared', 'components'))

from AvoidedSignalTracker import AvoidedSignalTracker  # noqa: E402
from CandidatePoolCache import CandidatePoolCache  # noqa: E402
from MockRedis import MockRedis  # noqa: E402


class AvoidedSignalTrackerTest(unittest.TestCase):

    def setUp(self):
        self.redis = MockRedis()
        self.tracker = AvoidedSignalTracker(self.redis, ttl=60)

    def test_record_increments_counts(self):
        self.tracker.record('7', 'genre', ['Horror', 'Thriller'])
        self.tracker.record('7', 'genre', ['Horror'])
        self.assertEqual(
            self.tracker.get_counts('7', 'genre'),
            {'Horror': 2, 'Thriller': 1},
        )

    def test_remove_decrements_and_deletes_empty_key(self):
        self.tracker.record('7', 'person', [123, 456])
        self.tracker.remove('7', 'person', [123])
        self.assertEqual(self.tracker.get_counts('7', 'person'), {'456': 1})

        self.tracker.remove('7', 'person', [456])
        self.assertEqual(self.tracker.get_counts('7', 'person'), {})
        self.assertIsNone(self.redis.get('avoided_signals:person:7'))

    def test_remove_is_safe_for_unrecorded_values(self):
        self.tracker.remove('7', 'genre', ['Drama'])
        self.assertEqual(self.tracker.get_counts('7', 'genre'), {})

    def test_shared_genre_accumulates_and_undo_only_removes_one(self):
        """Three dismissed Horror posts stack; undoing one leaves a count of two."""
        for _ in range(3):
            self.tracker.record('7', 'genre', ['Horror'])
        self.assertEqual(self.tracker.get_counts('7', 'genre'), {'Horror': 3})

        self.tracker.remove('7', 'genre', ['Horror'])
        self.assertEqual(self.tracker.get_counts('7', 'genre'), {'Horror': 2})

    def test_concurrent_records_do_not_lose_increments(self):
        """Simulates several gunicorn workers handling rapid dismissals at once."""
        def hammer():
            for _ in range(50):
                self.tracker.record('7', 'genre', ['Horror'])

        threads = [threading.Thread(target=hammer) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        self.assertEqual(self.tracker.get_counts('7', 'genre'), {'Horror': 200})

    def test_remove_never_produces_negative_counts(self):
        """A late/duplicate undo must not create a negative penalty."""
        self.tracker.remove('7', 'genre', ['Horror'])
        self.tracker.remove('7', 'genre', ['Horror'])
        self.assertEqual(self.tracker.get_counts('7', 'genre'), {})

    def test_concurrent_dismiss_and_undo_pairs_stay_consistent(self):
        """Each worker dismisses then undoes; interleaving must not lose updates."""
        barrier = threading.Barrier(4)

        def worker():
            barrier.wait()
            for _ in range(100):
                self.tracker.record('7', 'person', [123])
                self.tracker.remove('7', 'person', [123])

        threads = [threading.Thread(target=worker) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        self.assertEqual(self.tracker.get_counts('7', 'person'), {})


class CandidatePoolDismissalTest(unittest.TestCase):

    def setUp(self):
        self.pool = CandidatePoolCache(MockRedis(), pool_ttl=60)

    def vec(self, value):
        return np.array([value], dtype=np.float32)

    def test_dismissed_post_is_purged_from_the_24h_pool(self):
        self.pool.insert_candidates('7', 'posts', {1: self.vec(0.1), 2: self.vec(0.2)})
        self.assertEqual(set(self.pool.pull_candidates('7', 'posts')), {1, 2})

        removed = self.pool.remove_candidates('7', 'posts', [2])

        self.assertEqual(removed, 1)
        self.assertEqual(set(self.pool.pull_candidates('7', 'posts')), {1})

    def test_purged_post_stays_out_after_a_stale_refetch(self):
        self.pool.insert_candidates('7', 'posts', {1: self.vec(0.1)})
        self.pool.remove_candidates('7', 'posts', [1])

        # A stale in-flight candidate fetch re-offers the dismissed post.
        self.pool.insert_candidates('7', 'posts', {1: self.vec(0.1)})

        self.assertEqual(self.pool.pull_candidates('7', 'posts'), {})


if __name__ == '__main__':
    unittest.main()
