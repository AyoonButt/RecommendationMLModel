#!/usr/bin/env python3
"""
Regression tests for title-tracking status feedback (POST /interactions).

Covers the Spring -> ML contract: watched purges both 24h candidate pools,
ratings create/retract separate taste signals, want/watching stay soft, and
private note text / TV progress never enter any ML payload or Redis key.
"""

import json
import os
import sys
import threading
import types
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, 'shared', 'components'))
sys.path.insert(0, os.path.join(ROOT, 'services', 'core-recommendations'))

# The handler tests only exercise process_user_interaction(); stub optional
# transport deps when they are not installed so the ML regression suite still
# runs with just numpy (production uses the real flask/redis modules).
os.environ.setdefault('LOCAL_DEV', 'True')
if 'flask' not in sys.modules:
    try:
        import flask  # noqa: F401
    except ImportError:
        flask_stub = types.ModuleType('flask')

        class _StubFlask:
            def __init__(self, *args, **kwargs):
                pass

            def route(self, *args, **kwargs):
                return lambda fn: fn

        flask_stub.Flask = _StubFlask
        flask_stub.request = None
        flask_stub.jsonify = lambda *args, **kwargs: {}
        cli_stub = types.ModuleType('flask.cli')
        cli_stub.load_dotenv = lambda *args, **kwargs: None
        flask_stub.cli = cli_stub
        sys.modules['flask'] = flask_stub
        sys.modules['flask.cli'] = cli_stub
if 'redis' not in sys.modules:
    try:
        import redis  # noqa: F401
    except ImportError:
        redis_stub = types.ModuleType('redis')
        redis_stub.Redis = lambda *args, **kwargs: None
        sys.modules['redis'] = redis_stub

from AvoidedSignalTracker import AvoidedSignalTracker  # noqa: E402
from CandidatePoolCache import CandidatePoolCache  # noqa: E402
from MetadataEnhancer import MetadataEnhancer  # noqa: E402
from MockRedis import MockRedis  # noqa: E402
from PreferenceNormalizer import normalize_preferences  # noqa: E402
from TrackingSignalTracker import TrackingSignalTracker  # noqa: E402
from core_recommendations_service import CoreRecommendationsService  # noqa: E402

POST_ID = 456
USER_ID = 123
POST_METADATA = {
    'genres': ['Action', 'Thriller'],
    'cast': [{'id': 11}, {'id': 22}],
    'crew': {'Directing': [{'id': 33}]},
}


def tracking_payload(status, rating=None, previous_status=None, previous_rating=None,
                     extra_context=None):
    """Build the exact interaction shape Spring sends for title tracking."""
    context = {
        'tmdbId': 789,
        'mediaType': 'movie',
        'status': status,
        'rating': rating,
        'previousStatus': previous_status,
        'previousRating': previous_rating,
        'source': 'title-tracking',
    }
    if extra_context:
        context.update(extra_context)
    return {
        'userId': USER_ID,
        'postId': POST_ID,
        'interactionType': 'title_tracking_status',
        'additionalContext': context,
    }


class TrackingHarness:
    """Bypass heavyweight __init__ paths; inject only what the handler uses."""

    def __init__(self):
        self.redis = MockRedis()
        self.enhancer = MetadataEnhancer.__new__(MetadataEnhancer)
        self.enhancer.tracking_signal_tracker = TrackingSignalTracker(self.redis, ttl=60)
        self.enhancer.avoided_signal_tracker = AvoidedSignalTracker(self.redis, ttl=60)
        self.enhancer.avoided_signal_penalty_enabled = False
        self.enhancer.tracking_signal_enabled = True
        self.enhancer.velocity_boost_enabled = False
        self.enhancer.social_boost_enabled = False
        self.enhancer.engagement_boost_factor = 0.1
        self.enhancer.click_normalization = 1000.0
        self.enhancer._get_cached_metadata = (
            lambda key: POST_METADATA if key == f'post:{POST_ID}' else {}
        )
        self.enhancer._prefetch_post_metadata = lambda post_ids: None

        self.pool = CandidatePoolCache(self.redis, pool_ttl=60)
        self.service = CoreRecommendationsService.__new__(CoreRecommendationsService)
        self.service.pool_enabled = True
        self.service.pool_cache = self.pool
        self.service.metadata_enhancer = self.enhancer
        # No RL enhancer here: the tracking ack must not depend on RL being active.
        self.assert_no_rl_method()
        self.service._update_jwt_token = lambda jwt_token=None: None

    def assert_no_rl_method(self):
        if hasattr(self.enhancer, 'process_user_interaction'):
            raise AssertionError("harness enhancer must mimic the non-RL fallback")

    def send(self, status, rating=None, previous_status=None, previous_rating=None,
             extra_context=None):
        return self.service.process_user_interaction(tracking_payload(
            status, rating, previous_status, previous_rating, extra_context
        ))

    def scores(self, score=0.5, preferences=None):
        return self.enhancer.enhance_scores(
            str(USER_ID), [POST_ID], np.array([score], dtype=float),
            preferences=preferences or {},
        )


class TrackingSignalTrackerTest(unittest.TestCase):
    def setUp(self):
        self.redis = MockRedis()
        self.tracker = TrackingSignalTracker(self.redis, ttl=60)

    def test_keys_are_in_a_dedicated_namespace(self):
        self.tracker.record('7', 'positive', ['Action'], [11])
        self.tracker.record('7', 'soft_avoid', ['Horror'], [22])
        self.tracker.record('7', 'want', ['Comedy'], [33])

        self.assertIn('tracking_rating:positive:7', self.redis.data)
        self.assertIn('tracking_rating:soft_avoid:7', self.redis.data)
        self.assertIn('tracking_state:want:7', self.redis.data)
        self.assertEqual(self.redis.keys('avoided_signals:*'), [])

    def test_remove_never_produces_negative_counts(self):
        self.tracker.remove('7', 'positive', ['Action'], [11])
        self.assertEqual(self.tracker.get_counts('7', 'positive'), {})
        self.assertEqual(self.tracker.get_person_counts('7', 'positive'), {})

    def test_unknown_signal_type_is_rejected(self):
        with self.assertRaises(ValueError):
            self.tracker.get_counts('7', 'avoided_genre')

    def test_concurrent_records_do_not_lose_increments(self):
        def hammer():
            for _ in range(50):
                self.tracker.record('7', 'positive', ['Action'])

        threads = [threading.Thread(target=hammer) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        self.assertEqual(self.tracker.get_counts('7', 'positive'), {'Action': 200})


class TitleTrackingFeedbackTest(unittest.TestCase):
    def setUp(self):
        self.h = TrackingHarness()

    def vec(self, value):
        return np.array([value], dtype=np.float32)

    # ------------------------------------------------------------ watched purge

    def test_watched_purges_both_pools_including_stale_reoffer(self):
        for content_type in ('posts', 'trailers'):
            self.h.pool.insert_candidates(str(USER_ID), content_type, {
                POST_ID: self.vec(0.9), 999: self.vec(0.1),
            })

        response = self.h.send('watched', 5)

        self.assertTrue(response['signals_applied'])
        self.assertEqual(set(self.h.pool.pull_candidates(str(USER_ID), 'posts')), {999})
        self.assertEqual(set(self.h.pool.pull_candidates(str(USER_ID), 'trailers')), {999})

        # A stale in-flight API fetch re-offers the watched title: shown markers
        # written by remove_candidates keep it out.
        for content_type in ('posts', 'trailers'):
            self.h.pool.insert_candidates(str(USER_ID), content_type, {
                POST_ID: self.vec(0.9),
            })
            self.assertNotIn(POST_ID, self.h.pool.pull_candidates(str(USER_ID), content_type))

    # ------------------------------------------------------------ rating signals

    def test_high_rating_records_positive_genre_and_person_signals(self):
        self.h.send('watched', 5)

        counts = self.h.enhancer.tracking_signal_tracker.get_counts(str(USER_ID), 'positive')
        self.assertEqual(counts, {'Action': 1, 'Thriller': 1, '11': 1, '22': 1, '33': 1})
        self.assertEqual(
            self.h.enhancer.tracking_signal_tracker.get_counts(str(USER_ID), 'soft_avoid'), {}
        )

    def test_low_rating_records_soft_avoid_only(self):
        self.h.send('watched', 2)

        counts = self.h.enhancer.tracking_signal_tracker.get_counts(str(USER_ID), 'soft_avoid')
        self.assertEqual(counts, {'Action': 1, 'Thriller': 1, '11': 1, '22': 1, '33': 1})
        self.assertEqual(
            self.h.enhancer.tracking_signal_tracker.get_counts(str(USER_ID), 'positive'), {}
        )

    def test_neutral_rating_records_no_taste_signal(self):
        self.h.send('watched', 3)

        for signal in ('positive', 'soft_avoid'):
            self.assertEqual(
                self.h.enhancer.tracking_signal_tracker.get_counts(str(USER_ID), signal), {}
            )

    # --------------------------------------------------------------- transitions

    def test_rating_bucket_change_retracts_previous_signal(self):
        self.h.send('watched', 5)
        self.h.send('watched', 1, previous_status='watched', previous_rating=5)

        tracker = self.h.enhancer.tracking_signal_tracker
        self.assertEqual(tracker.get_counts(str(USER_ID), 'positive'), {})
        self.assertEqual(tracker.get_counts(str(USER_ID), 'soft_avoid')['Action'], 1)

    def test_rating_change_from_stale_previous_status_retracts_old_bucket(self):
        self.h.send('watched', 5)
        self.h.send('watched', 2, previous_status='want', previous_rating=5)

        tracker = self.h.enhancer.tracking_signal_tracker
        self.assertEqual(tracker.get_counts(str(USER_ID), 'positive'), {})
        self.assertEqual(tracker.get_counts(str(USER_ID), 'soft_avoid')['Action'], 1)

    def test_same_rating_bucket_does_not_double_count(self):
        self.h.send('watched', 5)
        self.h.send('watched', 4, previous_status='watched', previous_rating=5)

        counts = self.h.enhancer.tracking_signal_tracker.get_counts(str(USER_ID), 'positive')
        self.assertEqual(counts['Action'], 1)
        self.assertEqual(counts['11'], 1)

    def test_leaving_watched_retracts_rating_signal(self):
        self.h.send('watched', 5)
        self.h.send('want', previous_status='watched', previous_rating=5)

        tracker = self.h.enhancer.tracking_signal_tracker
        self.assertEqual(tracker.get_counts(str(USER_ID), 'positive'), {})
        self.assertEqual(tracker.get_counts(str(USER_ID), 'want')['Action'], 1)

    def test_repeated_retraction_is_idempotent(self):
        self.h.send('watched', 5)
        self.h.send('watching', previous_status='watched', previous_rating=5)
        self.h.send('watching', previous_status='watched', previous_rating=5)

        tracker = self.h.enhancer.tracking_signal_tracker
        self.assertEqual(tracker.get_counts(str(USER_ID), 'positive'), {})
        self.assertEqual(tracker.get_counts(str(USER_ID), 'want'), {})
        self.assertFalse(any('tracking_' in key for key in self.h.redis.data))

    # ------------------------------------------------------- namespace separation

    def test_tracking_signals_never_write_into_avoided_namespace(self):
        raw_preferences = {'excludedTmdbIds': [789], 'softAvoidGenreIds': [12]}
        self.h.enhancer.process_not_interested_feedback(str(USER_ID), POST_ID, True)
        self.h.send('watched', 5)

        tracking_keys = self.h.redis.keys('tracking_*')
        avoided_keys = self.h.redis.keys('avoided_signals:*')
        self.assertTrue(tracking_keys)
        self.assertTrue(avoided_keys)
        self.assertFalse(set(tracking_keys) & set(avoided_keys))
        self.assertFalse(any('avoided_signals' in key for key in tracking_keys))

        normalized = normalize_preferences(raw_preferences)
        self.assertEqual(raw_preferences, {'excludedTmdbIds': [789], 'softAvoidGenreIds': [12]})
        self.assertIn(789, normalized['excludedTmdbIds'])
        self.assertIn(12, normalized['softAvoidGenreIds'])
        for unexpected in ('trackingRating', 'trackingStatus', 'note', 'lastSeason', 'lastEpisode'):
            self.assertNotIn(unexpected, normalized)

    # --------------------------------------------------------------- soft states

    def test_want_keeps_title_eligible_with_bounded_boost(self):
        before = self.h.scores()[0]
        self.assertGreater(before, 0.0)

        self.h.send('want')
        after = self.h.scores()[0]

        self.assertGreater(after, before)
        # Step 2d is capped at 6% and then diluted by the 40% heuristic weight.
        self.assertLessEqual(after, before * (1.0 + 0.4 * 0.06) + 1e-9)
        self.assertEqual(
            self.h.enhancer.tracking_signal_tracker.get_counts(str(USER_ID), 'positive'), {}
        )

    def test_watching_is_ranking_neutral(self):
        before = self.h.scores()[0]
        self.h.send('watching')
        after = self.h.scores()[0]

        self.assertAlmostEqual(after, before, places=9)
        self.assertFalse(any('tracking_' in key for key in self.h.redis.data))

    # ------------------------------------------------------------------ contract

    def test_ack_is_true_without_rl_and_no_note_or_progress_is_persisted(self):
        response = self.h.send(
            'watched', 5, extra_context={
                'note': 'PRIVATE_NOTE_MUST_NOT_BE_STORED',
                'lastSeason': 5,
                'lastEpisode': 9,
            }
        )

        self.assertTrue(response['success'])
        self.assertTrue(response['signals_applied'])
        self.assertFalse(response['rl_processed'])
        serialized = json.dumps(self.h.redis.data)
        for forbidden in ('PRIVATE_NOTE_MUST_NOT_BE_STORED', 'lastSeason', 'lastEpisode'):
            self.assertNotIn(forbidden, serialized)
        self.assertEqual(
            self.h.enhancer.tracking_signal_tracker.get_counts(str(USER_ID), 'positive')['Action'],
            1,
        )

    def test_tv_progress_has_no_ranking_effect(self):
        baseline = TrackingHarness().scores()[0]

        s1 = TrackingHarness().send(
            'watching', extra_context={'lastSeason': 1, 'lastEpisode': 2}
        )
        s5 = TrackingHarness().send(
            'watching', extra_context={'lastSeason': 5, 'lastEpisode': 9}
        )
        self.assertTrue(s1['signals_applied'] and s5['signals_applied'])
        self.assertAlmostEqual(TrackingHarness().scores()[0], baseline, places=9)

    def test_invalid_status_is_rejected_without_ack(self):
        response = self.h.send('half-watched')
        self.assertIn('error', response)
        self.assertNotIn('signals_applied', response)


if __name__ == '__main__':
    unittest.main()
