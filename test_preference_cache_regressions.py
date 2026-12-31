#!/usr/bin/env python3
"""Regressions for preference-scoped caches, vector caching, and rating filters."""

import json
import os
import sys
import threading
import time
import types
import unittest
from unittest.mock import patch

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, 'shared', 'components'))
sys.path.insert(0, os.path.join(ROOT, 'shared'))
sys.path.insert(0, os.path.join(ROOT, 'services', 'core-recommendations'))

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
        flask_stub.jsonify = lambda payload=None, *args, **kwargs: payload if payload is not None else {}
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

import MetadataEnhancer as metadata_module  # noqa: E402
import core_recommendations_service as service_module  # noqa: E402
from CandidatePoolCache import CandidatePoolCache  # noqa: E402
from MetadataEnhancer import MetadataEnhancer, _preference_hard_reject  # noqa: E402
from MockRedis import MockRedis  # noqa: E402
from PreferenceNormalizer import compute_preference_fingerprint, normalize_preferences  # noqa: E402


class FakeRequest:
    def __init__(self, headers=None, args=None, payload=None):
        self.headers = headers or {}
        self.args = args or {}
        self.payload = payload or {}

    def get_json(self, silent=False):
        return self.payload


def fake_response(status_code=200, payload=None):
    response = types.SimpleNamespace(status_code=status_code, text='')
    response.json = lambda: payload
    return response


class InvalidationEndpointTest(unittest.TestCase):

    def setUp(self):
        self.redis = MockRedis()
        self.service = service_module.CoreRecommendationsService.__new__(
            service_module.CoreRecommendationsService
        )
        self.service.redis_client = self.redis
        self.service.user_vector_key_prefix = 'user_vector:'
        self.service.pool_cache = CandidatePoolCache(self.redis)
        self.service.cursor_tracker = {}
        self.service._pool_fingerprints = {}
        self.service._cursor_lock = threading.Lock()

        service_patch = patch.object(service_module, 'core_service', self.service)
        service_patch.start()
        self.addCleanup(service_patch.stop)
        jsonify_patch = patch.object(service_module, 'jsonify',
                                     side_effect=lambda payload=None: payload)
        jsonify_patch.start()
        self.addCleanup(jsonify_patch.stop)

    def call_endpoint(self, headers, token='service-token'):
        with patch.object(service_module, 'request', FakeRequest(headers)), \
                patch.object(service_module, 'get_token_or_fallback', return_value=token, create=True):
            return service_module.invalidate_user_cache('7')

    def test_deletes_vector_and_all_scoped_pool_keys(self):
        keys = [
            'user_vector:7',
            'pool:vectors:7:posts:fp1',
            'pool:vectors:7:trailers:fp2',
            'pool:shown:7:posts:fp1',
            'pool:cursor:7:posts:fp1',
        ]
        for key in keys:
            self.redis.set(key, 'data')
        self.redis.set('user_vector:8', 'data')

        payload = self.call_endpoint({
            'Authorization': 'Bearer service-token',
            'X-Service-Role': 'SERVICE',
        })

        self.assertTrue(payload['success'])
        self.assertEqual(payload['userId'], '7')
        self.assertEqual(set(payload['deletedKeys']), set(keys))
        self.assertEqual(self.redis.get('user_vector:8'), 'data')
        for key in keys:
            self.assertIsNone(self.redis.get(key))

    def test_requires_service_role_and_token(self):
        self.redis.set('user_vector:7', 'data')
        headers = {'Authorization': 'Bearer service-token'}

        payload, status = self.call_endpoint(headers)
        self.assertEqual(status, 403)
        self.assertIn('error', payload)

        self.assertEqual(
            self.call_endpoint({**headers, 'X-Service-Role': 'SERVICE'}, token=None)[1],
            401,
        )
        self.assertIsNotNone(self.redis.get('user_vector:7'))


class UserVectorCacheTest(unittest.TestCase):

    def setUp(self):
        self.redis = MockRedis()
        self.service = service_module.CoreRecommendationsService.__new__(
            service_module.CoreRecommendationsService
        )
        self.service.redis_client = self.redis
        self.service.api_base_url = 'http://spring'
        self.service.current_jwt_token = None
        self.service.user_vector_key_prefix = 'user_vector:'
        self.service.vector_cache_ttl = 3600
        self.service.zero_vector_cache_ttl = 60

    def test_zero_vector_uses_short_ttl_and_logs_source_and_norm(self):
        with patch.object(service_module.requests, 'get',
                          return_value=fake_response(200, [0.0] * 4)):
            with self.assertLogs('core-recommendations-service', level='INFO') as logs:
                vector = self.service._get_user_vector('7')

        np.testing.assert_array_equal(vector, np.zeros(4, dtype=np.float32))
        ttl = self.redis.expiry['user_vector:7'] - time.time()
        self.assertLessEqual(ttl, 60)
        self.assertLess(ttl, self.service.vector_cache_ttl)
        self.assertTrue(any('source=api' in line and 'norm=0.000000' in line
                            for line in logs.output))

    def test_nonzero_vector_uses_long_ttl_and_default_vector_logged(self):
        with patch.object(service_module.requests, 'get',
                          return_value=fake_response(200, [1.0, 0.0, 0.0, 0.0])):
            vector = self.service._get_user_vector('8')
        self.assertEqual(float(np.linalg.norm(vector)), 1.0)
        self.assertGreater(self.redis.expiry['user_vector:8'] - time.time(), 3000)

        with patch.object(service_module.requests, 'get', side_effect=RuntimeError('offline')):
            with self.assertLogs('core-recommendations-service', level='INFO') as logs:
                self.service._get_user_vector('9')
        self.assertTrue(any('source=default' in line and 'norm=0.000000' in line
                            for line in logs.output))
        self.assertLessEqual(self.redis.expiry['user_vector:9'] - time.time(), 60)


class PreferenceFingerprintTest(unittest.TestCase):

    def vector(self):
        return np.array([1.0, 0.0, 0.0], dtype=np.float32)

    def test_fingerprint_tracks_taste_inputs_not_volatile_feedback(self):
        base = normalize_preferences({'contentRatingAge': 13, 'genreIds': [1, 2]})
        vector = self.vector()
        fingerprint = compute_preference_fingerprint(base, vector)

        reordered = normalize_preferences({'contentRatingAge': 13, 'genreIds': [2, 1]})
        self.assertEqual(compute_preference_fingerprint(reordered, vector), fingerprint)

        stricter = normalize_preferences({
            'contentRatingAge': 7, 'genreIds': [1, 2],
            'avoidGenreIds': [3], 'subscriptions': [8], 'maxMovie': 120,
        })
        self.assertNotEqual(compute_preference_fingerprint(stricter, vector), fingerprint)

        # Volatile feedback state must NOT re-key pagination state: the user
        # vector is EMA-updated by interactions and the feedback counters move
        # on every like/save, so including them reset the rotation cursor and
        # re-served the same top page forever for fresh accounts.
        self.assertEqual(
            compute_preference_fingerprint(base, np.array([2.0, 0.0, 0.0], dtype=np.float32)),
            fingerprint,
        )
        with_feedback = normalize_preferences({
            'contentRatingAge': 13, 'genreIds': [1, 2],
            'feedbackVersion': 123, 'positiveCount': 10, 'genreCount': 5,
        })
        self.assertEqual(compute_preference_fingerprint(with_feedback, vector), fingerprint)

    def test_all_pool_keys_carry_the_fingerprint(self):
        redis = MockRedis()
        fingerprint = compute_preference_fingerprint(normalize_preferences({}), self.vector())
        cache = CandidatePoolCache(redis, fingerprint=fingerprint)
        cache.insert_candidates('7', 'posts', {1: self.vector()})
        cache.mark_shown('7', 'posts', [2])
        cache.save_cursor('7', 'posts', 'next', 'hq')
        cache.insert_candidates('7', 'posts', {3: self.vector()}, fingerprint='other-fp')

        keys = list(redis.data)
        self.assertTrue(keys)
        self.assertTrue(all(fingerprint in key for key in keys if not key.endswith('other-fp')))
        self.assertEqual(set(cache.pull_candidates('7', 'posts')), {1})
        self.assertEqual(set(cache.invalidate_user('7')), set(keys))
        self.assertEqual(redis.data, {})


class ContentRatingTest(unittest.TestCase):

    def setUp(self):
        self.restricted = normalize_preferences({'contentRatingAge': 13})
        self.unrestricted = normalize_preferences({})

    def test_unknown_or_blank_rating_is_rejected_only_below_age_99(self):
        for meta in ({}, {'contentRating': ''}, {'contentRating': '  '},
                     {'contentRating': 'UNKNOWN'}, {'contentRating': 'R'}):
            self.assertTrue(_preference_hard_reject(meta, self.restricted))
            self.assertFalse(_preference_hard_reject(meta, self.unrestricted))
        self.assertFalse(_preference_hard_reject({'contentRating': 'PG'}, self.restricted))
        self.assertTrue(_preference_hard_reject({'contentRatingAge': 17}, self.restricted))
        self.assertFalse(_preference_hard_reject({'contentRatingAge': 7}, self.restricted))

    def test_spring_internal_metadata_fallback_supplies_rating(self):
        enhancer = MetadataEnhancer('http://spring', MockRedis())
        response = fake_response(200, {'more_info': {'contentrating': 'R'}})
        with patch.object(metadata_module.requests, 'get', return_value=response):
            metadata = enhancer._get_cached_metadata('post:99')
        self.assertEqual(metadata['contentRating'], 'R')
        self.assertTrue(_preference_hard_reject(metadata, self.restricted))

    def test_filter_hard_rejected_uses_live_metadata(self):
        enhancer = MetadataEnhancer('http://spring', MockRedis())
        enhancer._get_cached_metadata = lambda key: {
            'contentRating': 'R' if key == 'post:1' else 'G',
        }
        self.assertEqual(enhancer.filter_hard_rejected([1, 2], self.restricted), {1})
        self.assertEqual(enhancer.filter_hard_rejected([1, 2], self.unrestricted), set())

    def test_hard_rejected_item_is_excluded_after_scoring(self):
        enhancer = MetadataEnhancer('http://spring', MockRedis())
        enhancer.velocity_boost_enabled = False
        enhancer.avoided_signal_penalty_enabled = False
        enhancer.preferred_genres_enabled = False
        enhancer.avoid_genres_enabled = False
        enhancer.tracking_signal_enabled = False
        eligible = {'contentRating': 'G', 'voteAverage': 8.0, 'voteCount': 100}
        enhancer._get_cached_metadata = lambda key: (
            {'contentRating': 'R'} if key == 'post:1' else eligible
        )

        scores = enhancer.enhance_scores(
            user_id='7',
            post_ids=[1, 2],
            base_scores=np.array([0.99, 0.5], dtype=np.float32),
            preferences=self.restricted,
        )
        self.assertEqual(scores[0], 0.0)
        self.assertGreater(scores[1], 0.0)
        self.assertEqual(enhancer.get_filtered_posts([1, 2], scores), [1])


class StageGateTest(unittest.TestCase):

    def service(self, metadata, vector):
        service = service_module.CoreRecommendationsService.__new__(
            service_module.CoreRecommendationsService
        )
        enhancer = types.SimpleNamespace(
            _get_cached_metadata=lambda key: metadata
        )
        service.metadata_enhancer = enhancer
        service._get_user_vector = lambda user_id: vector
        service.redis_client = MockRedis()
        return service

    def test_cold_user_selects_hybrid(self):
        metadata = {'more_info': {'likeCount': 0, 'saveCount': 0, 'interestWeights': {}}}
        gate = self.service(metadata, np.array([1.0, 0.0], dtype=np.float32))._stage_gate(
            '7', {'genreIds': [1, 2]}
        )
        self.assertEqual(gate['strategy'], 'hybrid')
        self.assertIn('positives_lt_10', gate['reasons'])
        self.assertIn('vector_degenerate', gate['reasons'])

    def test_warm_user_selects_ml(self):
        metadata = {'more_info': {
            'likeCount': 12, 'saveCount': 3,
            'interestWeights': {'comedy': 0.9, 'drama': 0.8, 'action': 0.7, 'scifi': 0.6, 'romance': 0.5},
        }}
        vector = np.ones(64, dtype=np.float32)
        service = self.service(metadata, vector)
        service._save_json_key(
            service._feedback_stage_key('7'),
            {'strategy': 'hybrid', 'passedAt': time.time() - 60},
        )
        gate = service._stage_gate('7', {'genreIds': []})
        self.assertEqual(gate['strategy'], 'ml')
        self.assertEqual(gate['reasons'], [])

    def test_feedback_summary_promotes_after_streak(self):
        service = self.service({}, np.ones(64, dtype=np.float32))
        summary = {
            'likedTmdbKeys': ['603:movie', '550:movie'],
            'dislikedTmdbKeys': ['1396:tv'],
            'feedbackVersion': 123,
            'positiveCount': 10,
            'genreCount': 5,
        }
        service.redis_client.setex(
            service._feedback_summary_key('7'), 3600,
            json.dumps(summary, separators=(',', ':')),
        )

        first = service._stage_gate('7', {})
        self.assertEqual(first['strategy'], 'hybrid')
        self.assertEqual(first['reasons'], [])
        self.assertEqual(first['feedbackSource'], 'summary')

        service._save_json_key(
            service._feedback_stage_key('7'),
            {'strategy': 'hybrid', 'passedAt': time.time() - 60},
        )
        second = service._stage_gate('7', {})
        self.assertEqual(second['strategy'], 'ml')
        self.assertEqual(second['reasons'], [])


class TelemetryTest(unittest.TestCase):

    def test_snapshot_aggregates_health_signals(self):
        telemetry = service_module.RecommendationTelemetry()
        telemetry.record({
            'rankingStrategy': 'hybrid', 'fallback': 'ml-vector-topup',
            'zeroScoreInTopN': True, 'supplyShortfall': True, 'engineEmpty': False,
        })
        telemetry.record({
            'rankingStrategy': 'hybrid', 'engineEmpty': True,
        })
        snapshot = telemetry.snapshot()
        self.assertEqual(snapshot['totalRequests'], 2)
        self.assertEqual(snapshot['byStrategy']['hybrid'], 2)
        self.assertEqual(snapshot['fallbacks']['ml-vector-topup'], 1)
        self.assertEqual(snapshot['zeroScoreRequests'], 1)
        self.assertEqual(snapshot['supplyShortfallRequests'], 1)
        self.assertEqual(snapshot['emptyRequests'], 1)


class HybridParityTest(unittest.TestCase):

    def setUp(self):
        self.enhancer = MetadataEnhancer('http://spring', MockRedis())
        self.enhancer.velocity_boost_enabled = False
        self.enhancer.avoided_signal_penalty_enabled = False
        self.enhancer.preferred_genres_enabled = False
        self.enhancer.avoid_genres_enabled = False
        self.enhancer.tracking_signal_enabled = False
        eligible = {'contentRating': 'G', 'voteAverage': 8.0, 'voteCount': 100}
        self.enhancer._get_cached_metadata = lambda key: (
            {'contentRating': 'R'} if key == 'post:1' else eligible
        )
        self.base_scores = np.array([0.99, 0.5], dtype=np.float32)

    def test_hybrid_skips_ml_hard_filters_already_applied_by_preview(self):
        scores = self.enhancer.enhance_scores(
            user_id='7', post_ids=[1, 2], base_scores=self.base_scores,
            preferences=normalize_preferences({'contentRatingAge': 13}),
            skip_hard_filters=True,
        )
        self.assertGreater(scores[0], 0.0)
        self.assertGreater(scores[1], 0.0)

    def test_default_path_still_hard_filters(self):
        scores = self.enhancer.enhance_scores(
            user_id='7', post_ids=[1, 2], base_scores=self.base_scores,
            preferences=normalize_preferences({'contentRatingAge': 13}),
        )
        self.assertEqual(scores[0], 0.0)
        self.assertGreater(scores[1], 0.0)


class _StubPoolCache:
    def load_cursor(self, *args, **kwargs):
        return {'cursor': None, 'highQualityCursor': None}


class HybridSupplyTest(unittest.TestCase):

    def setUp(self):
        self.service = service_module.CoreRecommendationsService.__new__(
            service_module.CoreRecommendationsService
        )
        self.service.current_jwt_token = None
        self.service._update_jwt_token = lambda token: None
        self.service.pool_enabled = False
        self.service._cursor_lock = threading.Lock()
        self.service._pool_fingerprints = {}
        self.service.cursor_tracker = {}
        self.service.pool_cache = _StubPoolCache()
        vector = np.array([1.0, 0.0], dtype=np.float32)
        self.service._get_user_vector = lambda user_id: vector
        self.service._fetch_fresh_candidates = lambda **kwargs: {
            'vectors': {1: vector}, 'candidates': [], 'distribution': {},
            'hasMore': False, 'nextCursor': None,
        }
        self.service._score_candidates = lambda **kwargs: {
            'scored_posts': [(1, 0.5)], 'base_scores': {1: 0.5},
            'enhanced_scores': {1: 0.5}, 'rl_actions': [],
        }

        def _must_not_leak(**kwargs):
            raise AssertionError('hybrid must never top up from the ALL pool')

        self.service.get_post_recommendations = _must_not_leak

    def test_short_preview_pool_returns_supply_shortfall_without_all_pool_leak(self):
        result = self.service.get_hybrid_recommendations(
            user_id='7', limit=10, include_explanations=False, raw_preferences={}
        )
        self.assertEqual(result['rankingStrategy'], 'hybrid')
        self.assertIsNone(result['fallback'])
        self.assertTrue(result['supplyShortfall'])
        self.assertEqual(result['postIds'], [1])
        self.assertFalse(result['hasMore'])


class _ExhaustionPoolCache:
    def __init__(self):
        self.cleared = 0

    def load_cursor(self, *args, **kwargs):
        return {'cursor': None, 'highQualityCursor': None}

    def save_cursor(self, *args, **kwargs):
        return None

    def pull_candidates(self, *args, **kwargs):
        return {}

    def clear_shown(self, *args, **kwargs):
        self.cleared += 1

    def mark_shown(self, *args, **kwargs):
        return None

    def invalidate(self, *args, **kwargs):
        return None


class PoolExhaustionFlagTest(unittest.TestCase):

    def _service(self):
        service = service_module.CoreRecommendationsService.__new__(
            service_module.CoreRecommendationsService
        )
        service.current_jwt_token = None
        service._update_jwt_token = lambda token: None
        service.pool_enabled = True
        service.social_context_enabled = False
        service.social_vector_max_weight = 0.35
        service.social_min_friends = 3
        service._cursor_lock = threading.Lock()
        service._pool_fingerprints = {}
        service.cursor_tracker = {}
        service.pool_cache = _ExhaustionPoolCache()
        vector = np.array([1.0, 0.0], dtype=np.float32)
        service._get_user_vector = lambda user_id: vector
        service.metadata_enhancer = types.SimpleNamespace(
            filter_hard_rejected=lambda *args, **kwargs: []
        )
        service._score_candidates = lambda **kwargs: {
            'scored_posts': [(1, 0.5)], 'base_scores': {1: 0.5},
            'enhanced_scores': {1: 0.5}, 'rl_actions': [],
        }
        service._generate_explanations = lambda **kwargs: []
        service._inject_social_candidates = lambda *args, **kwargs: set()
        def fetch(**kwargs):
            # Empty while the seen set is intact; after clear_shown the same
            # catalog becomes visible again and is served as a rotated repeat.
            if service.pool_cache.cleared == 0:
                return {
                    'vectors': {}, 'candidates': [], 'distribution': {},
                    'hasMore': False, 'nextCursor': None,
                    'nextHighQualityCursor': None,
                }
            return {
                'vectors': {1: vector}, 'candidates': [], 'distribution': {},
                'hasMore': False, 'nextCursor': None,
                'nextHighQualityCursor': None,
            }
        service._fetch_fresh_candidates = fetch
        return service

    def test_hybrid_marks_pool_exhausted_when_rotation_restarts(self):
        service = self._service()
        result = service.get_hybrid_recommendations(
            user_id='7', limit=10, include_explanations=False, raw_preferences={}
        )
        self.assertTrue(result['poolExhausted'])
        self.assertEqual(result['postIds'], [1])
        self.assertEqual(service.pool_cache.cleared, 1)

    def test_post_marks_pool_exhausted_when_rotation_restarts(self):
        service = self._service()
        # Post path calls blend_user_vector and social metadata; patch the
        # non-essential social branch result shape.
        service._fetch_social_context = lambda *args, **kwargs: None
        result = service.get_post_recommendations(
            user_id='7', limit=10, include_explanations=False, preferences={}
        )
        self.assertTrue(result['poolExhausted'])
        self.assertEqual(result['postIds'], [1])
        self.assertEqual(service.pool_cache.cleared, 1)


if __name__ == '__main__':
    unittest.main()
