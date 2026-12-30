#!/usr/bin/env python3
"""Unit coverage for anchor-title similarity signals in the ML layer."""

import sys
import unittest

sys.path.insert(0, 'shared/components')

from PreferenceNormalizer import (
    compute_preference_fingerprint,
    normalize_anchor_neighborhood,
    normalize_preferences,
)
from MetadataEnhancer import _anchor_similarity_multiplier, _post_tmdb_key


class AnchorSimilarityTest(unittest.TestCase):

    def test_neighbor_weights_are_validated_clamped_and_ordered(self):
        weights = normalize_anchor_neighborhood({
            '11031:movie': 2.0,
            'bad-key': 0.9,
            '496:movie': -0.5,
            '83631:tv': 0.4,
            '2306:tv': 'not-a-number',
        })
        self.assertEqual(weights, {'11031:movie': 1.0, '83631:tv': 0.4})

    def test_anchor_keys_are_normalized_and_fingerprinted(self):
        normalized = normalize_preferences({
            'anchor_tmdb_keys': ['11031:movie', 'bad', '496:movie'],
        })
        self.assertEqual(normalized['anchorTmdbKeys'], ['11031:movie', '496:movie'])
        with_anchor = compute_preference_fingerprint(normalized)
        without_anchor = compute_preference_fingerprint(normalize_preferences({}))
        self.assertNotEqual(with_anchor, without_anchor)

    def test_anchor_multiplier_matches_tmdb_key_and_is_bounded(self):
        meta = {'tmdbId': 11031, 'type': 'movie'}
        self.assertEqual(_post_tmdb_key(meta), '11031:movie')
        self.assertAlmostEqual(
            _anchor_similarity_multiplier(meta, {'11031:movie': 1.0}), 1.25, places=4
        )
        self.assertAlmostEqual(
            _anchor_similarity_multiplier(meta, {'11031:movie': 0.4}), 1.10, places=4
        )
        self.assertEqual(_anchor_similarity_multiplier(meta, {'83631:tv': 1.0}), 1.0)
        self.assertEqual(_anchor_similarity_multiplier({'type': 'movie'}, {'1:movie': 1.0}), 1.0)


if __name__ == '__main__':
    unittest.main()
