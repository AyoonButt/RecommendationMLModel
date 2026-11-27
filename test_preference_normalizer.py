#!/usr/bin/env python3
"""
Regression: the ML recommender consumes the normalized onboarding preference
contract with safe defaults and the correct hard/soft semantics.
"""

import sys
import unittest

sys.path.insert(0, 'shared/components')

from PreferenceNormalizer import normalize_preferences, unrestricted_preferences
from MetadataEnhancer import (
    _preference_hard_reject,
    _preference_soft_multiplier,
    _with_request_preferences,
)


class PreferenceNormalizerTest(unittest.TestCase):

    def test_missing_and_invalid_values_are_unrestricted(self):
        self.assertEqual(unrestricted_preferences()['contentLanguagePreference'], 'ANY')
        normalized = normalize_preferences({
            'language': '',
            'contentLanguagePreference': 'SUBTITLES',
            'minMovie': -5,
            'maxMovie': 9999,
            'genreIds': [0, 3, 3, -1, 'not-an-id'],
            'contentRatingAge': 500,
        })
        self.assertEqual(normalized['contentLanguagePreference'], 'ANY')
        self.assertIsNone(normalized['minMovie'])
        self.assertIsNone(normalized['maxMovie'])
        self.assertEqual(normalized['genreIds'], [3])
        self.assertEqual(normalized['contentRatingAge'], 99)

    def test_snake_case_aliases_and_hard_language_are_normalized(self):
        normalized = normalize_preferences({
            'language': 'en-US',
            'region': 'us',
            'content_language_preference': 'ONLY_SELECTED',
            'oldest_date': 'null',
            'recent_date': '2026-01-02',
            'min_tv': 10,
            'excluded_tmdb_ids': [11, 22, 11],
        })
        self.assertEqual(normalized['language'], 'en')
        self.assertEqual(normalized['region'], 'US')
        self.assertEqual(normalized['contentLanguagePreference'], 'ONLY_SELECTED')
        self.assertTrue(normalized['onlySelectedLanguage'])
        self.assertEqual(normalized['oldestDate'], '')
        self.assertEqual(normalized['recentDate'], '2026-01-02')
        self.assertEqual(normalized['minTV'], 10)
        self.assertEqual(normalized['excludedTmdbIds'], [11, 22])

    def test_hard_language_without_language_degrades_to_any(self):
        normalized = normalize_preferences({'contentLanguagePreference': 'ONLY_SELECTED'})
        self.assertEqual(normalized['contentLanguagePreference'], 'ANY')
        self.assertFalse(normalized['onlySelectedLanguage'])

    def test_request_preferences_override_cached_user_metadata(self):
        user_meta = {
            'languageWeights': {'weights': {'fr': 1.0}},
            'subscribedProviders': [8],
            'recentDate': '1990-01-01',
        }
        any_prefs = normalize_preferences({'language': 'en'})
        effective = _with_request_preferences(user_meta, any_prefs)
        self.assertNotIn('languageWeights', effective)
        self.assertNotIn('subscribedProviders', effective)
        self.assertNotIn('recentDate', effective)
        # Original metadata is not mutated for later requests.
        self.assertEqual(user_meta['languageWeights']['weights'], {'fr': 1.0})

        only_prefs = normalize_preferences({
            'language': 'en', 'contentLanguagePreference': 'ONLY_SELECTED',
            'subscriptions': [5, 7], 'maxMovie': 120,
        })
        effective = _with_request_preferences(user_meta, only_prefs)
        self.assertEqual(effective['languageWeights']['weights'], {'en': 1.0})
        self.assertEqual(effective['subscribedProviders'], [5, 7])
        self.assertEqual(effective['maxMovie'], 120)

    def test_hard_rules_exclude_dismissed_avoided_and_wrong_original_language(self):
        prefs = normalize_preferences({
            'language': 'en',
            'contentLanguagePreference': 'ONLY_SELECTED',
            'avoidGenreIds': [27],
            'excludedTmdbIds': [99],
        })
        self.assertTrue(_preference_hard_reject(
            {'tmdbId': 99, 'categoricalFeatures': {'language': 'en'}}, prefs
        ))
        self.assertTrue(_preference_hard_reject(
            {'tmdbId': 1, 'genreIds': [27], 'categoricalFeatures': {'language': 'en'}}, prefs
        ))
        self.assertTrue(_preference_hard_reject(
            {'tmdbId': 1, 'categoricalFeatures': {'language': 'fr'}}, prefs
        ))
        # Missing original language cannot satisfy an explicit ONLY_SELECTED choice.
        self.assertTrue(_preference_hard_reject({'tmdbId': 1}, prefs))
        self.assertFalse(_preference_hard_reject(
            {'tmdbId': 1, 'originalLanguage': 'en-GB'}, prefs
        ))

    def test_soft_signals_rank_but_never_filter(self):
        prefs = normalize_preferences({
            'language': 'en',
            'contentLanguagePreference': 'PREFER_SELECTED',
            'genreIds': [35],
            'softAvoidGenreIds': [27],
        })
        matching = _preference_soft_multiplier(
            {'genreIds': [35], 'categoricalFeatures': {'language': 'en'}}, prefs
        )
        rejected = _preference_soft_multiplier(
            {'genreIds': [27], 'categoricalFeatures': {'language': 'fr'}}, prefs
        )
        self.assertGreater(matching, 1.0)
        self.assertLess(rejected, 1.0)
        self.assertFalse(_preference_hard_reject(
            {'tmdbId': 1, 'genreIds': [27], 'categoricalFeatures': {'language': 'fr'}}, prefs
        ))


if __name__ == '__main__':
    unittest.main()
