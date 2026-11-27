import os
import sys
import unittest

import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'shared', 'components'))

from SocialContextProcessor import (
    blend_user_vector,
    select_social_candidates,
    compute_social_boost,
    enforce_social_diversity,
)


def make_context(friend_count=10, confidence=0.8, vector=None, candidates=None, success=True):
    return {
        "success": success,
        "friendCount": friend_count,
        "confidence": confidence,
        "socialVector": vector if vector is not None else [1.0] * 64,
        "candidates": candidates or [],
    }


class BlendUserVectorTest(unittest.TestCase):
    def setUp(self):
        self.user_vector = np.zeros(64, dtype=np.float32)
        self.user_vector[0] = 1.0

    def test_missing_context_falls_back(self):
        result, meta = blend_user_vector(self.user_vector, None)
        self.assertFalse(meta["applied"])
        np.testing.assert_array_equal(result, self.user_vector)

    def test_unsuccessful_context_falls_back(self):
        result, meta = blend_user_vector(self.user_vector, make_context(success=False))
        self.assertFalse(meta["applied"])
        np.testing.assert_array_equal(result, self.user_vector)

    def test_too_few_friends_falls_back(self):
        result, meta = blend_user_vector(self.user_vector, make_context(friend_count=2), min_friends=3)
        self.assertFalse(meta["applied"])
        self.assertEqual(meta["friendCount"], 2)
        np.testing.assert_array_equal(result, self.user_vector)

    def test_dimension_mismatch_falls_back(self):
        result, meta = blend_user_vector(self.user_vector, make_context(vector=[1.0] * 32))
        self.assertFalse(meta["applied"])
        np.testing.assert_array_equal(result, self.user_vector)

    def test_zero_social_vector_falls_back(self):
        result, meta = blend_user_vector(self.user_vector, make_context(vector=[0.0] * 64))
        self.assertFalse(meta["applied"])
        np.testing.assert_array_equal(result, self.user_vector)

    def test_valid_blend_is_capped_and_normalized(self):
        social = np.zeros(64)
        social[1] = 1.0
        result, meta = blend_user_vector(
            self.user_vector, make_context(vector=social.tolist()), max_weight=0.35
        )
        self.assertTrue(meta["applied"])
        self.assertLessEqual(meta["blendWeight"], 0.35)
        self.assertAlmostEqual(float(np.linalg.norm(result)), 1.0, places=5)
        self.assertEqual(result.dtype, np.float32)
        self.assertGreater(result[1], 0.0)
        self.assertGreater(result[0], result[1])

    def test_confidence_scales_weight(self):
        _, low = blend_user_vector(self.user_vector, make_context(confidence=0.2), max_weight=0.35)
        _, high = blend_user_vector(self.user_vector, make_context(confidence=1.0), max_weight=0.35)
        self.assertLess(low["blendWeight"], high["blendWeight"])
        self.assertAlmostEqual(high["blendWeight"], 0.35, places=4)

    def test_zero_confidence_falls_back(self):
        result, meta = blend_user_vector(self.user_vector, make_context(confidence=0.0))
        self.assertFalse(meta["applied"])
        np.testing.assert_array_equal(result, self.user_vector)


class SelectSocialCandidatesTest(unittest.TestCase):
    def setUp(self):
        self.existing = {1: np.ones(64, dtype=np.float32)}
        self.candidates = [
            {"postId": 1, "vector": [0.5] * 64, "friendLikeCount": 2},
            {"postId": 2, "vector": [0.5] * 64, "friendLikeCount": 3, "friendSaveCount": 1,
             "maxAlignment": 0.9, "sourceUserIds": [11, 27, 33, 44]},
            {"postId": 3, "vector": None},
            {"postId": 4, "vector": [0.5] * 32},
            {"postId": 5, "vector": [0.2] * 64, "friendViewCount": 4},
        ]

    def test_skips_duplicates_missing_and_mismatched_vectors(self):
        additions, meta = select_social_candidates(
            make_context(candidates=self.candidates), self.existing, None, 10
        )
        self.assertEqual(set(additions.keys()), {2, 5})
        self.assertEqual([m["postId"] for m in meta], [2, 5])

    def test_cap_limits_injections(self):
        additions, meta = select_social_candidates(
            make_context(candidates=self.candidates), self.existing, None, 1
        )
        self.assertEqual(len(additions), 1)
        self.assertEqual(len(meta), 1)

    def test_shown_filter_removes_candidates_and_metadata(self):
        shown_filter = lambda vecs: {pid: v for pid, v in vecs.items() if pid != 2}
        additions, meta = select_social_candidates(
            make_context(candidates=self.candidates), self.existing, shown_filter, 10
        )
        self.assertEqual(set(additions.keys()), {5})
        self.assertEqual([m["postId"] for m in meta], [5])

    def test_metadata_shape(self):
        _, meta = select_social_candidates(
            make_context(candidates=self.candidates), self.existing, None, 10
        )
        details = meta[0]["metadata"]["sourceDetails"]
        self.assertTrue(details["isSocialCandidate"])
        self.assertEqual(details["friendLikeCount"], 3)
        self.assertEqual(details["friendSaveCount"], 1)
        self.assertEqual(details["maxAlignment"], 0.9)
        self.assertEqual(details["sourceUserIds"], [11, 27, 33])

    def test_empty_context_returns_empty(self):
        additions, meta = select_social_candidates(None, self.existing, None, 10)
        self.assertEqual(additions, {})
        self.assertEqual(meta, [])


class ComputeSocialBoostTest(unittest.TestCase):
    def test_no_details_no_boost(self):
        self.assertEqual(compute_social_boost(None), 1.0)
        self.assertEqual(compute_social_boost({}), 1.0)

    def test_zero_engagement_no_boost(self):
        self.assertEqual(compute_social_boost({"friendViewCount": 0}), 1.0)

    def test_boost_is_capped(self):
        details = {"friendSaveCount": 100, "friendLikeCount": 100, "maxAlignment": 1.0}
        self.assertAlmostEqual(compute_social_boost(details, cap=0.10), 1.10, places=6)

    def test_more_engagement_means_more_boost(self):
        low = compute_social_boost({"friendLikeCount": 1})
        high = compute_social_boost({"friendSaveCount": 3})
        self.assertGreater(high, low)
        self.assertGreater(low, 1.0)

    def test_alignment_increases_boost(self):
        base = {"friendLikeCount": 2}
        low = compute_social_boost(dict(base, maxAlignment=0.1))
        high = compute_social_boost(dict(base, maxAlignment=0.9))
        self.assertGreater(high, low)

    def test_zero_cap_disables_boost(self):
        self.assertEqual(compute_social_boost({"friendSaveCount": 5}, cap=0.0), 1.0)


class EnforceSocialDiversityTest(unittest.TestCase):
    def test_no_social_ids_unchanged(self):
        self.assertEqual(enforce_social_diversity([1, 2, 3], set()), [1, 2, 3])

    def test_caps_consecutive_social_items(self):
        result = enforce_social_diversity([1, 2, 3, 4, 5], {1, 2, 3, 5}, max_consecutive=2)
        self.assertEqual(result, [1, 2, 4, 3, 5])

    def test_all_social_tail_keeps_order(self):
        result = enforce_social_diversity([1, 2, 3, 4], {1, 2, 3, 4}, max_consecutive=2)
        self.assertEqual(result, [1, 2, 3, 4])

    def test_non_social_relative_order_preserved(self):
        result = enforce_social_diversity([1, 2, 3, 10, 4, 20], {1, 2, 3, 4}, max_consecutive=2)
        non_social = [pid for pid in result if pid in {10, 20}]
        self.assertEqual(non_social, [10, 20])

    def test_no_more_than_cap_consecutive_when_possible(self):
        ids = [1, 2, 3, 4, 10, 20, 30]
        result = enforce_social_diversity(ids, {1, 2, 3, 4}, max_consecutive=2)
        consecutive = 0
        for pid in result:
            consecutive = consecutive + 1 if pid in {1, 2, 3, 4} else 0
            self.assertLessEqual(consecutive, 2)

    def test_permutation_only(self):
        ids = [1, 2, 3, 4, 5, 6]
        result = enforce_social_diversity(ids, {1, 2, 3}, max_consecutive=2)
        self.assertEqual(sorted(result), sorted(ids))


if __name__ == '__main__':
    unittest.main()
