"""NumPy-based vector similarity scoring for recommendations.

The deployed recommendation path compares the 64-dimensional user and post
vectors built by the Spring API. No neural model or checkpoint is required.

Scoring uses raw cosine similarity (range [-1, 1]) with optional candidate
boosts. Negative feedback is handled upstream by the Spring API (hard exclusion
of dismissed IDs) and by AvoidedSignalTracker (genre/cast soft penalties).
"""

import logging
from typing import Dict, List, Optional

import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
)
logger = logging.getLogger("vector-scorer")


def compute_scores(user_embeddings: np.ndarray, post_embeddings: np.ndarray,
                   content_type: str = "posts", candidates: Optional[List[Dict]] = None) -> np.ndarray:
    """Compute raw cosine similarity scores with optional candidate boosts.

    Args:
        user_embeddings: User vectors of shape (batch_size, embedding_dim).
        post_embeddings: Post vectors of shape (num_posts, embedding_dim).
        content_type: Content type ("posts" or "trailers").
        candidates: Optional candidate metadata used for score boosts.

    Returns:
        Scores of shape (batch_size, num_posts) as raw cosine similarity
        in the [-1, 1] range. Wider spread than the old [0.5, 1.0] mapping
        gives heuristics and RL less dominance over ranking.
    """
    user_embeddings = np.asarray(user_embeddings, dtype=np.float64)
    post_embeddings = np.asarray(post_embeddings, dtype=np.float64)

    user_norm = np.linalg.norm(user_embeddings, axis=1, keepdims=True)
    post_norm = np.linalg.norm(post_embeddings, axis=1, keepdims=True)

    user_embeddings_normalized = user_embeddings / np.maximum(user_norm, 1e-8)
    post_embeddings_normalized = post_embeddings / np.maximum(post_norm, 1e-8)

    base_scores = np.matmul(user_embeddings_normalized, post_embeddings_normalized.T)

    if candidates:
        return _apply_candidate_boosts(base_scores, candidates, content_type)

    return base_scores


def _apply_candidate_boosts(scores: np.ndarray, candidates: List[Dict], content_type: str) -> np.ndarray:
    """Apply score boosts based on candidate metadata."""
    enhanced_scores = scores.copy()

    for i in range(scores.shape[1]):
        if i < len(candidates):
            candidate = candidates[i]
            candidate_type = candidate.get('candidateType', '')
            source = candidate.get('source', '')
            original_score = candidate.get('score', 1.0)
            boost_factor = _get_candidate_boost_factor(
                candidate_type, source, content_type, original_score
            )

            for j in range(scores.shape[0]):
                enhanced_scores[j, i] *= boost_factor

    return np.clip(enhanced_scores, -1.0, 1.0)


def _get_candidate_boost_factor(candidate_type: str, source: str,
                                content_type: str, original_score: float) -> float:
    """Calculate a boost factor from candidate metadata."""
    boost_factor = 1.0

    type_boosts = {
        'NEW_HIGH_QUALITY': 1.15,
        'NEW_HIGH_QUALITY_TRAILERS': 1.15,
        'CURSOR_BASED': 1.05,
        'CURSOR_BASED_TRAILERS': 1.05,
        'STRATIFIED_PRIMARY': 1.10,
        'CROSS_LANGUAGE': 0.95,
        'EMERGENCY_FALLBACK': 0.85,
        'EMERGENCY_FALLBACK_TRAILERS': 0.85
    }

    boost_factor *= type_boosts.get(candidate_type, 1.0)

    source_boosts = {
        'PRIMARY': 1.05,
        'NEW_HIGH_QUALITY': 1.10,
        'FALLBACK': 0.95
    }

    boost_factor *= source_boosts.get(source, 1.0)

    if original_score > 1.2:
        boost_factor *= 1.08
    elif original_score > 1.0:
        boost_factor *= 1.03
    elif original_score < 0.8:
        boost_factor *= 0.95

    if content_type == "trailers" and "TRAILER" in candidate_type:
        boost_factor *= 1.05

    return boost_factor
