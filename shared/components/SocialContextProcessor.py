"""Pure helpers for integrating followed-user social context into core ranking.

All functions are side-effect free so they can be unit tested without Flask,
Redis, or the Spring API. Social signals use first-party app engagement only.
"""

import logging
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np

logger = logging.getLogger("social-context-processor")


def blend_user_vector(user_vector: np.ndarray,
                      social_context: Optional[Dict[str, Any]],
                      max_weight: float = 0.35,
                      min_friends: int = 3) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Blend a followed-user taste vector into the personal user vector.

    Returns (vector, metadata). Falls back to the untouched personal vector
    when social context is missing, too small, or degenerate.
    """
    meta = {"applied": False, "blendWeight": 0.0, "friendCount": 0}
    if user_vector is None or not social_context:
        return user_vector, meta
    if not social_context.get("success", False):
        return user_vector, meta

    friend_count = int(social_context.get("friendCount", 0) or 0)
    meta["friendCount"] = friend_count

    raw_vector = social_context.get("socialVector") or []
    if friend_count < min_friends or len(raw_vector) != user_vector.shape[0]:
        return user_vector, meta

    social_vector = np.asarray(raw_vector, dtype=np.float64)
    social_norm = np.linalg.norm(social_vector)
    if social_norm <= 1e-8:
        return user_vector, meta

    confidence = float(social_context.get("confidence", 0.0) or 0.0)
    confidence = min(max(confidence, 0.0), 1.0)
    beta = min(max_weight * confidence, max_weight)
    if beta <= 0.0:
        return user_vector, meta

    blended = (1.0 - beta) * user_vector.astype(np.float64) + beta * (social_vector / social_norm)
    blended_norm = np.linalg.norm(blended)
    if blended_norm <= 1e-8:
        return user_vector, meta
    blended = blended / blended_norm

    meta["applied"] = True
    meta["blendWeight"] = round(float(beta), 4)
    return blended.astype(user_vector.dtype), meta


def select_social_candidates(social_context: Optional[Dict[str, Any]],
                             existing_vectors: Dict[int, np.ndarray],
                             shown_filter: Optional[Callable[[Dict[int, np.ndarray]], Dict[int, np.ndarray]]],
                             max_candidates: int,
                             expected_dim: int = 64) -> Tuple[Dict[int, np.ndarray], List[Dict[str, Any]]]:
    """Pick friend-engaged posts to inject into the candidate pool.

    Skips duplicates and dimension mismatches, applies the shown-post filter,
    and caps the number of injected candidates. Returns (vectors, metadata).
    """
    if not social_context or max_candidates <= 0:
        return {}, []

    additions: Dict[int, np.ndarray] = {}
    meta_entries: List[Dict[str, Any]] = []

    for candidate in social_context.get("candidates") or []:
        post_id = candidate.get("postId")
        raw_vector = candidate.get("vector")
        if post_id is None or not raw_vector:
            continue
        post_id = int(post_id)
        if post_id in existing_vectors or post_id in additions:
            continue
        vector = np.asarray(raw_vector, dtype=np.float32)
        if vector.ndim != 1 or vector.shape[0] != expected_dim:
            continue

        additions[post_id] = vector
        meta_entries.append({
            "postId": post_id,
            "metadata": {
                "sourceDetails": {
                    "isSocialCandidate": True,
                    "friendLikeCount": int(candidate.get("friendLikeCount", 0) or 0),
                    "friendSaveCount": int(candidate.get("friendSaveCount", 0) or 0),
                    "friendViewCount": int(candidate.get("friendViewCount", 0) or 0),
                    "maxAlignment": float(candidate.get("maxAlignment", 0.5) or 0.5),
                    "sourceUserIds": [int(uid) for uid in (candidate.get("sourceUserIds") or [])][:3],
                }
            }
        })
        if len(additions) >= max_candidates:
            break

    if shown_filter is not None and additions:
        additions = shown_filter(additions)
        meta_entries = [entry for entry in meta_entries if entry["postId"] in additions]

    return additions, meta_entries


def compute_social_boost(source_details: Optional[Dict[str, Any]], cap: float = 0.10) -> float:
    """Capped multiplicative boost from followed-user engagement (app data only)."""
    if not source_details or cap <= 0:
        return 1.0

    likes = float(source_details.get("friendLikeCount", 0) or 0)
    saves = float(source_details.get("friendSaveCount", 0) or 0)
    views = float(source_details.get("friendViewCount", 0) or 0)
    engagement = saves * 1.0 + likes * 0.8 + views * 0.2
    if engagement <= 0:
        return 1.0

    alignment = float(source_details.get("maxAlignment", 0.5) or 0.5)
    alignment = min(max(alignment, 0.0), 1.0)
    signal = min(1.0, engagement / 5.0) * (0.5 + 0.5 * alignment)
    return 1.0 + min(cap, max(0.0, signal * cap))


def enforce_social_diversity(ranked_ids: List[int],
                             social_ids: Set[int],
                             max_consecutive: int = 2) -> List[int]:
    """Reorder-only guardrail: cap consecutive friend-sourced items.

    Swaps an over-limit social item with the next non-social item; scores are
    never modified. If only social items remain, the tail keeps its order.
    """
    ranked = list(ranked_ids)
    if not social_ids or max_consecutive < 1:
        return ranked

    result: List[int] = []
    consecutive = 0
    i = 0
    while i < len(ranked):
        post_id = ranked[i]
        is_social = post_id in social_ids
        if is_social and consecutive >= max_consecutive:
            j = i + 1
            while j < len(ranked) and ranked[j] in social_ids:
                j += 1
            if j >= len(ranked):
                result.extend(ranked[i:])
                return result
            ranked[i], ranked[j] = ranked[j], ranked[i]
            post_id = ranked[i]
            is_social = False
        consecutive = consecutive + 1 if is_social else 0
        result.append(post_id)
        i += 1
    return result
