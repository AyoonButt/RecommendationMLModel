"""
Normalized onboarding preference contract for the recommendation service.

The backend sends one explicit ``preferences`` object on every recommendation
request. Flask does not validate JSON automatically, so this module performs the
normalization itself. Missing/malformed values always degrade to the
unrestricted default; only ONLY_SELECTED ever becomes a hard original-language
constraint, and genre/vibe signals remain soft ranking signals.
"""

import hashlib
import json
import math
from datetime import date
from typing import Any, Dict, List, Optional

import numpy as np

ANY = "ANY"
PREFER_SELECTED = "PREFER_SELECTED"
ONLY_SELECTED = "ONLY_SELECTED"
_ALLOWED_LANGUAGE_PREFERENCES = {ANY, PREFER_SELECTED, ONLY_SELECTED}
_MOVIE_RUNTIME_MAX = 300
_TV_RUNTIME_MAX = 90


def _string(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _bare_language(value: Any) -> str:
    return _string(value).lower().split("-", 1)[0]


def _region(value: Any) -> str:
    return _string(value).upper()


def _date(value: Any) -> str:
    text = _string(value)
    if not text or text.lower() == "null":
        return ""
    if text.upper() == "CURRENT":
        return date.today().isoformat()
    try:
        return date.fromisoformat(text).isoformat()
    except (TypeError, ValueError):
        return ""


def _int(value: Any, *, low: int, high: int, default: Optional[int] = None) -> Optional[int]:
    if isinstance(value, bool) or value is None:
        return default
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    if parsed < low or parsed > high:
        return default
    return parsed


def _positive_ids(value: Any) -> List[int]:
    if not isinstance(value, (list, tuple, set)):
        return []
    result: List[int] = []
    seen = set()
    for item in value:
        if isinstance(item, bool):
            continue
        try:
            parsed = int(item)
        except (TypeError, ValueError):
            continue
        if parsed > 0 and parsed not in seen:
            seen.add(parsed)
            result.append(parsed)
    return result


def normalize_anchor_neighborhood(value: Any) -> Dict[str, float]:
    """Validate backend-resolved anchor neighbor weights ("tmdbId:type" -> 0..1)."""
    if not isinstance(value, dict):
        return {}
    result: Dict[str, float] = {}
    for raw_key, raw_weight in value.items():
        keys = _feedback_keys([raw_key])
        if not keys:
            continue
        try:
            weight = float(raw_weight)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(weight) or weight <= 0.0:
            continue
        result[keys[0]] = min(1.0, max(0.0, weight))
    ordered = sorted(result.items(), key=lambda item: (-item[1], item[0]))[:200]
    return dict(ordered)


def _feedback_keys(value: Any) -> List[str]:
    if not isinstance(value, (list, tuple, set)):
        return []
    result: List[str] = []
    seen = set()
    for item in value:
        if not isinstance(item, str):
            continue
        key = item.strip().lower()
        parts = key.split(":", 1)
        if len(parts) != 2 or parts[1] not in ("movie", "tv"):
            continue
        try:
            tmdb_id = int(parts[0])
        except (TypeError, ValueError):
            continue
        if tmdb_id <= 0:
            continue
        canonical = f"{tmdb_id}:{parts[1]}"
        if canonical not in seen:
            seen.add(canonical)
            result.append(canonical)
    return sorted(result)[:200]


# Virtual genre ids (9001+) are backend-defined taste categories TMDB does
# not mark as genres (Anime, K-Drama, ...); see backend VirtualGenres.kt.
VIRTUAL_GENRE_IDS = {9001,9002,9003,9004,9005,9006,9007,9008,9009,9010,9011,9013,9015}  # 9012 Superhero scrapped; 9014 Holiday dropped


def _virtual_genres(value: Any) -> List[int]:
    return [gid for gid in _positive_ids(value) if gid in VIRTUAL_GENRE_IDS]


def _nonnegative_int(value: Any, *, default: int = 0, high: int = 10000) -> int:
    parsed = _int(value, low=0, high=high, default=default)
    return parsed if parsed is not None else default


def _first(raw: Dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in raw:
            return raw[key]
    return None


def normalize_preferences(raw: Any) -> Dict[str, Any]:
    """Return a safe, explicit preference shape suitable for ranking and caching."""
    data: Dict[str, Any] = raw if isinstance(raw, dict) else {}

    language = _bare_language(_first(data, "language", "lang"))
    region = _region(_first(data, "region"))
    requested = _string(_first(data, "contentLanguagePreference", "content_language_preference"))
    preference = requested if requested in _ALLOWED_LANGUAGE_PREFERENCES else ANY
    # A hard/soft language signal without a selected language is meaningless.
    if not language and preference != ANY:
        preference = ANY

    return {
        "language": language,
        "region": region,
        "contentLanguagePreference": preference,
        "onlySelectedLanguage": preference == ONLY_SELECTED,
        "preferSelectedLanguage": preference == PREFER_SELECTED,
        "oldestDate": _date(_first(data, "oldestDate", "oldest_date")),
        "recentDate": _date(_first(data, "recentDate", "recent_date")),
        "minMovie": _int(_first(data, "minMovie", "min_movie"), low=1, high=_MOVIE_RUNTIME_MAX),
        "maxMovie": _int(_first(data, "maxMovie", "max_movie"), low=1, high=_MOVIE_RUNTIME_MAX),
        "minTV": _int(_first(data, "minTV", "min_tv"), low=1, high=_TV_RUNTIME_MAX),
        "maxTV": _int(_first(data, "maxTV", "max_tv"), low=1, high=_TV_RUNTIME_MAX),
        "subscriptions": _positive_ids(_first(data, "subscriptions")),
        "genreIds": _positive_ids(_first(data, "genreIds", "genre_ids")),
        "virtualGenres": _virtual_genres(_first(data, "virtualGenres", "virtual_genres")),
        "avoidGenreIds": _positive_ids(_first(data, "avoidGenreIds", "avoid_genre_ids")),
        "softAvoidGenreIds": _positive_ids(_first(data, "softAvoidGenreIds", "soft_avoid_genre_ids")),
        "contentRatingAge": _int(
            _first(data, "contentRatingAge", "content_rating_age"),
            low=0,
            high=99,
            default=99,
        ),
        "excludedTmdbIds": _positive_ids(_first(data, "excludedTmdbIds", "excluded_tmdb_ids")),
        "likedTmdbKeys": _feedback_keys(_first(data, "likedTmdbKeys", "liked_tmdb_keys")),
        "dislikedTmdbKeys": _feedback_keys(_first(data, "dislikedTmdbKeys", "disliked_tmdb_keys")),
        "anchorTmdbKeys": _feedback_keys(_first(data, "anchorTmdbKeys", "anchor_tmdb_keys")),
        "feedbackVersion": _nonnegative_int(
            _first(data, "feedbackVersion", "feedback_version"), high=2**63 - 1
        ),
        "positiveCount": _nonnegative_int(_first(data, "positiveCount", "positive_count")),
        "genreCount": _nonnegative_int(_first(data, "genreCount", "genre_count")),
    }


# Fingerprint inputs = the user's TASTE CONTROLS only (settings/onboarding).
# Volatile feedback state (user vector, liked/disliked keys, feedback counters)
# is deliberately excluded: it changes after nearly every interaction, which
# re-keys the rotation cursor/shown-set and made the feed re-serve the same top
# page forever for fresh accounts ("same recommendations over and over").
# Rotation now resets only when the user's taste inputs actually change.
_FINGERPRINT_FIELDS = (
    'contentRatingAge', 'language', 'region', 'contentLanguagePreference',
    'genreIds', 'virtualGenres', 'avoidGenreIds', 'softAvoidGenreIds', 'excludedTmdbIds',
    'subscriptions', 'oldestDate', 'recentDate', 'minMovie', 'maxMovie', 'minTV', 'maxTV',
    'anchorTmdbKeys',
)

_FINGERPRINT_ID_FIELDS = (
    'genreIds', 'virtualGenres', 'avoidGenreIds', 'softAvoidGenreIds', 'excludedTmdbIds',
    'subscriptions', 'anchorTmdbKeys',
)


def compute_preference_fingerprint(preferences: Any,
                                   user_vector: Optional[np.ndarray] = None) -> str:
    """Deterministic cache key fragment for normalized preferences.

    `user_vector` is accepted for call-site compatibility but is intentionally
    NOT part of the key — see _FINGERPRINT_FIELDS. The vector is a scoring
    input that is EMA-updated by interactions; folding it into pagination/pool
    identity reset the rotation cursor after every scroll.
    """
    normalized = normalize_preferences(preferences)
    payload = {key: normalized.get(key) for key in _FINGERPRINT_FIELDS}
    for key in _FINGERPRINT_ID_FIELDS:
        payload[key] = sorted(payload[key] or [])

    canonical = json.dumps(payload, sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(canonical.encode('utf-8')).hexdigest()[:16]


def unrestricted_preferences() -> Dict[str, Any]:
    """Same default the backend emits when no onboarding answer was supplied."""
    return normalize_preferences({})
