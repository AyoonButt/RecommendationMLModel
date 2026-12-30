"""
MetadataEnhancer: TMDB ToS Compliant Score Enhancement

This module enhances recommendation scores using ONLY behavioral data from the app.
TMDB data is used for:
- Boolean eligibility filtering (pass/fail, not score modification)
- Diversity reranking (reordering, not score modification)

ML features come ONLY from user behavior within the app (clicks, likes, saves, etc.).

Architecture:
    Vector cosine scoring → EligibilityFilter → BehavioralBoost → DiversityEnforcer → Final
                       ↑                                        ↑
                  TMDB (boolean)                           TMDB (reorder only)
"""

import time
import logging
import os
import threading
import requests
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from typing import List, Dict, Any, Optional, Tuple

# Shared executor for parallel metadata prefetch calls
_meta_executor = ThreadPoolExecutor(max_workers=4)

try:
    from EligibilityFilter import EligibilityFilter, create_eligibility_filter
    from DiversityEnforcer import DiversityEnforcer, create_diversity_enforcer
except ModuleNotFoundError:
    from .EligibilityFilter import EligibilityFilter, create_eligibility_filter
    from .DiversityEnforcer import DiversityEnforcer, create_diversity_enforcer
def _get_post_genre_names(post_meta: Dict) -> set:
    """Get genre names from post metadata (replaces text classification)."""
    return set(post_meta.get('genres', []))


# Request-supplied onboarding preferences override cached/derived metadata so a
# newly posted answer affects the very next recommendation request.
ONLY_SELECTED = "ONLY_SELECTED"
PREFER_SELECTED = "PREFER_SELECTED"

_RATING_AGE = {
    "G": 0, "TV-Y": 0, "TV-Y7": 7, "PG": 7, "TV-G": 0, "TV-Y7-FV": 7,
    "PG-13": 13, "TV-PG": 7, "T": 13, "R15+": 15, "R": 17, "TV-14": 13,
    "R18+": 18, "NC-17": 18, "TV-MA": 18,
}


def _first_value(post_meta: Dict, *keys: str) -> Any:
    for key in keys:
        if key in post_meta:
            return post_meta[key]
    return None


def _as_int_list(value: Any) -> List[int]:
    if value is None:
        return []
    if isinstance(value, str):
        value = value.split(',')
    if not isinstance(value, (list, tuple, set)):
        return []
    result = []
    for item in value:
        try:
            result.append(int(str(item).strip()))
        except (TypeError, ValueError):
            # Genre names are expected in `genres`; ignore non-numeric values here.
            continue
    return result


def _post_genre_ids(post_meta: Dict) -> List[int]:
    return _as_int_list(_first_value(post_meta, 'genreIds', 'genre_ids', 'genres'))


def _post_language(post_meta: Dict) -> str:
    categorical = post_meta.get('categoricalFeatures') or {}
    raw = _first_value(
        post_meta, 'originalLanguage', 'original_language',
        'language', 'languageCode', 'language_code'
    ) or categorical.get('language')
    return str(raw).strip().lower().split('-', 1)[0] if raw else ""


def _post_type(post_meta: Dict) -> str:
    raw = _first_value(post_meta, 'type', 'mediaType', 'media_type', 'postType')
    if not raw:
        raw = (post_meta.get('categoricalFeatures') or {}).get('type')
    return str(raw).strip().lower() if raw else ""


def _post_runtime(post_meta: Dict) -> Optional[int]:
    raw = _first_value(post_meta, 'runtime', 'duration')
    try:
        return int(raw) if raw is not None else None
    except (TypeError, ValueError):
        return None


def _post_release_year(post_meta: Dict) -> Optional[int]:
    raw = _first_value(post_meta, 'releaseDate', 'release_date')
    if raw:
        try:
            return int(str(raw)[:4])
        except (TypeError, ValueError):
            return None
    return None


# Virtual genres (backend VirtualGenres.kt, ids 9001+): predicate mirror using
# the same structured fields the backend SQL/Kotlin predicates use. Unknown
# type metadata never satisfies a type-specific category here; the backend
# re-checks after hydration with authoritative PostDto fields.
def _matches_virtual_genre(post_meta: Dict, virtual_id: int) -> bool:
    genres = set(_post_genre_ids(post_meta))
    lang = _post_language(post_meta)
    ptype = _post_type(post_meta)
    if virtual_id == 9001:  # Anime: East Asian animation
        return 16 in genres and lang in ('ja', 'zh', 'ko')
    if virtual_id == 9002:  # K-Drama
        return ptype == 'tv' and 18 in genres and lang == 'ko'
    if virtual_id == 9003:  # C-Drama
        return ptype == 'tv' and 18 in genres and lang == 'zh'
    if virtual_id == 9004:  # J-Drama
        return ptype == 'tv' and 18 in genres and lang == 'ja'
    if virtual_id == 9015:  # Asian Cinema: East Asian live-action movies
        return ptype == 'movie' and 16 not in genres and lang in ('ja', 'zh', 'ko')
    if virtual_id == 9005:  # Bollywood
        return ptype == 'movie' and lang == 'hi'
    if virtual_id == 9006:  # Tollywood
        return ptype == 'movie' and lang == 'te'
    if virtual_id == 9007:  # Kollywood
        return ptype == 'movie' and lang == 'ta'
    if virtual_id == 9008:  # Telenovela
        return ptype == 'tv' and lang == 'es' and bool(genres & {18, 10766})
    if virtual_id == 9009:  # Limited Series
        try:
            seasons = int(post_meta.get('numberOfSeasons'))
            episodes = int(post_meta.get('numberOfEpisodes'))
        except (TypeError, ValueError):
            return False
        return ptype == 'tv' and seasons == 1 and 1 <= episodes <= 12
    if virtual_id == 9010:  # Short Films
        runtime = _post_runtime(post_meta)
        return ptype == 'movie' and runtime is not None and runtime < 40
    if virtual_id == 9011:  # Classics
        year = _post_release_year(post_meta)
        return year is not None and year < 1980
    if virtual_id == 9013:  # Crime Documentaries
        return 99 in genres and 80 in genres
    return False


def _post_tmdb_id(post_meta: Dict) -> Optional[int]:
    raw = _first_value(post_meta, 'tmdbId', 'tmdb_id')
    try:
        return int(raw) if raw is not None else None
    except (TypeError, ValueError):
        return None


def _post_rating_age(post_meta: Dict) -> Optional[int]:
    raw = _first_value(post_meta, 'contentRatingAge', 'content_rating_age')
    if raw is not None:
        try:
            return int(str(raw).strip())
        except (TypeError, ValueError):
            pass
    rating = _first_value(post_meta, 'contentRating', 'content_rating')
    if isinstance(rating, str):
        return _RATING_AGE.get(rating.strip().upper())
    return None


def _post_provider_ids(post_meta: Dict) -> List[int]:
    return _as_int_list(_first_value(
        post_meta, 'providerIds', 'provider_ids',
        'availableProviders', 'available_providers'
    ))


def _with_request_preferences(user_meta: Optional[Dict], preferences: Optional[Dict]) -> Optional[Dict]:
    """Overlay request preferences onto cached user metadata without mutating it."""
    if not preferences:
        return user_meta

    result = dict(user_meta or {})
    preference = preferences.get('contentLanguagePreference', 'ANY')
    selected_language = preferences.get('language', '')
    if preference == ONLY_SELECTED and selected_language:
        # EligibilityFilter treats non-empty languageWeights as a hard filter.
        result['languageWeights'] = {'weights': {selected_language: 1.0}}
    else:
        # ANY and PREFER_SELECTED must never hard-filter by language.
        result.pop('languageWeights', None)

    subscriptions = preferences.get('subscriptions') or []
    if subscriptions:
        result['subscribedProviders'] = subscriptions
    else:
        result.pop('subscribedProviders', None)

    for key in ('oldestDate', 'recentDate', 'minMovie', 'maxMovie', 'minTV', 'maxTV'):
        value = preferences.get(key)
        if value in (None, ""):
            result.pop(key, None)
        else:
            result[key] = value
    return result


def _preference_hard_reject(post_meta: Dict, preferences: Optional[Dict]) -> bool:
    """Hard rules from the posted preference contract; unknown metadata is not a rejection."""
    if not preferences:
        return False

    if post_meta.get('tmdbId') in preferences.get('excludedTmdbIds', []) or \
            _post_tmdb_id(post_meta) in preferences.get('excludedTmdbIds', []):
        return True

    avoid = set(preferences.get('avoidGenreIds') or [])
    if avoid and set(_post_genre_ids(post_meta)) & avoid:
        return True

    if preferences.get('onlySelectedLanguage'):
        selected = preferences.get('language', '')
        post_language = _post_language(post_meta)
        # An explicit "only this original language" choice cannot be satisfied
        # when the original language is unknown; subtitles/dubs do not count.
        return not selected or post_language != selected

    max_age = preferences.get('contentRatingAge', 99)
    try:
        max_age = int(max_age)
    except (TypeError, ValueError):
        max_age = 99
    if max_age < 99:
        content_age = _post_rating_age(post_meta)
        if content_age is None or content_age > max_age:
            return True

    subscriptions = set(preferences.get('subscriptions') or [])
    providers = _post_provider_ids(post_meta)
    if subscriptions and providers and not (subscriptions & set(providers)):
        return True

    return False


def _preference_soft_multiplier(post_meta: Dict, preferences: Optional[Dict]) -> float:
    """Soft ranking signals only: preferred genres, vibe rejects, PREFER_SELECTED."""
    if not preferences:
        return 1.0

    genres = set(_post_genre_ids(post_meta))
    preferred = set(preferences.get('genreIds') or [])
    soft_avoid = set(preferences.get('softAvoidGenreIds') or [])
    score = 0.0
    if preferred:
        score += min(len(genres & preferred), 3) * 0.05
    if soft_avoid:
        score -= min(len(genres & soft_avoid), 3) * 0.08
    if preferences.get('preferSelectedLanguage') and \
            _post_language(post_meta) == preferences.get('language', ''):
        score += 0.10
    # Virtual genres (Anime, K-Drama, ...) are the strongest soft signal: a
    # match outweighs several ordinary genre matches so niche intent is not
    # crowded out by popular adjacent titles (e.g. anime vs western animation).
    virtual = preferences.get('virtualGenres') or []
    if virtual and any(_matches_virtual_genre(post_meta, int(v)) for v in virtual):
        score += 0.30
    return max(0.25, 1.0 + score)


def _post_tmdb_key(post_meta: Dict) -> Optional[str]:
    tmdb_id = _post_tmdb_id(post_meta)
    media_type = _post_type(post_meta)
    if tmdb_id is None or media_type not in ("movie", "tv"):
        return None
    return f"{tmdb_id}:{media_type}"


def _anchor_similarity_multiplier(post_meta: Dict,
                                  anchor_weights: Optional[Dict[str, float]]) -> float:
    """Bounded multiplicative boost for backend-resolved anchor neighbors."""
    if not anchor_weights:
        return 1.0
    key = _post_tmdb_key(post_meta)
    if not key:
        return 1.0
    raw = anchor_weights.get(key)
    if raw is None:
        return 1.0
    try:
        weight = float(raw)
    except (TypeError, ValueError):
        return 1.0
    if not np.isfinite(weight) or weight <= 0.0:
        return 1.0
    max_boost = float(os.environ.get('ANCHOR_SIMILARITY_MAX_BOOST', '0.25'))
    return 1.0 + max(0.0, min(0.75, max_boost)) * min(1.0, weight)

from AvoidedSignalTracker import AvoidedSignalTracker
from TrackingSignalTracker import TrackingSignalTracker
from SocialContextProcessor import compute_social_boost


def extract_person_ids(post_metadata: Dict, max_cast: int = 5) -> List[int]:
    """
    Extract cast/crew person IDs from post metadata for exact-ID avoidance matching.

    Cast is limited to the top-billed entries (list order, as returned by the API)
    rather than the full cast list, so the signal isn't diluted by minor/background
    roles. All listed crew departments (director, etc.) are included in full since
    crew lists are typically short and each entry is meaningfully influential.

    Args:
        post_metadata: Post metadata (cast, crew - TMDB data)
        max_cast: Number of top-billed cast entries to include

    Returns:
        List of person IDs (cast + crew), possibly with duplicates if someone
        appears in both (e.g. actor-director) - callers treat this as a bag.
    """
    person_ids = []

    cast = post_metadata.get('cast', []) or []
    for entry in cast[:max_cast]:
        person_id = entry.get('id')
        if person_id is not None:
            person_ids.append(int(person_id))

    crew = post_metadata.get('crew', {}) or {}
    for department_entries in crew.values():
        for entry in (department_entries or []):
            person_id = entry.get('id')
            if person_id is not None:
                person_ids.append(int(person_id))

    return person_ids

logger = logging.getLogger("metadata-enhancer")


class MetadataEnhancer:
    """
    TMDB ToS Compliant MetadataEnhancer.

    Enhances recommendation scores using ONLY behavioral data from the app.
    TMDB metadata is used for:
    - Boolean eligibility filtering (not score modification)
    - Diversity reranking (reordering, not score modification)

    Features:
    - Engagement velocity boosting for trending content
    - Behavioral genre preferences for personalization
    """

    # Class defaults also cover lightweight instances created by tests that
    # bypass __init__ to exercise the scoring/signal paths directly.
    tracking_signal_enabled = True
    tracking_positive_boost_per_count = 0.05
    tracking_positive_boost_cap = 0.15
    tracking_soft_avoid_penalty_per_count = 0.06
    tracking_soft_avoid_penalty_cap = 0.18
    tracking_want_boost_per_count = 0.02
    tracking_want_boost_cap = 0.06
    tracking_min_multiplier = 0.7
    tracking_max_multiplier = 1.2

    def __init__(self, api_base_url: str, redis_client=None, cache_ttl: int = 3600):
        """
        Initialize the metadata enhancer.

        Args:
            api_base_url: Base URL for the Spring API
            redis_client: Redis client for caching (optional)
            cache_ttl: Cache time-to-live in seconds
        """
        self.api_base_url = api_base_url
        self.redis_client = redis_client
        self.cache_ttl = cache_ttl

        # JWT token for API authentication (can be updated via set_jwt_token)
        self._jwt_token = None

        # In-memory cache for when Redis is not available
        self.memory_cache = {}
        self.cache_timestamps = {}
        self._cache_lock = threading.Lock()

        # Initialize TMDB ToS compliant components
        self.eligibility_filter = create_eligibility_filter(
            quality_threshold=5.0,
            min_vote_count=10
        )
        self.diversity_enforcer = create_diversity_enforcer(
            max_consecutive_same_genre=2,
            new_release_positions=[0, 5, 10],
            hidden_gem_positions=[3, 8]
        )

        # Behavioral boost factors (app data ONLY - not TMDB)
        self.engagement_boost_factor = 0.1  # Up to 10% boost for app engagement
        self.click_normalization = 1000.0  # Normalization factor for click counts

        # Engagement Velocity Configuration
        self.velocity_boost_enabled = os.environ.get('VELOCITY_BOOST_ENABLED', 'true').lower() == 'true'
        self.velocity_trending_threshold = float(os.environ.get('VELOCITY_TRENDING_THRESHOLD', '1.5'))
        self.velocity_trending_boost = float(os.environ.get('VELOCITY_TRENDING_BOOST', '1.2'))
        self.velocity_cache_ttl = int(os.environ.get('VELOCITY_CACHE_TTL', '300'))

        # Behavioral Genres Configuration
        self.behavioral_genres_enabled = os.environ.get('BEHAVIORAL_GENRES_ENABLED', 'true').lower() == 'true'
        self.behavioral_genres_cache_ttl = int(os.environ.get('BEHAVIORAL_GENRES_CACHE_TTL', '3600'))

        # Avoid Genres Configuration (declared user preference, service-gated endpoint)
        self.avoid_genres_enabled = os.environ.get('AVOID_GENRES_ENABLED', 'true').lower() == 'true'

        # Preferred Genres Configuration (declared user preference, service-gated endpoint -
        # the raw onboarding-declared genreIds/priority, NOT the behavior-blended
        # interestWeights already present in /metadata. See calculate_preferred_genre_boost.)
        self.preferred_genres_enabled = os.environ.get('PREFERRED_GENRES_ENABLED', 'true').lower() == 'true'

        # Inferred Avoided Signals (behaviorally derived from not_interested interactions,
        # covers multiple categories - genre, cast/crew, ... - see AvoidedSignalTracker)
        self.avoided_signal_tracker = AvoidedSignalTracker(redis_client)
        self.avoided_signal_penalty_enabled = os.environ.get('AVOIDED_SIGNAL_PENALTY_ENABLED', 'true').lower() == 'true'
        self.avoided_signal_penalty_per_count = float(os.environ.get('AVOIDED_SIGNAL_PENALTY_PER_COUNT', '0.15'))
        self.avoided_signal_min_penalty_factor = float(os.environ.get('AVOIDED_SIGNAL_MIN_PENALTY_FACTOR', '0.2'))

        # Title-tracking signals (separate namespace from not_interested/vibe signals).
        # Ratings only mean something once a title is watched; "want" is a small
        # intent boost. All factors are bounded and further diluted by the
        # 60/40 cosine/heuristic blend at the end of enhance_scores.
        self.tracking_signal_tracker = TrackingSignalTracker(redis_client)
        self.tracking_signal_enabled = os.environ.get('TRACKING_SIGNAL_ENABLED', 'true').lower() == 'true'
        self.tracking_positive_boost_per_count = float(os.environ.get('TRACKING_POSITIVE_BOOST_PER_COUNT', '0.05'))
        self.tracking_positive_boost_cap = float(os.environ.get('TRACKING_POSITIVE_BOOST_CAP', '0.15'))
        self.tracking_soft_avoid_penalty_per_count = float(os.environ.get('TRACKING_SOFT_AVOID_PENALTY_PER_COUNT', '0.06'))
        self.tracking_soft_avoid_penalty_cap = float(os.environ.get('TRACKING_SOFT_AVOID_PENALTY_CAP', '0.18'))
        self.tracking_want_boost_per_count = float(os.environ.get('TRACKING_WANT_BOOST_PER_COUNT', '0.02'))
        self.tracking_want_boost_cap = float(os.environ.get('TRACKING_WANT_BOOST_CAP', '0.06'))
        self.tracking_min_multiplier = float(os.environ.get('TRACKING_MIN_MULTIPLIER', '0.7'))
        self.tracking_max_multiplier = float(os.environ.get('TRACKING_MAX_MULTIPLIER', '1.2'))

        # Resurfaced-favorite discount: candidates liked/saved long enough ago that the
        # DB query's rare-resurface gate let them back into the pool (see
        # PostLanguagesRepository.findScoredCandidates) still compete, just at a
        # disadvantage, rather than relying solely on how infrequently they're included.
        self.resurfaced_favorite_discount = float(os.environ.get('RESURFACED_FAVORITE_DISCOUNT', '0.5'))

        self.social_boost_enabled = os.environ.get('SOCIAL_BOOST_ENABLED', 'false').lower() == 'true'
        self.social_boost_cap = float(os.environ.get('SOCIAL_BOOST_CAP', '0.10'))

        logger.info(f"TMDB ToS Compliant MetadataEnhancer initialized")
        logger.info(f"Velocity boost: enabled={self.velocity_boost_enabled}, "
                   f"threshold={self.velocity_trending_threshold}, "
                   f"boost={self.velocity_trending_boost}")
        logger.info(f"Behavioral genres: enabled={self.behavioral_genres_enabled}")
        logger.info(f"Avoid genres: enabled={self.avoid_genres_enabled}")
        logger.info(f"Preferred genres: enabled={self.preferred_genres_enabled}")
        logger.info(f"Avoided signal penalty: enabled={self.avoided_signal_penalty_enabled}, "
                   f"per_count={self.avoided_signal_penalty_per_count}, "
                   f"min_factor={self.avoided_signal_min_penalty_factor}")

        logger.info(f"Tracking signals: enabled={self.tracking_signal_enabled}, "
                    f"positive_cap={self.tracking_positive_boost_cap}, "
                    f"soft_avoid_cap={self.tracking_soft_avoid_penalty_cap}, "
                    f"want_cap={self.tracking_want_boost_cap}")

    def process_not_interested_feedback(self, user_id: str, post_id: int, increment: bool) -> None:
        """
        Record (on dismissal) or retract (on undo) avoidance signals for a user.

        This lives on the base enhancer so the ranking penalty is applied even
        when RL is unavailable. RL-enhanced subclasses reuse it from their
        process_user_interaction() override. `_get_cached_metadata` fetches from
        the API on a cache miss, so a fresh dismissal is recorded even when the
        post was never recommended before.
        """
        action = 'record' if increment else 'remove'
        try:
            post_metadata = self._get_cached_metadata(f"post:{post_id}")
            if not post_metadata:
                logger.warning(f"Cannot {action} avoided signals: no metadata for post {post_id}")
                return

            classified_genres = _get_post_genre_names(post_metadata)
            if classified_genres:
                getattr(self.avoided_signal_tracker, action)(
                    user_id, 'genre', list(classified_genres)
                )
                logger.debug(f"{action}ed not_interested genres for user {user_id}, "
                             f"post {post_id}: {classified_genres}")

            person_ids = extract_person_ids(post_metadata)
            if person_ids:
                getattr(self.avoided_signal_tracker, action)(user_id, 'person', person_ids)
                logger.debug(f"{action}ed not_interested cast/crew for user {user_id}, "
                             f"post {post_id}: {person_ids}")
        except Exception as e:
            logger.warning(f"Error updating avoided signals for user {user_id}, post {post_id}: {e}")

    @staticmethod
    def _tracking_rating_signal(status, rating):
        """Bucket a watched rating; neutral for 3, missing, or out-of-range ratings."""
        if (status or '').lower() != 'watched' or rating is None:
            return None
        try:
            value = int(rating)
        except (TypeError, ValueError):
            return None
        if value < 1 or value > 5:
            return None
        if value >= 4:
            return 'positive'
        if value <= 2:
            return 'soft_avoid'
        return None

    def process_tracking_status_feedback(self, user_id: str, post_id: int, status: str,
                                         rating=None, previous_status=None,
                                         previous_rating=None) -> None:
        """
        Apply/retract title-tracking signals for one status transition.

        Only status and rating are consumed. Private note text and TV progress
        (lastSeason/lastEpisode) are never passed in, stored, or scored.

        Idempotence: repeated transitions with the same status/rating do not
        stack counts; a rating change between buckets retracts the old bucket;
        leaving 'watched' retracts its rating signal. 'want' is a small separate
        intent signal that is removed as soon as the status moves on.
        'watching' has no ranking signal of its own (neutral).
        """
        tracker = getattr(self, 'tracking_signal_tracker', None)
        if tracker is None or not getattr(self, 'tracking_signal_enabled', True):
            return

        status = (status or '').lower()
        previous_status = (previous_status or '').lower()
        try:
            post_metadata = self._get_cached_metadata(f"post:{post_id}")
            if not post_metadata:
                logger.warning(f"Cannot update tracking signals: no metadata for post {post_id}")
                return

            genres = list(_get_post_genre_names(post_metadata))
            person_ids = extract_person_ids(post_metadata)

            want_now = status == 'want'
            want_before = previous_status == 'want'
            if want_now != want_before:
                action = tracker.record if want_now else tracker.remove
                action(user_id, 'want', genres, person_ids)

            # Tolerate a partial context that supplies a previous rating but
            # omits the previous status: that rating can only be from watched.
            # Likewise, a stale previous rating on a re-watch/rating change must
            # still be retracted before the new bucket is recorded.
            if previous_rating is not None and status == 'watched' and \
                    previous_status != 'watched':
                previous_status = 'watched'

            current_signal = self._tracking_rating_signal(status, rating)
            previous_signal = self._tracking_rating_signal(previous_status, previous_rating)
            if current_signal != previous_signal:
                if previous_signal:
                    tracker.remove(user_id, previous_signal, genres, person_ids)
                if current_signal:
                    tracker.record(user_id, current_signal, genres, person_ids)

            logger.debug(f"Updated tracking signals for user {user_id}, post {post_id}: "
                         f"{status} (rating={rating}), previous={previous_status} "
                         f"(rating={previous_rating})")
        except Exception as e:
            logger.warning(f"Error updating tracking signals for user {user_id}, "
                           f"post {post_id}: {e}")

    def _get_tracking_counts(self, user_id: str) -> Dict[str, Dict[str, int]]:
        """Fetch tracking counts fresh each request, like the avoided counts."""
        tracker = getattr(self, 'tracking_signal_tracker', None)
        if tracker is None or not getattr(self, 'tracking_signal_enabled', True):
            return {}
        return {
            signal: tracker.get_counts(user_id, signal)
            for signal in ('positive', 'soft_avoid', 'want')
        }

    def _calculate_tracking_multiplier(self, post_metadata: Dict,
                                       tracking_counts: Dict[str, Dict[str, int]]) -> float:
        """Bounded multiplier from tracking taste/intent signals on this post."""
        genres = set(_get_post_genre_names(post_metadata))
        person_ids = {str(pid) for pid in extract_person_ids(post_metadata)}

        def matching_fields(counts: Dict[str, int]) -> int:
            matches = 0
            for field, count in counts.items():
                try:
                    if int(count) <= 0:
                        continue
                except (TypeError, ValueError):
                    continue
                if str(field) in genres or str(field) in person_ids:
                    matches += 1
                    if matches >= 3:  # same saturation rule as other heuristics
                        break
            return matches

        factor = 1.0
        positive = tracking_counts.get('positive') or {}
        if positive:
            factor *= 1.0 + min(
                matching_fields(positive) * self.tracking_positive_boost_per_count,
                self.tracking_positive_boost_cap,
            )

        soft_avoid = tracking_counts.get('soft_avoid') or {}
        if soft_avoid:
            factor *= max(
                1.0 - min(
                    matching_fields(soft_avoid) * self.tracking_soft_avoid_penalty_per_count,
                    self.tracking_soft_avoid_penalty_cap,
                ),
                0.0,
            )

        want = tracking_counts.get('want') or {}
        if want:
            factor *= 1.0 + min(
                matching_fields(want) * self.tracking_want_boost_per_count,
                self.tracking_want_boost_cap,
            )

        return max(self.tracking_min_multiplier,
                   min(self.tracking_max_multiplier, factor))

    def set_jwt_token(self, token: str):
        """Update the JWT token used for API authentication."""
        self._jwt_token = token
        logger.debug(f"MetadataEnhancer JWT token updated (length: {len(token) if token else 0})")

    def _get_auth_headers(self) -> Dict[str, str]:
        """Get authentication headers for API requests."""
        headers = {}
        auth_token = self._jwt_token or os.environ.get('SERVICE_AUTH_TOKEN', '')
        if auth_token:
            headers['Authorization'] = f'Bearer {auth_token}'
            headers['X-Service-Role'] = 'SERVICE'
        return headers

    def filter_hard_rejected(self, post_ids, preferences: Optional[Dict]) -> set:
        """Return post IDs whose live metadata hard-rejects the request preferences."""
        if not preferences:
            return set()
        rejected = set()
        for post_id in post_ids:
            post_metadata = self._get_cached_metadata(f"post:{post_id}")
            if post_metadata and _preference_hard_reject(post_metadata, preferences):
                rejected.add(post_id)
        return rejected

    def enhance_scores(self, user_id: str, post_ids: List[int], base_scores: np.ndarray,
                       candidates: List[Dict] = None, content_type: str = "posts",
                       preferences: Optional[Dict] = None,
                       skip_hard_filters: bool = False,
                       anchor_weights: Optional[Dict[str, float]] = None) -> np.ndarray:
        """
        TMDB ToS Compliant score enhancement.

        Enhancement pipeline:
        1. Eligibility filtering (TMDB data - boolean pass/fail)
        2. Behavioral genre soft filter (penalize non-matching genres)
        2a. Preferred genre boost (reward genres declared during onboarding -
            the positive counterpart to 2, which only ever penalizes)
        2b. Avoided-genre soft penalty (graduated, based on not_interested history)
        2c. Avoided-person soft penalty (graduated, cast/crew, based on not_interested history)
        2d. Title-tracking signals (separate namespace: high-rated boost, low-rated
            soft-avoid, small "want" boost; never a hard filter)
        3. Behavioral engagement boost (app data ONLY)
        4. Engagement velocity boost (trending content)

        Diversity reranking is applied separately via apply_diversity_reranking().

        Args:
            user_id: User ID
            post_ids: List of post IDs
            base_scores: Base scores from ML model
            candidates: Candidate metadata (for reference only)
            content_type: Type of content (posts/trailers)

        Returns:
            Enhanced scores array (filtered items have score 0.0)
        """
        try:
            enhanced_scores = base_scores.copy()
            hard_filtered = np.zeros(len(post_ids), dtype=bool)

            # Batch prefetch all metadata in parallel (post meta, velocity, user meta are independent)
            future_post_meta = _meta_executor.submit(self._prefetch_post_metadata, post_ids)
            future_velocity = _meta_executor.submit(
                self._prefetch_engagement_velocity, post_ids
            ) if self.velocity_boost_enabled else None
            future_user_meta = _meta_executor.submit(
                self._get_cached_metadata, f"user:{user_id}"
            )

            future_post_meta.result()   # writes into self.memory_cache
            if future_velocity is not None:
                future_velocity.result()
            user_metadata = future_user_meta.result()
            effective_user_metadata = _with_request_preferences(user_metadata, preferences)

            # Fetched fresh every call (not through the hourly user-metadata cache) so a
            # not_interested interaction affects the very next recommendation, not the
            # next cache refresh up to an hour later.
            avoided_genre_counts = {}
            avoided_person_counts = {}
            if self.avoided_signal_penalty_enabled:
                avoided_genre_counts = self.avoided_signal_tracker.get_counts(user_id, 'genre')
                avoided_person_counts = self.avoided_signal_tracker.get_counts(user_id, 'person')

            # Fresh on every call (not via the hourly user-metadata cache), so a
            # tracking status change affects the very next recommendation.
            tracking_counts = self._get_tracking_counts(user_id)

            # Candidates the user liked/saved long enough ago that they passed the
            # rare-resurface gate in the candidate query (see
            # PostLanguagesRepository.findScoredCandidates) are flagged, not excluded -
            # apply a discount here so they compete at a disadvantage instead of at full
            # strength, rather than relying on the low resurface probability alone to
            # keep them out of view.
            candidates_by_id = {c.get('postId'): c for c in candidates} if candidates else {}
            pref_boost_hits = 0
            hard_reject_hits = 0
            anchor_boost_hits = 0

            for i, post_id in enumerate(post_ids):
                post_metadata = self._get_cached_metadata(f"post:{post_id}")

                # Step 0: Explicit onboarding hard rules from the request contract.
                if post_metadata and not skip_hard_filters and _preference_hard_reject(post_metadata, preferences):
                    enhanced_scores[i] = -1.0
                    hard_reject_hits += 1
                    hard_filtered[i] = True
                    continue

                # Step 1: Eligibility filter (boolean - TMDB data)
                if post_metadata and effective_user_metadata:
                    if not skip_hard_filters and not self.eligibility_filter.check_eligibility(post_metadata, effective_user_metadata):
                        enhanced_scores[i] = -1.0  # Hard filter — rank below all non-filtered
                        hard_filtered[i] = True
                        continue

                    # Step 2: Behavioral genre soft filter (penalize but don't reject)
                    genre_penalty = self.eligibility_filter.calculate_soft_filters(
                        post_metadata, effective_user_metadata
                    )
                    enhanced_scores[i] *= genre_penalty

                    # Step 2a: Declared-preference genre boost — the positive counterpart
                    # to Step 2 above, which only ever penalizes, never rewards.
                    preference_boost = self.eligibility_filter.calculate_preferred_genre_boost(
                        post_metadata, effective_user_metadata
                    )
                    enhanced_scores[i] *= preference_boost

                # Step 2b: Avoided-genre soft penalty (behaviorally inferred, graduated)
                if post_metadata and avoided_genre_counts:
                    enhanced_scores[i] *= self._calculate_avoided_genre_penalty(
                        post_metadata, avoided_genre_counts
                    )

                # Step 2c: Avoided-person soft penalty (cast/crew, behaviorally inferred, graduated)
                if post_metadata and avoided_person_counts:
                    enhanced_scores[i] *= self._calculate_avoided_person_penalty(
                        post_metadata, avoided_person_counts
                    )

                # Step 3: Behavioral engagement boost ONLY (app data, not TMDB)
                if post_metadata:
                    enhanced_scores[i] = self._apply_behavioral_boost(
                        enhanced_scores[i], post_metadata, int(post_id)
                    )

                # Step 3a: Soft date/runtime range penalty (derived from swipes,
                # applied as a graduated penalty, NOT a hard filter)
                if post_metadata and effective_user_metadata:
                    enhanced_scores[i] *= self._calculate_range_penalty(
                        post_metadata, effective_user_metadata
                    )

                # Step 3b: Resurfaced-favorite discount (liked/saved a long time ago,
                # let back into the candidate pool by the rare-resurface gate)
                candidate_meta = candidates_by_id.get(int(post_id)) or candidates_by_id.get(post_id)
                if candidate_meta:
                    is_resurfaced = candidate_meta.get('metadata', {}).get('sourceDetails', {}).get(
                        'isResurfacedFavorite', False
                    )
                    if is_resurfaced:
                        enhanced_scores[i] *= self.resurfaced_favorite_discount

                # Step 2d: Title-tracking taste/intent signals. Always a soft
                # multiplier: a tracked title stays eligible, and these factors
                # are bounded before the 60/40 heuristic blend below.
                if post_metadata and tracking_counts:
                    enhanced_scores[i] *= self._calculate_tracking_multiplier(
                        post_metadata, tracking_counts
                    )

                # Step 3c: Request-supplied soft signals (genres, vibe rejects,
                # PREFER_SELECTED language). Never a hard filter.
                if post_metadata and preferences:
                    pref_mult = _preference_soft_multiplier(post_metadata, preferences)
                    if pref_mult != 1.0:
                        pref_boost_hits += 1
                    enhanced_scores[i] *= pref_mult

                if post_metadata and anchor_weights:
                    anchor_mult = _anchor_similarity_multiplier(post_metadata, anchor_weights)
                    if anchor_mult != 1.0:
                        anchor_boost_hits += 1
                    enhanced_scores[i] *= anchor_mult

                if candidate_meta and self.social_boost_enabled:
                    source_details = candidate_meta.get('metadata', {}).get('sourceDetails', {})
                    if source_details.get('isSocialCandidate'):
                        enhanced_scores[i] *= compute_social_boost(source_details, self.social_boost_cap)

            # Cap heuristic influence: blend 60% cosine / 40% heuristics so
            # multiplicative boosts cannot overwhelm the base similarity signal.
            # See docs/IDEAL_VECTOR_SETUP_PLAN.md Part 3.
            HEURISTIC_WEIGHT = 0.4
            enhanced_scores = (1.0 - HEURISTIC_WEIGHT) * base_scores + HEURISTIC_WEIGHT * enhanced_scores

            # Keep raw-cosine range
            enhanced_scores = np.clip(enhanced_scores, -1.0, 1.0)
            if hard_filtered.any():
                enhanced_scores[hard_filtered] = 0.0

            # Preference coverage: if this shows 0 boosts with non-empty genreIds,
            # candidate metadata is missing genres; if genreIds is empty, the
            # onboarding payload never reached the ranker.
            logger.info(
                "Preference application for user %s: hard_rejects=%d soft_boost_hits=%d/%d "
                "anchor_boost_hits=%d/%d (prefs genres=%s avoid=%s softAvoid=%s subs=%s)",
                user_id, hard_reject_hits, pref_boost_hits, len(post_ids),
                anchor_boost_hits, len(post_ids),
                (preferences or {}).get('genreIds'),
                (preferences or {}).get('avoidGenreIds'),
                (preferences or {}).get('softAvoidGenreIds'),
                (preferences or {}).get('subscriptions'),
            )

            return enhanced_scores

        except Exception as e:
            logger.warning(f"Error enhancing scores: {e}")
            return base_scores

    def _apply_behavioral_boost(self, score: float, post_metadata: Dict, post_id: int = None) -> float:
        """
        Apply behavioral boost based on app engagement data ONLY.

        This uses ONLY data from user interactions within the app,
        NOT TMDB data like voteAverage, popularity, etc.

        Behavioral signals from app:
        - infoButtonClicks: How often users click for more info
        - likeCount: Number of likes in the app
        - saveCount: Number of saves in the app
        - shareCount: Number of shares in the app
        - viewCount: Number of views in the app

        Args:
            score: Base score
            post_metadata: Post metadata
            post_id: Post ID for velocity lookup

        Returns:
            Boosted score (app engagement only)
        """
        try:
            boost_factor = 1.0

            # Info button clicks (app engagement metric)
            info_clicks = post_metadata.get('infoButtonClicks', {})
            if isinstance(info_clicks, dict):
                click_count = info_clicks.get('count', 0)
                if click_count > 10:
                    engagement_boost = min(
                        self.engagement_boost_factor,
                        click_count / self.click_normalization
                    )
                    boost_factor += engagement_boost

            # App-specific engagement ratios (if available). Ratios are meaningless noise
            # at tiny sample sizes - view_count=1, like_count=1 gives like_ratio=1.0, the
            # max possible boost off a single interaction. Mirrors the click_count > 10
            # floor above: require a minimum absolute view count before trusting the ratio.
            view_count = post_metadata.get('viewCount', 0)
            if view_count >= 10:
                like_count = post_metadata.get('likeCount', 0)
                like_ratio = like_count / view_count
                if like_ratio > 0.1:
                    boost_factor += min(0.05, like_ratio * 0.2)

                save_count = post_metadata.get('saveCount', 0)
                save_ratio = save_count / view_count
                if save_ratio > 0.05:
                    boost_factor += min(0.05, save_ratio * 0.3)

            # Apply engagement velocity boost for trending content
            velocity_data = None
            if self.velocity_boost_enabled and post_id is not None:
                velocity_data = self._get_cached_metadata(f"velocity:{post_id}")
                if velocity_data:
                    velocity_boost = self._calculate_velocity_boost(velocity_data)
                    boost_factor *= velocity_boost

            # Only log when something actually moved the score - avoids flooding logs on the
            # common no-boost case, and makes it directly visible which posts are getting
            # boosted off how much real data (post-fix: view_count/hour-window floors below
            # MIN_ENGAGEMENTS should mean this only fires on genuinely well-sampled posts).
            if boost_factor != 1.0:
                logger.debug(
                    f"Behavioral boost for post {post_id}: view_count={view_count} "
                    f"like_count={post_metadata.get('likeCount', 0)} "
                    f"save_count={post_metadata.get('saveCount', 0)} "
                    f"velocity={velocity_data} boost_factor={boost_factor:.4f} "
                    f"score {score:.4f} -> {score * boost_factor:.4f}"
                )

            return score * boost_factor

        except Exception as e:
            logger.warning(f"Error applying behavioral boost: {e}")
            return score

    def _graduated_penalty(self, matched_counts: List[int]) -> float:
        """
        Shared graduated-penalty formula for behaviorally inferred avoidance signals.

        Scales with repetition rather than rejecting outright on a single
        occurrence - one not_interested click is noisy signal, a repeated
        pattern is not. Used by both the avoided-genre and avoided-person checks.

        Args:
            matched_counts: not_interested counts for each signal value the post matched

        Returns:
            Penalty factor (1.0 = no penalty, floored at avoided_signal_min_penalty_factor)
        """
        if not matched_counts:
            return 1.0
        worst_count = max(matched_counts)
        penalty = 1.0 - (self.avoided_signal_penalty_per_count * worst_count)
        return max(self.avoided_signal_min_penalty_factor, penalty)

    def _calculate_range_penalty(self, post_metadata: Dict, user_metadata: Dict) -> float:
        """
        Soft penalty for content outside the user's derived date/runtime range.
        The range is derived from swipes (10th/90th percentile of swiped content),
        so it's a noisy estimate — penalize, don't exclude.
        """
        penalty = 1.0

        # Date range penalty (10-year tolerance before saturating)
        release_year = post_metadata.get('releaseYear')
        if release_year is not None:
            try:
                year = int(release_year)
                user_recent = user_metadata.get('recentDate', '')
                user_oldest = user_metadata.get('oldestDate', '')
                if user_recent and len(user_recent) >= 4:
                    max_year = int(user_recent[:4])
                    if year > max_year:
                        distance = min(year - max_year, 10)
                        penalty *= 1.0 - 0.2 * (distance / 10.0)
                if user_oldest and len(user_oldest) >= 4:
                    min_year = int(user_oldest[:4])
                    if year < min_year:
                        distance = min(min_year - year, 10)
                        penalty *= 1.0 - 0.2 * (distance / 10.0)
            except (ValueError, TypeError):
                pass

        # Runtime range penalty (30-minute tolerance before saturating)
        runtime = post_metadata.get('runtime')
        if runtime is not None:
            try:
                rt = int(runtime)
                user_max = user_metadata.get('maxMovie', 0) or user_metadata.get('maxTV', 0)
                user_min = user_metadata.get('minMovie', 0) or user_metadata.get('minTV', 0)
                if user_max and rt > user_max:
                    distance = min(rt - user_max, 30)
                    penalty *= 1.0 - 0.15 * (distance / 30.0)
                if user_min and rt < user_min:
                    distance = min(user_min - rt, 30)
                    penalty *= 1.0 - 0.15 * (distance / 30.0)
            except (ValueError, TypeError):
                pass

        return max(0.5, penalty)  # Never reduce below 50%

    def _calculate_avoided_genre_penalty(self, post_metadata: Dict,
                                         avoided_genre_counts: Dict[str, int]) -> float:
        """
        Calculate a graduated soft penalty for posts whose overview classifies into
        a genre the user has repeatedly marked not_interested on.

        Unlike the hard avoidGenres eligibility filter (declared preference), this
        is inferred from behavior - see _graduated_penalty.

        Args:
            post_metadata: Post metadata (overview - TMDB data)
            avoided_genre_counts: User's genre -> not_interested count map

        Returns:
            Penalty factor (1.0 = no penalty, floored at avoided_signal_min_penalty_factor)
        """
        try:
            overview = post_metadata.get('overview', '')
            if not overview:
                return 1.0

            classified_genres = _get_post_genre_names(post_metadata)
            matched_counts = [
                avoided_genre_counts[g] for g in classified_genres if g in avoided_genre_counts
            ]
            return self._graduated_penalty(matched_counts)

        except Exception as e:
            logger.warning(f"Error calculating avoided-genre penalty: {e}")
            return 1.0

    def _calculate_avoided_person_penalty(self, post_metadata: Dict,
                                          avoided_person_counts: Dict[str, int]) -> float:
        """
        Calculate a graduated soft penalty for posts whose cast/crew includes a
        person the user has repeatedly marked not_interested on.

        Exact person-ID matching (cast + crew, see extract_person_ids) - no text
        mining involved, so no dependency on overview text being present.

        Args:
            post_metadata: Post metadata (cast, crew - TMDB data)
            avoided_person_counts: User's person_id (str) -> not_interested count map

        Returns:
            Penalty factor (1.0 = no penalty, floored at avoided_signal_min_penalty_factor)
        """
        try:
            person_ids = extract_person_ids(post_metadata)
            if not person_ids:
                return 1.0

            matched_counts = [
                avoided_person_counts[str(pid)] for pid in person_ids
                if str(pid) in avoided_person_counts
            ]
            return self._graduated_penalty(matched_counts)

        except Exception as e:
            logger.warning(f"Error calculating avoided-person penalty: {e}")
            return 1.0

    def _calculate_velocity_boost(self, velocity_data: Dict) -> float:
        """
        Calculate boost factor based on engagement velocity data.

        Args:
            velocity_data: Engagement velocity data from API

        Returns:
            Boost factor (1.0 = no change, >1.0 = boost, <1.0 = penalty)
        """
        try:
            if not velocity_data:
                return 1.0

            is_trending = velocity_data.get('isTrending', False)
            hourly_velocity = velocity_data.get('hourlyVelocity', 0.0)
            daily_velocity = velocity_data.get('dailyVelocity', 0.0)

            # Trending content gets a boost
            if is_trending:
                return self.velocity_trending_boost

            # Non-trending: scale boost based on velocity
            if hourly_velocity > 0:
                normalized_velocity = min(hourly_velocity / self.velocity_trending_threshold, 2.0)
                if normalized_velocity > 1.0:
                    return 1.0 + (normalized_velocity - 1.0) * 0.1
                elif normalized_velocity < 0.5:
                    return 0.95  # Slight penalty for very low velocity

            return 1.0

        except Exception as e:
            logger.warning(f"Error calculating velocity boost: {e}")
            return 1.0

    def _prefetch_engagement_velocity(self, post_ids: List[int]) -> None:
        """
        Batch prefetch engagement velocity for posts.
        Uses shorter TTL since velocity changes frequently.

        Args:
            post_ids: List of post IDs to fetch velocity for
        """
        now = time.time()

        posts_to_fetch = []
        for post_id in post_ids:
            key = f"velocity:{post_id}"
            if key in self.memory_cache:
                entry = self.memory_cache[key]
                if now - entry['timestamp'] < self.velocity_cache_ttl:
                    continue
            posts_to_fetch.append(post_id)

        if not posts_to_fetch:
            return

        # Check Redis for velocity cache
        if self.redis_client:
            try:
                import json
                keys = [f"metadata:velocity:{post_id}" for post_id in posts_to_fetch]
                values = self.redis_client.mget(keys)
                still_need_fetch = []
                for post_id, cached_data in zip(posts_to_fetch, values):
                    if cached_data:
                        self.memory_cache[f"velocity:{post_id}"] = {
                            'data': json.loads(cached_data), 'timestamp': now
                        }
                    else:
                        still_need_fetch.append(post_id)
                posts_to_fetch = still_need_fetch
            except Exception as e:
                logger.warning(f"Error checking Redis for velocity cache: {e}")

        if not posts_to_fetch:
            return

        # Batch fetch velocity from API
        try:
            batch_velocity = self._fetch_batch_engagement_velocity(posts_to_fetch)
            if batch_velocity:
                import json
                for post_id, velocity_data in batch_velocity.items():
                    if velocity_data is not None:
                        key = f"velocity:{post_id}"
                        self.memory_cache[key] = {'data': velocity_data, 'timestamp': now}

                        if self.redis_client:
                            try:
                                self.redis_client.setex(
                                    f"metadata:velocity:{post_id}",
                                    self.velocity_cache_ttl,
                                    json.dumps(velocity_data)
                                )
                            except Exception as e:
                                logger.warning(f"Error caching velocity to Redis: {e}")

                logger.debug(f"Batch fetched velocity for {len(batch_velocity)} posts")
        except Exception as e:
            logger.warning(f"Error batch fetching engagement velocity: {e}")

    def _fetch_batch_engagement_velocity(self, post_ids: List[int]) -> Optional[Dict[int, Dict]]:
        """
        Fetch engagement velocity data for multiple posts in a single API call.

        Args:
            post_ids: List of post IDs

        Returns:
            Dict mapping post_id to velocity data
        """
        try:
            if not post_ids:
                return {}

            url = f"{self.api_base_url}/api/recommendations/posts/engagement-velocity/batch"

            headers = {'Content-Type': 'application/json'}
            headers.update(self._get_auth_headers())
            response = requests.post(url, json=post_ids, headers=headers, timeout=10)

            if response.status_code == 200:
                raw_response = response.json()
                return {int(k): v for k, v in raw_response.items()}
            else:
                logger.warning(f"Velocity batch API returned status {response.status_code}")
                return None

        except Exception as e:
            logger.warning(f"Error fetching batch engagement velocity: {e}")
            return None

    def apply_diversity_reranking(self, post_ids: List[int],
                                  scores: np.ndarray) -> Tuple[List[int], np.ndarray]:
        """
        Apply diversity reranking to scored posts.

        This reorders posts for diversity WITHOUT modifying scores.
        Uses TMDB genre data for reordering decisions only.

        Args:
            post_ids: List of post IDs
            scores: Corresponding scores

        Returns:
            Tuple of (reranked_post_ids, reranked_scores)
        """
        try:
            # Filter out zero-scored (filtered) items
            non_zero_mask = scores > 0.0
            valid_post_ids = [pid for i, pid in enumerate(post_ids) if non_zero_mask[i]]
            valid_scores = scores[non_zero_mask]

            if len(valid_post_ids) == 0:
                return [], np.array([])

            # Build metadata map for diversity decisions
            metadata_map = {}
            for post_id in valid_post_ids:
                metadata = self._get_cached_metadata(f"post:{post_id}")
                if metadata:
                    metadata_map[post_id] = metadata

            # Create ranked list
            ranked_posts = list(zip(valid_post_ids, valid_scores.tolist()))
            ranked_posts.sort(key=lambda x: x[1], reverse=True)

            # Apply diversity reranking
            reranked = self.diversity_enforcer.apply_diversity(ranked_posts, metadata_map)

            # Extract results
            reranked_ids = [pid for pid, _ in reranked]
            reranked_scores = np.array([score for _, score in reranked], dtype=np.float32)

            return reranked_ids, reranked_scores

        except Exception as e:
            logger.warning(f"Error applying diversity reranking: {e}")
            # Return original order on error
            return list(post_ids), scores

    def get_filtered_posts(self, post_ids: List[int], scores: np.ndarray) -> List[int]:
        """
        Get list of posts that were filtered out (score = 0).

        Args:
            post_ids: List of post IDs
            scores: Corresponding scores

        Returns:
            List of filtered post IDs
        """
        return [pid for i, pid in enumerate(post_ids) if scores[i] == 0.0]

    def _prefetch_post_metadata(self, post_ids: List[int]) -> None:
        """
        Batch prefetch metadata for all posts to avoid N+1 API calls.
        Only fetches posts that are not already cached.
        """
        now = time.time()

        # Find posts that need fetching (not in cache or expired)
        posts_to_fetch = []
        for post_id in post_ids:
            key = f"post:{post_id}"
            if key in self.memory_cache:
                entry = self.memory_cache[key]
                if now - entry['timestamp'] < self.cache_ttl:
                    continue  # Already cached and valid
            posts_to_fetch.append(post_id)

        if not posts_to_fetch:
            return  # All posts already cached

        # Check Redis for any missing posts
        if self.redis_client:
            try:
                import json
                keys = [f"metadata:post:{post_id}" for post_id in posts_to_fetch]
                values = self.redis_client.mget(keys)
                still_need_fetch = []
                for post_id, cached_data in zip(posts_to_fetch, values):
                    if cached_data:
                        self.memory_cache[f"post:{post_id}"] = {
                            'data': json.loads(cached_data), 'timestamp': now
                        }
                    else:
                        still_need_fetch.append(post_id)
                posts_to_fetch = still_need_fetch
            except Exception as e:
                logger.warning(f"Error checking Redis cache for batch: {e}")

        if not posts_to_fetch:
            return  # All posts found in Redis

        # Batch fetch from API
        try:
            batch_metadata = self._fetch_batch_post_metadata(posts_to_fetch)
            if batch_metadata:
                import json
                for post_id, metadata in batch_metadata.items():
                    if metadata is not None:
                        key = f"post:{post_id}"
                        self.memory_cache[key] = {'data': metadata, 'timestamp': now}

                        # Also cache in Redis
                        if self.redis_client:
                            try:
                                self.redis_client.setex(
                                    f"metadata:{key}",
                                    self.cache_ttl,
                                    json.dumps(metadata)
                                )
                            except Exception as e:
                                logger.warning(f"Error caching to Redis: {e}")

                logger.debug(f"Batch fetched metadata for {len(batch_metadata)} posts")
        except Exception as e:
            logger.warning(f"Error batch fetching post metadata: {e}")

    def _fetch_batch_post_metadata(self, post_ids: List[int]) -> Optional[Dict[int, Dict]]:
        """Fetch metadata for multiple posts in a single batch API call."""
        try:
            if not post_ids:
                return {}

            url = f"{self.api_base_url}/api/internal/posts/metadata/batch"

            headers = {'Content-Type': 'application/json'}
            headers.update(self._get_auth_headers())
            response = requests.post(url, json=post_ids, headers=headers, timeout=10)

            if response.status_code == 200:
                # Response is Map<Int, {"more_info": Map<String, Any?>}?> - convert
                # string keys to int and unwrap/normalize the more_info payload
                raw_response = response.json()
                metadata = {int(k): self._normalize_post_metadata(v) for k, v in raw_response.items()}
                self._merge_sub_genres(metadata, post_ids)
                return metadata
            else:
                logger.warning(f"Batch API returned status {response.status_code}")
                return None

        except Exception as e:
            logger.warning(f"Error fetching batch metadata from API: {e}")
            return None

    def _merge_sub_genres(self, metadata: Dict[int, Dict], post_ids: List[int]) -> None:
        """
        Enrich each post's metadata with its sub-genre classifications fetched
        from the Spring API (post_sub_genres). Best-effort: a sub-genre fetch
        failure leaves the metadata without postSubGenres and the eligibility /
        diversity / RL consumers simply skip sub-genre logic.
        """
        try:
            url = f"{self.api_base_url}/api/internal/posts/sub-genres"
            headers = {'Content-Type': 'application/json'}
            headers.update(self._get_auth_headers())
            response = requests.get(
                url, params={'postIds': ','.join(str(p) for p in post_ids)},
                headers=headers, timeout=10
            )
            if response.status_code != 200:
                logger.debug(f"Sub-genre API returned status {response.status_code}, skipping merge")
                return

            data = response.json()
            post_sub_genres = data.get('postSubGenres', {})
            for post_id, sub_genres in post_sub_genres.items():
                pid = int(post_id)
                if pid in metadata and metadata[pid] is not None:
                    metadata[pid]['postSubGenres'] = sub_genres
        except Exception as e:
            logger.debug(f"Error merging sub-genres into metadata: {e}")

    def _normalize_post_metadata(self, raw: Optional[Dict]) -> Optional[Dict]:
        """
        Normalize a raw post-metadata API response into the flat, camelCase
        shape every consumer (EligibilityFilter, DiversityEnforcer,
        RecommendationExplainer, behavioral boost) expects.

        The API wraps the actual fields under a "more_info" key, and Postgres
        folds some unquoted column aliases to lowercase (voteaverage, releasedate).
        """
        if raw is None:
            return None

        metadata = raw.get('more_info', raw) if isinstance(raw, dict) else raw

        if 'voteaverage' in metadata and 'voteAverage' not in metadata:
            metadata['voteAverage'] = metadata['voteaverage']
        if 'releasedate' in metadata and 'releaseDate' not in metadata:
            metadata['releaseDate'] = metadata['releasedate']
        if 'contentrating' in metadata and 'contentRating' not in metadata:
            metadata['contentRating'] = metadata['contentrating']
        if 'content_rating' in metadata and 'contentRating' not in metadata:
            metadata['contentRating'] = metadata['content_rating']
        if 'contentratingage' in metadata and 'contentRatingAge' not in metadata:
            metadata['contentRatingAge'] = metadata['contentratingage']

        return metadata

    def _get_cached_metadata(self, key: str) -> Optional[Dict]:
        """Get metadata from cache or API with caching."""
        now = time.time()

        # Check in-memory cache first
        if key in self.memory_cache:
            entry = self.memory_cache[key]
            if now - entry['timestamp'] < self.cache_ttl:
                return entry['data']

        # Check Redis cache if available
        if self.redis_client:
            try:
                cached_data = self.redis_client.get(f"metadata:{key}")
                if cached_data:
                    import json
                    data = json.loads(cached_data)
                    # Update in-memory cache
                    self.memory_cache[key] = {'data': data, 'timestamp': now}
                    return data
            except Exception as e:
                logger.warning(f"Error reading from Redis cache: {e}")

        # Fetch from API (for user metadata or individual post fallback)
        try:
            data = self._fetch_metadata_from_api(key)
            if data:
                # Cache in memory
                self.memory_cache[key] = {'data': data, 'timestamp': now}

                # Cache in Redis if available
                if self.redis_client:
                    try:
                        import json
                        self.redis_client.setex(
                            f"metadata:{key}",
                            self.cache_ttl,
                            json.dumps(data)
                        )
                    except Exception as e:
                        logger.warning(f"Error writing to Redis cache: {e}")

                return data
        except Exception as e:
            logger.warning(f"Error fetching metadata for {key}: {e}")

        # Cleanup old in-memory cache entries
        self._cleanup_memory_cache(now)

        return None

    def _fetch_metadata_from_api(self, key: str) -> Optional[Dict]:
        """Fetch metadata from the Spring API (for user metadata only, posts use batch)."""
        try:
            parts = key.split(':')
            if len(parts) != 2:
                return None

            entity_type, entity_id = parts

            if entity_type == 'user':
                url = f"{self.api_base_url}/api/internal/users/{entity_id}/metadata"
                headers = self._get_auth_headers()
                response = requests.get(url, headers=headers, timeout=5)

                if response.status_code == 200:
                    metadata = response.json()
                    if self.behavioral_genres_enabled:
                        behavioral_genres = self._fetch_behavioral_genres(entity_id)
                        if behavioral_genres:
                            metadata['behavioralGenres'] = behavioral_genres
                    if self.avoid_genres_enabled:
                        avoid_genres = self._fetch_avoid_genres(entity_id)
                        if avoid_genres:
                            metadata['avoidGenres'] = avoid_genres
                    if self.preferred_genres_enabled:
                        preferred_genres = self._fetch_preferred_genres(entity_id)
                        if preferred_genres:
                            metadata['preferredGenres'] = preferred_genres
                    return metadata
                else:
                    logger.warning(f"API returned status {response.status_code} for {key}")
                    return None

            elif entity_type == 'post':
                # Individual post fetch as fallback (batch should be used normally)
                url = f"{self.api_base_url}/api/internal/posts/{entity_id}/metadata"
                headers = self._get_auth_headers()
                response = requests.get(url, headers=headers, timeout=5)

                if response.status_code == 200:
                    return self._normalize_post_metadata(response.json())
                else:
                    logger.warning(f"API returned status {response.status_code} for {key}")
                    return None
            else:
                return None

        except Exception as e:
            logger.warning(f"Error fetching metadata from API for {key}: {e}")
            return None

    def _fetch_behavioral_genres(self, user_id: str) -> List[str]:
        """
        Fetch behavioral genre preferences for a user from the API.

        Args:
            user_id: User ID

        Returns:
            List of top genre names based on user's behavioral interactions
        """
        try:
            url = f"{self.api_base_url}/api/users/{user_id}/behavioral-genres"
            headers = self._get_auth_headers()
            response = requests.get(url, headers=headers, timeout=5)

            if response.status_code == 200:
                data = response.json()
                top_genres = data.get('topGenres', [])
                logger.debug(f"Fetched {len(top_genres)} behavioral genres for user {user_id}")
                return top_genres
            else:
                logger.debug(f"Behavioral genres API returned {response.status_code} for user {user_id}")
                return []

        except Exception as e:
            logger.debug(f"Error fetching behavioral genres for user {user_id}: {e}")
            return []

    def _fetch_avoid_genres(self, user_id: str) -> List[str]:
        """
        Fetch a user's declared avoid-genres from the service-gated Spring API endpoint.

        Args:
            user_id: User ID

        Returns:
            List of genre names the user wants excluded from recommendations
        """
        try:
            url = f"{self.api_base_url}/api/internal/users/{user_id}/avoidGenres"
            headers = self._get_auth_headers()
            response = requests.get(url, headers=headers, timeout=5)

            if response.status_code == 200:
                data = response.json()
                avoid_genres = [g.get('genre_name') for g in data if g.get('genre_name')]
                logger.debug(f"Fetched {len(avoid_genres)} avoid-genres for user {user_id}")
                return avoid_genres
            else:
                logger.debug(f"Avoid-genres API returned {response.status_code} for user {user_id}")
                return []

        except Exception as e:
            logger.debug(f"Error fetching avoid-genres for user {user_id}: {e}")
            return []

    def _fetch_preferred_genres(self, user_id: str) -> Dict[str, float]:
        """
        Fetch a user's DECLARED preferred-genres (with priority) from the
        service-gated Spring API endpoint - the raw onboarding selections, not
        the behavior-blended interestWeights already present in /metadata.

        Priority is normalized to a 0.5-1.0 weight the same way
        MetadataService.kt's explicit-preference step does, so a "priority 10"
        genre and a "priority 1" genre aren't treated identically.

        Args:
            user_id: User ID

        Returns:
            Dict of {genre_name: weight}, weight in 0.5-1.0
        """
        try:
            url = f"{self.api_base_url}/api/internal/users/{user_id}/preferredGenres"
            headers = self._get_auth_headers()
            response = requests.get(url, headers=headers, timeout=5)

            if response.status_code != 200:
                logger.debug(f"Preferred-genres API returned {response.status_code} for user {user_id}")
                return {}

            data = response.json()
            if not data:
                return {}

            max_priority = max((g.get('priority', 0) for g in data), default=0) or 1
            preferred_genres = {
                g['genre_name']: 0.5 + (g.get('priority', 0) / max_priority) * 0.5
                for g in data if g.get('genre_name')
            }
            logger.debug(f"Fetched {len(preferred_genres)} preferred-genres for user {user_id}")
            return preferred_genres

        except Exception as e:
            logger.debug(f"Error fetching preferred-genres for user {user_id}: {e}")
            return {}

    def _cleanup_memory_cache(self, current_time: float):
        """Clean up old entries from memory cache."""
        try:
            # Only cleanup if cache is getting large
            if len(self.memory_cache) > 1000:
                with self._cache_lock:
                    # Remove entries older than cache_ttl
                    keys_to_remove = []
                    for key, entry in self.memory_cache.items():
                        if current_time - entry['timestamp'] > self.cache_ttl:
                            keys_to_remove.append(key)

                    for key in keys_to_remove:
                        del self.memory_cache[key]

                if keys_to_remove:
                    logger.debug(f"Cleaned up {len(keys_to_remove)} old cache entries")

        except Exception as e:
            logger.warning(f"Error during cache cleanup: {e}")

    def get_enhancement_stats(self) -> Dict[str, Any]:
        """Get statistics about metadata enhancement usage."""
        return {
            "cache_size": len(self.memory_cache),
            "redis_available": self.redis_client is not None,
            "tmdb_tos_compliant": True,
            "eligibility_filter_stats": self.eligibility_filter.get_stats(),
            "diversity_enforcer_stats": self.diversity_enforcer.get_stats(),
            "boost_factors": {
                "engagement": self.engagement_boost_factor,
                "note": "TMDB boosts removed for ToS compliance"
            }
        }

    def invalidate_metadata(self, key: str) -> bool:
        """Remove one metadata entry from memory and Redis without flushing all metadata."""
        removed = False
        if key in self.memory_cache:
            del self.memory_cache[key]
            removed = True
        if self.redis_client:
            try:
                removed = bool(self.redis_client.delete(f"metadata:{key}")) or removed
            except Exception as e:
                logger.warning(f"Error deleting metadata cache for {key}: {e}")
        return removed

    def clear_cache(self):
        """Clear all cached metadata."""
        self.memory_cache.clear()
        if self.redis_client:
            try:
                # Clear all metadata keys from Redis
                keys = self.redis_client.keys("metadata:*")
                if keys:
                    self.redis_client.delete(*keys)
                    logger.info(f"Cleared {len(keys)} metadata entries from Redis")
            except Exception as e:
                logger.warning(f"Error clearing Redis cache: {e}")

        logger.info("Metadata cache cleared")

    # =========================================================================
    # DEPRECATED METHODS (kept for backward compatibility during migration)
    # These will log warnings and return neutral values
    # =========================================================================

    @property
    def language_boost_factor(self) -> float:
        """DEPRECATED: TMDB language boosting removed for ToS compliance."""
        return 0.0

    @property
    def genre_boost_factor(self) -> float:
        """DEPRECATED: TMDB genre boosting removed for ToS compliance."""
        return 0.0

    @property
    def popularity_boost_factor(self) -> float:
        """DEPRECATED: TMDB popularity boosting removed for ToS compliance."""
        return 0.0

    @property
    def recency_boost_factor(self) -> float:
        """DEPRECATED: TMDB recency boosting removed for ToS compliance."""
        return 0.0

    @property
    def cast_crew_boost_factor(self) -> float:
        """DEPRECATED: TMDB cast/crew boosting removed for ToS compliance."""
        return 0.0
