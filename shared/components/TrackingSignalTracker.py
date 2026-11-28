"""
TrackingSignalTracker: per-user title-tracking ranking signals, backed by Redis.

Completely separate from AvoidedSignalTracker (not_interested / "vibe" signals).
Tracking ratings describe *taste* learned from a title the user actually marked
as watched, while tracking-state ("want") describes intent. Neither may ever be
written into avoided_signals:*, softAvoidGenreIds, or excludedTmdbIds.

Keys:
- tracking_rating:positive:{user_id}   (rating 4-5 when status=watched)
- tracking_rating:soft_avoid:{user_id} (rating 1-2 when status=watched)
- tracking_state:want:{user_id}        (status=want; removed once status changes)

Each key is a Redis hash of genre names / cast-crew person IDs to counts.
HINCRBY is atomic on the Redis server, which matters because the core service
runs with multiple gunicorn workers/threads. Removal mirrors
AvoidedSignalTracker.remove: counts never go negative and empty fields/keys are
cleaned up so a stale duplicate transition cannot keep penalising a user.

TMDB ToS Compliant: values are derived from TMDB metadata, but what is stored is
a behavioral interaction count used as a bounded score multiplier - not a TMDB
feature fed into ML/RL scoring or training. No private note text or TV progress
is ever accepted here.
"""

import logging
from typing import Dict, Iterable, List, Optional

logger = logging.getLogger("tracking-signal-tracker")

SIGNAL_TTL_DEFAULT = 30 * 86400  # 30-day rolling window - old signals decay

# Explicit allow-list: tracker keys must never overlap the avoided-signal namespace.
_SIGNAL_PREFIXES = {
    'positive': 'tracking_rating:positive',
    'soft_avoid': 'tracking_rating:soft_avoid',
    'want': 'tracking_state:want',
}


class TrackingSignalTracker:
    """Redis-backed per-user genre/person counts for title-tracking signals."""

    def __init__(self, redis_client, ttl: int = SIGNAL_TTL_DEFAULT):
        self.redis_client = redis_client
        self.ttl = ttl

    def _key(self, user_id: str, signal_type: str) -> str:
        prefix = _SIGNAL_PREFIXES.get(signal_type)
        if prefix is None:
            raise ValueError(f"Unknown tracking signal type: {signal_type}")
        return f"{prefix}:{user_id}"

    @staticmethod
    def _fields(genres: Optional[Iterable] = None,
                person_ids: Optional[Iterable] = None) -> List[str]:
        fields = []
        for value in genres or []:
            if value is not None and str(value) != '':
                fields.append(str(value))
        for value in person_ids or []:
            if value is not None and str(value) != '':
                fields.append(str(value))
        return fields

    def record(self, user_id: str, signal_type: str,
               genres: Optional[Iterable] = None,
               person_ids: Optional[Iterable] = None) -> None:
        """Increment counts for matching genres / cast-crew IDs."""
        fields = self._fields(genres, person_ids)
        if not fields:
            return
        key = self._key(user_id, signal_type)  # validate before swallowing Redis errors
        try:
            for field in fields:
                self.redis_client.hincrby(key, field, 1)
            self.redis_client.expire(key, self.ttl)
            logger.debug(f"Recorded tracking {signal_type} for user {user_id}: {fields}")
        except Exception as e:
            logger.warning(f"Failed to record tracking {signal_type} for user {user_id}: {e}")

    def remove(self, user_id: str, signal_type: str,
               genres: Optional[Iterable] = None,
               person_ids: Optional[Iterable] = None) -> None:
        """Decrement counts (e.g. after a rating change or leaving watched)."""
        fields = self._fields(genres, person_ids)
        if not fields:
            return
        key = self._key(user_id, signal_type)  # validate before swallowing Redis errors
        try:
            for field in fields:
                remaining = self.redis_client.hincrby(key, field, -1)
                # A stale/duplicate transition must never leave a negative signal.
                if remaining < 0:
                    self.redis_client.hset(key, field, 0)
                if remaining <= 0:
                    self.redis_client.hdel(key, field)

            if self.redis_client.hlen(key) == 0:
                self.redis_client.delete(key)
            else:
                self.redis_client.expire(key, self.ttl)
            logger.debug(f"Removed tracking {signal_type} for user {user_id}: {fields}")
        except Exception as e:
            logger.warning(f"Failed to remove tracking {signal_type} for user {user_id}: {e}")

    def get_counts(self, user_id: str, signal_type: str) -> Dict[str, int]:
        """Return the raw genre-name / person-ID -> count map. Empty on failure."""
        key = self._key(user_id, signal_type)  # validate before swallowing Redis errors
        try:
            raw = self.redis_client.hgetall(key)
            if raw:
                return {str(field): int(count) for field, count in raw.items()}
        except Exception as e:
            logger.debug(f"Failed to load tracking {signal_type} for user {user_id}: {e}")
        return {}

    @staticmethod
    def split_field(field: str):
        """Return ('genre'|'person', value) for a stored hash field."""
        field = str(field)
        return ('person' if field.isdigit() else 'genre', field)

    def get_genre_counts(self, user_id: str, signal_type: str) -> Dict[str, int]:
        """Return only genre-name counts for a signal type."""
        return {
            field: count
            for field, count in self.get_counts(user_id, signal_type).items()
            if not field.isdigit()
        }

    def get_person_counts(self, user_id: str, signal_type: str) -> Dict[str, int]:
        """Return only cast/crew person-ID counts for a signal type."""
        return {
            field: count
            for field, count in self.get_counts(user_id, signal_type).items()
            if field.isdigit()
        }
