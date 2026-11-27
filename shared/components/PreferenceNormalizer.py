"""
Normalized onboarding preference contract for the recommendation service.

The backend sends one explicit ``preferences`` object on every recommendation
request. Flask does not validate JSON automatically, so this module performs the
normalization itself. Missing/malformed values always degrade to the
unrestricted default; only ONLY_SELECTED ever becomes a hard original-language
constraint, and genre/vibe signals remain soft ranking signals.
"""

from datetime import date
from typing import Any, Dict, List, Optional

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
        "avoidGenreIds": _positive_ids(_first(data, "avoidGenreIds", "avoid_genre_ids")),
        "softAvoidGenreIds": _positive_ids(_first(data, "softAvoidGenreIds", "soft_avoid_genre_ids")),
        "contentRatingAge": _int(
            _first(data, "contentRatingAge", "content_rating_age"),
            low=0,
            high=99,
            default=99,
        ),
        "excludedTmdbIds": _positive_ids(_first(data, "excludedTmdbIds", "excluded_tmdb_ids")),
    }


def unrestricted_preferences() -> Dict[str, Any]:
    """Same default the backend emits when no onboarding answer was supplied."""
    return normalize_preferences({})
