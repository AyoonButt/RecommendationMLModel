#!/usr/bin/env python3
"""
Core Recommendations Service
Pure ML recommendations using vector similarity scoring with inter-service communication
Port: 5000
"""

import json
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from functools import wraps
from typing import List, Dict, Any, Optional
import numpy as np
import redis
import requests
from flask import Flask, request, jsonify
from flask.cli import load_dotenv
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '../../shared/components'))

from VectorScorer import compute_scores
from MockRedis import MockRedis
from CandidatePoolCache import CandidatePoolCache
from PreferenceNormalizer import normalize_preferences, normalize_anchor_neighborhood, compute_preference_fingerprint
from SocialContextProcessor import (
    blend_user_vector,
    select_social_candidates,
    enforce_social_diversity,
)

# RL Integration: Import RL-enhanced version
try:
    from RLEnhancedMetadataEnhancer import RLEnhancedMetadataEnhancer, create_rl_enhanced_metadata_enhancer
    RL_AVAILABLE = True
except ImportError:
    RL_AVAILABLE = False

# Fallback to basic MetadataEnhancer if RL not available
from MetadataEnhancer import MetadataEnhancer

# Recommendation Explainer - separate module for generating explanations
from RecommendationExplainer import RecommendationExplainer, create_explainer

# Add path for shared utilities
sys.path.append(os.path.join(os.path.dirname(__file__), '../../shared'))
try:
    from auth.ServiceTokenManager import get_service_token_manager
    from auth.JwtTokenUtil import extract_jwt_token, create_auth_headers, get_token_or_fallback
except ImportError:
    # Fallback if auth modules not available
    get_service_token_manager = None
    extract_jwt_token = None
    create_auth_headers = None
    get_token_or_fallback = None

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
)
logger = logging.getLogger("core-recommendations-service")

# Shared executor for parallel I/O (user vector + candidate fetch, mark_shown fire-and-forget)
_executor = ThreadPoolExecutor(max_workers=8)

# Lightweight process-local counters. Scraped via GET /metrics; reset on restart.
_START_TIME = time.time()
_metrics_lock = threading.Lock()
_metrics: Dict[str, int] = {
    "hybrid_pool_empty_total": 0,
    "hybrid_scoring_error_total": 0,
    "cursor_reset_total": 0,
    "candidate_fetch_total": 0,
}


def _incr_metric(name: str, amount: int = 1) -> None:
    with _metrics_lock:
        _metrics[name] = _metrics.get(name, 0) + amount


# Initialize Flask app
app = Flask(__name__)

def _error_response(message: str) -> Dict:
    """Create an error response"""
    logger.error(message)
    return {
        "error": message,
        "postIds": [],
        "scores": [],
        "explanations": [],
        "totalCount": 0,
        "degraded": True,
        "supplyShortfall": True,
    }


class RecommendationTelemetry:
    def __init__(self):
        self.lock = threading.Lock()
        self.events = []

    def record(self, event: Dict[str, Any]) -> None:
        with self.lock:
            self.events.append(event)
            if len(self.events) > 500:
                del self.events[:-500]

    def snapshot(self) -> Dict[str, Any]:
        with self.lock:
            events = list(self.events)
        by_strategy = {}
        fallbacks = {}
        zero_score = 0
        shortfall = 0
        empty = 0
        for event in events:
            strategy = event.get("rankingStrategy", "unknown")
            by_strategy[strategy] = by_strategy.get(strategy, 0) + 1
            fallback = event.get("fallback")
            if fallback:
                fallbacks[fallback] = fallbacks.get(fallback, 0) + 1
            if event.get("zeroScoreInTopN"):
                zero_score += 1
            if event.get("supplyShortfall"):
                shortfall += 1
            if event.get("engineEmpty"):
                empty += 1
        return {
            "totalRequests": len(events),
            "byStrategy": by_strategy,
            "fallbacks": fallbacks,
            "zeroScoreRequests": zero_score,
            "supplyShortfallRequests": shortfall,
            "emptyRequests": empty,
            "recent": events[-10:],
        }


def require_service_role(func):
    """Require a service JWT and SERVICE role for internal Flask endpoints."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        token = get_token_or_fallback() if get_token_or_fallback else os.environ.get('SERVICE_AUTH_TOKEN', '')
        if not token and extract_jwt_token:
            token = extract_jwt_token()
        if not token:
            return jsonify({"error": "Authentication required"}), 401
        role = request.headers.get('X-Service-Role', '') if request is not None else ''
        if str(role).upper() != 'SERVICE':
            return jsonify({"error": "Service role required"}), 403
        return func(*args, **kwargs)
    return wrapper


class ServiceClient:
    """HTTP client for inter-service communication"""
    
    def __init__(self, base_url: str, timeout: int = 10, jwt_token: str = None):
        self.base_url = base_url.rstrip('/')
        self.timeout = timeout
        self.jwt_token = jwt_token
        # Fallback to environment token if no JWT provided
        if not self.jwt_token:
            self.jwt_token = os.environ.get('SERVICE_AUTH_TOKEN', '')
        
        self.headers = {}
        if self.jwt_token:
            self.headers['Authorization'] = f'Bearer {self.jwt_token}'
            self.headers['X-Service-Role'] = 'SERVICE'
    
    def update_token(self, jwt_token: str):
        """Update the JWT token for this client"""
        self.jwt_token = jwt_token
        if self.jwt_token:
            self.headers['Authorization'] = f'Bearer {self.jwt_token}'
            self.headers['X-Service-Role'] = 'SERVICE'
        else:
            self.headers.pop('Authorization', None)
            self.headers.pop('X-Service-Role', None)
    
    def post(self, endpoint: str, data: Dict) -> Optional[Dict]:
        """Make POST request to service"""
        url = f"{self.base_url}{endpoint}"
        try:
            logger.debug(f"=== SERVICE POST REQUEST ===")
            logger.debug(f"URL: {url}")
            logger.debug(f"Payload keys: {list(data.keys()) if data else 'None'}")
            logger.debug(f"Timeout: {self.timeout}s")

            response = requests.post(url, json=data, headers=self.headers, timeout=self.timeout)

            if response.status_code == 200:
                logger.debug(f"Service POST successful: {url}")
                return response.json()
            else:
                logger.warning(f"=== SERVICE POST FAILED ===")
                logger.warning(f"URL: {url}")
                logger.warning(f"Status code: {response.status_code}")
                try:
                    error_body = response.text[:500]  # Limit error body length
                    logger.warning(f"Response body: {error_body}")
                except:
                    logger.warning("Could not read response body")

                if response.status_code == 401 or response.status_code == 403:
                    logger.error(f"Authentication/Authorization failed for service POST to {endpoint}")
                elif response.status_code == 404:
                    logger.warning(f"Endpoint not found: {url}")
                elif response.status_code >= 500:
                    logger.error(f"Server error from service at {url}")

        except requests.exceptions.Timeout as e:
            logger.error(f"=== SERVICE POST TIMEOUT ===")
            logger.error(f"Request to {url} timed out after {self.timeout}s")
            logger.error(f"Timeout details: {str(e)}")
        except requests.exceptions.ConnectionError as e:
            logger.error(f"=== SERVICE POST CONNECTION ERROR ===")
            logger.error(f"Failed to connect to service at {url}")
            logger.error(f"Connection error details: {str(e)}")
        except requests.exceptions.RequestException as e:
            logger.error(f"=== SERVICE POST REQUEST ERROR ===")
            logger.error(f"Request to {url} failed")
            logger.error(f"Request error details: {str(e)}")
        except Exception as e:
            logger.error(f"=== SERVICE POST UNEXPECTED ERROR ===")
            logger.error(f"Unexpected error during POST to {url}: {e}", exc_info=True)

        return None
    
    def get(self, endpoint: str, params: Dict = None) -> Optional[Dict]:
        """Make GET request to service"""
        try:
            url = f"{self.base_url}{endpoint}"
            
            # Log request details
            logger.info(f"=== API REQUEST ===")
            logger.info(f"Method: GET")
            logger.info(f"URL: {url}")
            logger.info(f"Params: {params}")
            logger.info(f"Headers: {self.headers}")
            
            response = requests.get(url, params=params, headers=self.headers, timeout=self.timeout)
            
            # Log response details
            logger.info(f"=== API RESPONSE ===")
            logger.info(f"Status Code: {response.status_code}")
            logger.info(f"Response Headers: {dict(response.headers)}")
            
            if response.status_code == 200:
                response_data = response.json()
                logger.info(f"Response Body: {response_data}")
                return response_data
            else:
                # Log error response body for debugging
                try:
                    error_body = response.text
                    logger.warning(f"Service request failed: {url}, status: {response.status_code}")
                    logger.warning(f"Error response body: {error_body}")
                except:
                    logger.warning(f"Service request failed: {url}, status: {response.status_code} (could not read response body)")
                
        except Exception as e:
            logger.error(f"Service communication error: {e}")
        
        return None

class CoreRecommendationsService:
    """Core ML recommendation service without social dependencies"""

    FEEDBACK_SUMMARY_TTL = 30 * 24 * 3600
    ML_PROMOTE_POSITIVES = 10
    ML_PROMOTE_GENRES = 5
    ML_MIN_NONZERO_DIMS = 8
    ML_DEMOTE_POSITIVES = 8
    ML_DEMOTE_GENRES = 4
    ML_STAGE_HOLD_SECONDS = 300
    ML_STREAK_SECONDS = 30

    def __init__(self):
        """Initialize the core recommendations service"""
        self.cursor_tracker = {}
        self._cursor_lock = threading.RLock()
        self.telemetry = RecommendationTelemetry()
        self.current_jwt_token = None
        load_dotenv()

        # Service URLs
        self.api_base_url = os.environ.get('SPRING_API_URL', 'http://10.234.49.210:8080')
        self.comment_service_url = os.environ.get('COMMENT_SERVICE_URL', 'http://10.234.49.210:8080')
        
        # Initialize service clients (will be updated with JWT tokens per request)
        self.comment_client = ServiceClient(self.comment_service_url)

        # Use SERVICE_AUTH_TOKEN from environment for authentication
        logger.info("=== SERVICE TOKEN INITIALIZATION ===")
        self.current_jwt_token = os.environ.get('SERVICE_AUTH_TOKEN')
        if self.current_jwt_token:
            token_preview = self.current_jwt_token[:20] + "..." if len(self.current_jwt_token) > 20 else self.current_jwt_token
            logger.info(f"SERVICE_AUTH_TOKEN loaded from environment")
            logger.info(f"Token preview: {token_preview}")
            logger.info(f"Token length: {len(self.current_jwt_token)} characters")
            # Basic JWT validation (check if it looks like a JWT)
            if self.current_jwt_token.count('.') == 2:
                logger.info("Token format: Valid JWT structure (header.payload.signature)")
            else:
                logger.warning(f"Token format: Does NOT look like a JWT (expected 2 dots, found {self.current_jwt_token.count('.')})")
        else:
            logger.error("=== TOKEN INITIALIZATION FAILED ===")
            logger.error("SERVICE_AUTH_TOKEN is NOT set in environment")
            logger.error("The service will NOT be able to authenticate API requests!")
            logger.error("Please set SERVICE_AUTH_TOKEN in your .env file or environment")

        # Redis configuration
        redis_host = os.environ.get('REDIS_HOST', 'localhost')
        redis_port = int(os.environ.get('REDIS_PORT', 6379))
        redis_password = os.environ.get('REDIS_PASSWORD', '')
        redis_ssl = os.environ.get('REDIS_SSL', 'False').lower() == 'true'
        redis_timeout = int(os.environ.get('REDIS_TIMEOUT', 10))

        # Connect to Redis/Valkey
        logger.info(f"Connecting to Redis at {redis_host}:{redis_port}")
        is_local_dev = os.environ.get('LOCAL_DEV', 'True').lower() == 'true'

        if is_local_dev:
            logger.info("Using MockRedis for local development")
            self.redis_client = MockRedis(decode_responses=True)
        else:
            logger.info(f"Connecting to Redis at {redis_host}:{redis_port}")
            try:
                connection_args = {
                    'host': redis_host,
                    'port': redis_port,
                    'decode_responses': True,
                    'ssl': redis_ssl,
                    'socket_timeout': redis_timeout,
                    'socket_connect_timeout': redis_timeout,
                    'socket_keepalive': True,
                    'health_check_interval': 30,
                    'retry_on_timeout': True
                }

                if redis_password:
                    connection_args['password'] = redis_password

                self.redis_client = redis.Redis(**connection_args)
                self.redis_client.ping()
                self.redis_client.client_setname("core-recommendation-service")
                logger.info("Successfully connected to Redis")
            except Exception as e:
                logger.error(f"Failed to connect to Redis: {e}")
                logger.info("Falling back to MockRedis")
                self.redis_client = MockRedis(decode_responses=True)

        # Cache keys for vectors
        self.user_vector_key_prefix = "user_vector:"
        self.post_vector_key_prefix = "post_vector:"
        self.vector_cache_ttl = 3600  # 1 hour
        self.zero_vector_cache_ttl = int(os.environ.get('ZERO_VECTOR_CACHE_TTL', 60))

        self._pool_fingerprints = {}

        # Candidate pool cache
        self.pool_enabled = os.environ.get('POOL_ENABLED', 'true').lower() == 'true'
        pool_ttl = int(os.environ.get('POOL_TTL', 86400))
        self.pool_cache = CandidatePoolCache(self.redis_client, pool_ttl=pool_ttl)
        logger.info(f"Candidate pool cache initialized (enabled={self.pool_enabled}, ttl={pool_ttl}s, cap=200)")

        # Social context (followed-user taste) integration — feature-flagged, default off
        self.social_context_enabled = os.environ.get('SOCIAL_CONTEXT_ENABLED', 'false').lower() == 'true'
        self.social_vector_max_weight = float(os.environ.get('SOCIAL_VECTOR_MAX_WEIGHT', '0.35'))
        self.social_min_friends = int(os.environ.get('SOCIAL_MIN_FRIENDS', '3'))
        self.social_candidate_ratio = float(os.environ.get('SOCIAL_CANDIDATE_RATIO', '0.2'))
        self.social_context_timeout = float(os.environ.get('SOCIAL_CONTEXT_TIMEOUT_MS', '1500')) / 1000.0
        self.social_diversity_max_consecutive = int(os.environ.get('SOCIAL_DIVERSITY_MAX_CONSECUTIVE', '2'))
        logger.info(f"Social context integration: enabled={self.social_context_enabled}, "
                    f"max_vector_weight={self.social_vector_max_weight}, "
                    f"min_friends={self.social_min_friends}, "
                    f"candidate_ratio={self.social_candidate_ratio}")

        # Initialize service token manager
        logger.info("=== SERVICE TOKEN MANAGER INITIALIZATION ===")
        self.token_manager = None
        token_before_manager = self.current_jwt_token
        logger.info(f"Token state before manager init: {'SET' if token_before_manager else 'NOT SET'}")

        if get_service_token_manager:
            logger.info("ServiceTokenManager is available, attempting API token request...")
            try:
                self.token_manager = get_service_token_manager("core-recommendations")
                # Try to get token from API
                if self.token_manager.request_service_token(self.api_base_url):
                    logger.info("Successfully obtained service token from API")
                    # Update current JWT token with the new one from API
                    self.current_jwt_token = self.token_manager.get_access_token()
                    logger.info(f"Updated current_jwt_token with API token (length: {len(self.current_jwt_token) if self.current_jwt_token else 0})")
                else:
                    logger.warning("Could not obtain service token from API, falling back to environment variable")
                    # Fall back to environment variable
                    env_token = os.environ.get('SERVICE_AUTH_TOKEN')
                    if env_token:
                        self.current_jwt_token = env_token
                        logger.info(f"Using service token from environment variable (length: {len(env_token)})")
                    else:
                        logger.error("=== CRITICAL: NO SERVICE TOKEN AVAILABLE ===")
                        logger.error("API token request failed AND SERVICE_AUTH_TOKEN not set in environment")
                logger.info("Service token manager initialized")
            except Exception as e:
                logger.warning(f"Could not initialize service token manager: {e}")
                # Fall back to environment variable
                env_token = os.environ.get('SERVICE_AUTH_TOKEN')
                if env_token:
                    self.current_jwt_token = env_token
                    logger.info(f"Using service token from environment variable as fallback (length: {len(env_token)})")
                else:
                    logger.error("=== CRITICAL: NO SERVICE TOKEN AVAILABLE ===")
                    logger.error(f"Token manager init failed: {e}")
                    logger.error("SERVICE_AUTH_TOKEN also not set in environment")
        else:
            logger.info("ServiceTokenManager not available, relying on environment token only")

        # Final token status check
        logger.info("=== FINAL TOKEN STATUS ===")
        if self.current_jwt_token:
            logger.info(f"Service token is SET (length: {len(self.current_jwt_token)} chars)")
        else:
            logger.error("Service token is NOT SET - API calls requiring auth will FAIL!")

        # Initialize metadata enhancer (RL-enhanced if available)
        # RL disabled by default until performance is optimized
        self.rl_enabled = os.environ.get('RL_ENABLED', 'true').lower() == 'true'

        if RL_AVAILABLE and self.rl_enabled:
            try:
                # RL configuration
                rl_config = {
                    'integration': {
                        'enabled': True,
                        'learning_mode': os.environ.get('RL_LEARNING_MODE', 'online'),
                        'a_b_test_ratio': float(os.environ.get('RL_AB_TEST_RATIO', '0.5')),
                        'safety_threshold': 0.1,
                        'warmup_interactions': int(os.environ.get('RL_WARMUP_INTERACTIONS', '10'))
                    },
                    'experience': {
                        'buffer_size': 10000,
                        'session_timeout': 30
                    },
                    'reward': {
                        'mapping': {
                            'like': 0.6, 'save': 1.0, 'not_interested': -0.9,
                            'more_info': 0.3, 'skip': -0.2, 'share': 0.8
                        },
                        'shaping_weights': {
                            'exploration': 0.15, 'engagement': 0.20,
                            'diversity': 0.10, 'novelty': 0.10, 'long_term': 0.25
                        }
                    },
                    'embeddings': {
                        'user_dim': int(os.environ.get('EMBEDDING_DIM', '32')),
                        'post_dim': int(os.environ.get('EMBEDDING_DIM', '32'))
                    },
                    'bandit': {
                        'action_space': {'total_actions': 20, 'action_encoding_dim': 10},
                        'exploration': {
                            'strategy': os.environ.get('RL_EXPLORATION_STRATEGY', 'epsilon_greedy'),
                            'epsilon': float(os.environ.get('RL_EPSILON', '0.1'))
                        }
                    },
                    'performance': {
                        'max_workers': 4,
                        'max_processing_time': 0.1,
                        'fallback_enabled': True
                    },
                    'api_base_url': self.api_base_url
                }

                self.metadata_enhancer = create_rl_enhanced_metadata_enhancer(
                    api_base_url=self.api_base_url,
                    redis_client=self.redis_client,
                    rl_config=rl_config
                )
                logger.info("RL-Enhanced MetadataEnhancer initialized with RL agent active")
            except Exception as e:
                logger.error(f"Failed to initialize RL components: {e}", exc_info=True)
                logger.warning("Falling back to basic MetadataEnhancer")
                self.metadata_enhancer = MetadataEnhancer(self.api_base_url, self.redis_client)
                self.rl_enabled = False
        else:
            self.metadata_enhancer = MetadataEnhancer(self.api_base_url, self.redis_client)
            if not RL_AVAILABLE:
                logger.warning("RL components not available, using basic MetadataEnhancer")
            else:
                logger.info("RL disabled via environment, using basic MetadataEnhancer")
        
        # Store the current JWT token for this request
        # If we have a token from the token manager, update all clients
        if hasattr(self, 'current_jwt_token') and self.current_jwt_token:
            self.comment_client.update_token(self.current_jwt_token)
            # Also update the metadata enhancer with the JWT token
            if hasattr(self.metadata_enhancer, 'set_jwt_token'):
                self.metadata_enhancer.set_jwt_token(self.current_jwt_token)
            logger.info("Updated all service clients and metadata enhancer with token from API")

        # Initialize Recommendation Explainer (shares metadata cache with enhancer)
        self.explainer = create_explainer(
            api_base_url=self.api_base_url,
            metadata_cache=self.metadata_enhancer.memory_cache
        )
        logger.info("RecommendationExplainer initialized")

        # Final startup summary
        logger.info("=" * 60)
        logger.info("=== CORE RECOMMENDATIONS SERVICE STARTUP SUMMARY ===")
        logger.info("=" * 60)
        logger.info(f"API Base URL: {self.api_base_url}")
        logger.info(f"Auth Token Status: {'CONFIGURED' if self.current_jwt_token else 'NOT CONFIGURED - API AUTH WILL FAIL!'}")
        if self.current_jwt_token:
            logger.info(f"  Token Length: {len(self.current_jwt_token)} chars")
            logger.info(f"  Token Format: {'Valid JWT' if self.current_jwt_token.count('.') == 2 else 'INVALID (not a JWT)'}")
        logger.info(f"RL Enabled: {self.rl_enabled}")
        logger.info(f"Pool Enabled: {self.pool_enabled}")
        logger.info("=" * 60)

        logger.info(f"Initialized Core Recommendations Service on port 5000")

    def _login_to_api(self):
        """Login to Spring API and get JWT token"""
        try:
            username = os.environ.get('SERVICE_USERNAME', 'ml-service')
            password = os.environ.get('SERVICE_PASSWORD', '')

            if not password:
                logger.warning("SERVICE_PASSWORD not set, skipping service login")
                return

            response = requests.post(
                f"{self.api_base_url}/api/auth/service-login",
                json={"username": username, "password": password},
                timeout=10
            )
            if response.status_code == 200:
                data = response.json()
                self.current_jwt_token = data.get('accessToken')
                logger.info("Successfully authenticated with Spring API")
            else:
                logger.error(f"Service login failed: {response.status_code}")
        except Exception as e:
            logger.error(f"Failed to login to API: {e}")

    def _update_jwt_token(self, jwt_token: str = None):
        """Update JWT token for all service clients and metadata enhancer"""
        if jwt_token:
            self.current_jwt_token = jwt_token
            self.comment_client.update_token(jwt_token)
            # Also update the metadata enhancer
            if hasattr(self.metadata_enhancer, 'set_jwt_token'):
                self.metadata_enhancer.set_jwt_token(jwt_token)
        elif get_token_or_fallback and not self.current_jwt_token:
            # Try to get token from request or fallback
            fallback_token = get_token_or_fallback()
            if fallback_token:
                self.current_jwt_token = fallback_token
                self.comment_client.update_token(fallback_token)
                # Also update the metadata enhancer
                if hasattr(self.metadata_enhancer, 'set_jwt_token'):
                    self.metadata_enhancer.set_jwt_token(fallback_token)

    def _feedback_summary_key(self, user_id: Any) -> str:
        return f"feedback_summary:{user_id}"

    def _feedback_stage_key(self, user_id: Any) -> str:
        return f"feedback_stage:{user_id}"

    def _load_json_key(self, key: str) -> Dict[str, Any]:
        try:
            raw = self.redis_client.get(key)
            if not raw:
                return {}
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8")
            value = json.loads(raw)
            return value if isinstance(value, dict) else {}
        except Exception as e:
            logger.warning(f"Could not read JSON cache key {key}: {e}")
            return {}

    def _save_json_key(self, key: str, value: Dict[str, Any], ttl: int = FEEDBACK_SUMMARY_TTL) -> None:
        try:
            self.redis_client.setex(key, ttl, json.dumps(value, separators=(",", ":")))
        except Exception as e:
            logger.warning(f"Could not write JSON cache key {key}: {e}")

    def get_feedback_summary(self, user_id: Any) -> Dict[str, Any]:
        defaults = normalize_preferences({})
        summary = self._load_json_key(self._feedback_summary_key(user_id))
        normalized = normalize_preferences(summary)
        for key in (
            "likedTmdbKeys", "dislikedTmdbKeys", "feedbackVersion",
            "positiveCount", "genreCount", "feedbackUpdatedAt",
        ):
            value = summary.get(key, defaults.get(key))
            if key in ("likedTmdbKeys", "dislikedTmdbKeys", "feedbackVersion", "positiveCount", "genreCount"):
                value = normalized[key]
            normalized[key] = value
        return normalized

    def store_feedback_summary(self, user_id: Any, payload: Dict[str, Any]) -> Dict[str, Any]:
        incoming = normalize_preferences(payload or {})
        existing = self.get_feedback_summary(user_id)
        incoming_version = int(incoming.get("feedbackVersion") or 0)
        existing_version = int(existing.get("feedbackVersion") or 0)
        if incoming_version < existing_version:
            logger.info(f"Ignoring stale feedback summary for user {user_id}: {incoming_version} < {existing_version}")
            return existing

        updated_at = str((payload or {}).get("feedbackUpdatedAt") or "").strip()
        if not updated_at:
            updated_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        summary = {
            "likedTmdbKeys": incoming["likedTmdbKeys"],
            "dislikedTmdbKeys": incoming["dislikedTmdbKeys"],
            "feedbackVersion": incoming_version,
            "feedbackUpdatedAt": updated_at,
            "positiveCount": incoming["positiveCount"],
            "genreCount": incoming["genreCount"],
        }
        self._save_json_key(self._feedback_summary_key(user_id), summary)
        logger.info(
            f"Stored feedback summary for user {user_id}: version={incoming_version} "
            f"positives={summary['positiveCount']} genres={summary['genreCount']}"
        )
        return summary

    def _feedback_for_stage(self, user_id: Any, preferences: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        request_feedback = normalize_preferences(preferences or {})
        if (int(request_feedback.get("feedbackVersion") or 0) > 0
                and (request_feedback["positiveCount"] > 0
                     or request_feedback["likedTmdbKeys"]
                     or request_feedback["dislikedTmdbKeys"])):
            request_feedback["feedbackSource"] = "request"
            return request_feedback

        summary = self.get_feedback_summary(user_id)
        if (int(summary.get("feedbackVersion") or 0) > 0
                or summary["positiveCount"] > 0
                or summary["likedTmdbKeys"]):
            summary["feedbackSource"] = "summary"
            return summary
        return None

    def _update_stage_state(self, user_id: Any, passed: bool, reasons: List[str],
                            feedback: Optional[Dict[str, Any]]) -> str:
        key = self._feedback_stage_key(user_id)
        state = self._load_json_key(key)
        current = state.get("strategy") if state.get("strategy") in ("ml", "hybrid") else "hybrid"
        now = time.time()
        feedback_version = int((feedback or {}).get("feedbackVersion") or 0)

        if passed and current == "hybrid":
            passed_at = float(state.get("passedAt") or 0)
            if passed_at and now - passed_at >= self.ML_STREAK_SECONDS:
                current = "ml"
                state.update({
                    "strategy": "ml",
                    "lastChangedAt": now,
                    "passedAt": 0,
                    "failStreak": 0,
                })
            else:
                state["passedAt"] = passed_at or now
        elif not passed:
            if current == "ml":
                fail_streak = int(state.get("failStreak") or 0) + 1
                if (fail_streak >= 2
                        and now - float(state.get("lastChangedAt") or 0) >= self.ML_STAGE_HOLD_SECONDS):
                    current = "hybrid"
                    state.update({
                        "strategy": "hybrid",
                        "lastChangedAt": now,
                        "failStreak": 0,
                        "passedAt": 0,
                    })
                else:
                    state["failStreak"] = fail_streak
            else:
                state.update({"passedAt": 0, "failStreak": 0})

        state.update({
            "feedbackVersion": max(feedback_version, int(state.get("feedbackVersion") or 0)),
            "lastReasons": reasons,
            "lastCheckedAt": now,
        })
        self._save_json_key(key, state)
        return current

    def _stage_gate(self, user_id: str, preferences: Dict[str, Any]) -> Dict[str, Any]:
        metadata = self.metadata_enhancer._get_cached_metadata(f"user:{user_id}") or {}
        inner = metadata.get("more_info", metadata) if isinstance(metadata, dict) else {}
        feedback = self._feedback_for_stage(user_id, preferences)

        if feedback:
            positives = int(feedback.get("positiveCount") or 0)
            genre_count = max(
                int(feedback.get("genreCount") or 0),
                len(preferences.get("genreIds") or []),
            )
        else:
            positives = int(inner.get("likeCount", 0) or 0) + int(inner.get("saveCount", 0) or 0)
            genre_weights = inner.get("interestWeights") or {}
            learned_genres = sum(
                1 for value in genre_weights.values()
                if isinstance(value, (int, float)) and value > 0.2
            )
            genre_count = max(learned_genres, len(preferences.get("genreIds") or []))

        user_vector = self._get_user_vector(user_id)
        nonzero_dims = int(np.count_nonzero(np.abs(user_vector) > 1e-4)) if user_vector is not None else 0

        reasons = []
        if not feedback and not inner:
            reasons.append("metadata_missing")
        if positives < self.ML_PROMOTE_POSITIVES:
            reasons.append("positives_lt_10")
        if genre_count < self.ML_PROMOTE_GENRES:
            reasons.append("genres_lt_5")
        if nonzero_dims < self.ML_MIN_NONZERO_DIMS:
            reasons.append("vector_degenerate")
        passed = not reasons
        strategy = self._update_stage_state(user_id, passed, reasons, feedback)
        return {
            "strategy": strategy,
            "passed": passed and strategy == "ml",
            "reasons": reasons,
            "positives": positives,
            "genres": genre_count,
            "nonZeroDims": nonzero_dims,
            "feedbackSource": (feedback or {}).get("feedbackSource", "metadata"),
        }

    def get_recommendations(self, request_data: Dict[str, Any], jwt_token: str = None) -> Dict[str, Any]:
        """
        Process a recommendation request and return recommended posts

        Args:
            request_data: Dictionary containing the recommendation request parameters
                - userId: User ID (required)
                - contentType: Type of content ("posts" or "trailers")
                - limit: Number of recommendations (default: 20)
                - includeExplanations: Whether to include explanations (default: True)

        Returns:
            Dictionary containing recommended posts with scores and explanations
        """
        try:
            # Update JWT token for this request
            self._update_jwt_token(jwt_token)

            # Extract essential request parameters
            user_id = request_data.get("userId")
            if not user_id:
                return _error_response("userId is required")

            content_type = request_data.get("contentType", "posts")
            limit = request_data.get("limit", 20)
            include_explanations = request_data.get("includeExplanations", True)
            preferences = normalize_preferences(request_data.get("preferences"))
            anchor_weights = normalize_anchor_neighborhood(
                request_data.get("anchorNeighborhood") or request_data.get("anchor_neighborhood")
            )
            ranking_strategy = str(request_data.get("rankingStrategy") or "").lower()
            preview_alignment = bool(request_data.get("previewAlignment", False))

            logger.info(f"Processing recommendation request for user {user_id}, "
                       f"content type: {content_type}, "
                       f"language preference: {preferences['contentLanguagePreference']}")
            logger.info(
                "Preference payload for user %s: genres=%s avoid=%s softAvoid=%s subs=%s "
                "excluded=%d ratingAge=%s dates=[%s..%s] durations=[%s-%s/%s-%s] lang=%s/%s",
                user_id, preferences.get('genreIds'), preferences.get('avoidGenreIds'),
                preferences.get('softAvoidGenreIds'), preferences.get('subscriptions'),
                len(preferences.get('excludedTmdbIds') or []), preferences.get('contentRatingAge'),
                preferences.get('oldestDate') or '-', preferences.get('recentDate') or '-',
                preferences.get('minMovie'), preferences.get('maxMovie'),
                preferences.get('minTV'), preferences.get('maxTV'),
                preferences.get('language') or '-', preferences.get('region') or '-',
            )

            # Get base recommendations
            stage_gate = None
            if content_type == "trailers":
                result = self.get_trailer_recommendations(
                    user_id=user_id, limit=limit, jwt_token=jwt_token,
                    include_explanations=include_explanations,
                    preferences=preferences
                )
            else:
                if ranking_strategy in ("hybrid", "preview") or preview_alignment:
                    effective_strategy = "hybrid"
                elif ranking_strategy == "ml":
                    effective_strategy = "ml"
                else:
                    stage_gate = self._stage_gate(user_id, preferences)
                    effective_strategy = stage_gate["strategy"]
                if effective_strategy == "hybrid":
                    result = self.get_hybrid_recommendations(
                        user_id=user_id, limit=limit, jwt_token=jwt_token,
                        include_explanations=include_explanations,
                        raw_preferences=request_data.get("preferences"),
                        anchor_neighborhood=anchor_weights
                    )
                else:
                    result = self.get_post_recommendations(
                        user_id=user_id, limit=limit, jwt_token=jwt_token,
                        include_explanations=include_explanations,
                        preferences=preferences,
                        anchor_neighborhood=anchor_weights
                    )
                if stage_gate:
                    result["stageGate"] = stage_gate

            scores = [float(s) for s in result.get("scores", [])[:max(int(limit), 1)]]
            self.telemetry.record({
                "userId": user_id,
                "contentType": content_type,
                "rankingStrategy": result.get("rankingStrategy", effective_strategy if content_type != "trailers" else "trailers"),
                "fallback": result.get("fallback"),
                "returned": len(result.get("postIds", [])),
                "zeroScoreInTopN": any(s == 0.0 for s in scores),
                "supplyShortfall": bool(result.get("supplyShortfall")),
                "poolExhausted": bool(result.get("poolExhausted")),
                "engineEmpty": len(result.get("postIds", [])) == 0,
            })

            # Add metadata to response
            result["contentType"] = content_type
            return result

        except Exception as e:
            logger.error(f"Error processing recommendation request: {str(e)}", exc_info=True)
            return _error_response(f"Error processing recommendation request: {str(e)}")

    def get_hybrid_recommendations(self, user_id: str, limit: int = 20,
                                   jwt_token: str = None, include_explanations: bool = True,
                                   raw_preferences: Optional[Dict[str, Any]] = None,
                                   anchor_neighborhood: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
        """Hybrid (preview-constrained) ranking. Uses the same cursor/seen/
        pagination pipeline as the ALL pool, but fetches only preview-eligible
        candidates (pool_mode=PREVIEW). Ranking reuses _score_candidates."""
        try:
            self._update_jwt_token(jwt_token)
            start_time = time.time()
            logger.info(f"=== HYBRID RECOMMENDATIONS REQUEST for user {user_id} ===")
            pool_exhausted = False

            user_vector = self._get_user_vector(user_id)
            if user_vector is None:
                logger.warning(f"No user vector for {user_id}; hybrid will rank the preview pool by metadata")
                user_vector = np.zeros(64, dtype=np.float32)

            preferences = normalize_preferences(raw_preferences)
            anchor_weights = normalize_anchor_neighborhood(anchor_neighborhood)
            fetch_limit = max(limit * 2, 50)
            fingerprint = compute_preference_fingerprint(preferences, user_vector)
            pool_key = "posts-preview"
            with self._cursor_lock:
                self._pool_fingerprints[str(user_id)] = fingerprint
                mem = self.cursor_tracker.get(user_id, {}).get(pool_key, {})
            persisted = self.pool_cache.load_cursor(user_id, pool_key, fingerprint)
            cursor = mem.get("cursor") or persisted.get("cursor")

            # Same cursor/seen/pagination pipeline as the ALL pool; only the
            # eligibility constraint differs (pool_mode=PREVIEW).
            candidate_data = self._fetch_fresh_candidates(
                user_id=user_id,
                fetch_limit=fetch_limit,
                content_type="POSTS",
                cursor=cursor,
                high_quality_cursor=None,
                pool_content_type=pool_key,
                fingerprint=fingerprint,
                pool_mode="PREVIEW",
                seen_key="posts"
            )

            candidate_depth = len(candidate_data.get("vectors", {}))

            # Rotation exhausted: first restart the cursor while KEEPING the
            # shown set so the retry serves genuinely unseen leftovers. Only when
            # the pool is fully consumed do we clear shown and rotate from the
            # top — the old behavior cleared both on first exhaustion, which
            # re-served the same top page on every request for small pools
            # ("same recommendations over and over").
            if candidate_depth == 0 and self.pool_enabled:
                logger.info(f"Preview pool exhausted for user {user_id}; retrying with seen-set kept")
                _incr_metric("cursor_reset_total")
                self.pool_cache.save_cursor(user_id, pool_key, None, None, fingerprint)
                candidate_data = self._fetch_fresh_candidates(
                    user_id=user_id,
                    fetch_limit=fetch_limit,
                    content_type="POSTS",
                    cursor=None,
                    high_quality_cursor=None,
                    pool_content_type=pool_key,
                    fingerprint=fingerprint,
                    pool_mode="PREVIEW",
                    seen_key="posts"
                )
                candidate_depth = len(candidate_data.get("vectors", {}))
                if candidate_depth == 0:
                    logger.info(f"Preview pool fully served for user {user_id}; clearing seen and restarting rotation")
                    pool_exhausted = True
                    self.pool_cache.clear_shown(user_id, "posts", fingerprint)
                    # Drop stale pool vectors too: fresh SQL excludes posts the
                    # user has interacted with, but cached pool entries could
                    # otherwise re-surface them after the seen-set clear.
                    self.pool_cache.invalidate(user_id, pool_key)
                    candidate_data = self._fetch_fresh_candidates(
                        user_id=user_id,
                        fetch_limit=fetch_limit,
                        content_type="POSTS",
                        cursor=None,
                        high_quality_cursor=None,
                        pool_content_type=pool_key,
                        fingerprint=fingerprint,
                        pool_mode="PREVIEW",
                        seen_key="posts"
                    )
                    candidate_depth = len(candidate_data.get("vectors", {}))

            if candidate_depth == 0:
                # Never leak ALL-pool content into a PREVIEW response. Let the
                # outer Spring recommendation fallback chain handle degradation.
                _incr_metric("hybrid_pool_empty_total")
                logger.warning(f"No preview-pool candidates for user {user_id}; returning supply shortfall")
                return {
                    "postIds": [],
                    "scores": [],
                    "explanations": [],
                    "totalCount": 0,
                    "processingTime": time.time() - start_time,
                    "rankingStrategy": "hybrid",
                    "fallback": None,
                    "supplyShortfall": True,
                    "poolExhausted": pool_exhausted,
                    "degraded": True,
                    "candidateDepth": 0,
                    "eligibleDepth": 0,
                    "hasMore": candidate_data.get("hasMore", False),
                    "nextCursor": candidate_data.get("nextCursor"),
                    "distribution": candidate_data.get("distribution", {}),
                }

            scoring_result = self._score_candidates(
                user_id=user_id, user_vector=user_vector, candidate_data=candidate_data,
                content_type="posts", preferences=preferences, hybrid=True,
                anchor_weights=anchor_weights
            )
            top_results = list(scoring_result["scored_posts"][:limit])
            eligible_depth = len(scoring_result["scored_posts"])

            final_post_ids = [int(post_id) for post_id, _ in top_results]
            final_scores = [float(score) for _, score in top_results]
            next_cursor = candidate_data.get("nextCursor")

            if self.pool_enabled and final_post_ids:
                # Shared seen set across pools: a post surfaced by either pool
                # should not reappear when the user changes strategy.
                _executor.submit(self.pool_cache.mark_shown, user_id, "posts", final_post_ids, fingerprint)

            explanations = []
            if include_explanations and final_post_ids:
                explanations = self._generate_explanations(
                    user_id=user_id, post_ids=final_post_ids,
                    base_scores=scoring_result["base_scores"],
                    enhanced_scores=scoring_result["enhanced_scores"],
                    rl_actions=scoring_result.get("rl_actions", []), content_type="posts"
                )

            processing_time = time.time() - start_time
            logger.info(f"=== HYBRID RECOMMENDATIONS COMPLETE for user {user_id}: "
                        f"{len(final_post_ids)} posts in {processing_time:.3f}s ===")
            return {
                "postIds": final_post_ids,
                "scores": final_scores,
                "explanations": explanations,
                "totalCount": len(final_post_ids),
                "processingTime": processing_time,
                "rankingStrategy": "hybrid",
                "fallback": None,
                "supplyShortfall": len(final_post_ids) < limit,
                "poolExhausted": pool_exhausted,
                "candidateDepth": candidate_depth,
                "eligibleDepth": eligible_depth,
                "hasMore": candidate_data.get("hasMore", False),
                "nextCursor": next_cursor,
                "distribution": candidate_data.get("distribution", {}),
            }
        except Exception as e:
            logger.error(f"Error getting hybrid recommendations: {str(e)}", exc_info=True)
            return _error_response(f"Error getting hybrid recommendations: {str(e)}")

    def get_post_recommendations(self, user_id: str, limit: int = 20,
                                  jwt_token: str = None, include_explanations: bool = True,
                                  preferences: Optional[Dict[str, Any]] = None,
                                  anchor_neighborhood: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
        """Get post recommendations using the vector similarity scoring"""
        try:
            # Update JWT token for this request
            self._update_jwt_token(jwt_token)
            anchor_weights = normalize_anchor_neighborhood(anchor_neighborhood)

            start_time = time.time()
            logger.info(f"=== POST RECOMMENDATIONS REQUEST for user {user_id} ===")
            logger.info(f"Request params - limit: {limit}, include_explanations: {include_explanations}")
            pool_exhausted = False

            fetch_limit = limit * 2  # Get more candidates for better selection
            logger.info(f"Fetching user vector for user {user_id}...")
            future_user_vec = _executor.submit(self._get_user_vector, user_id)
            future_social = _executor.submit(
                self._fetch_social_context, user_id, "POSTS"
            ) if self.social_context_enabled else None

            user_vector = future_user_vec.result()
            if user_vector is None:
                logger.error(f"Failed to retrieve user vector for user {user_id} - aborting request")
                return _error_response(f"Could not retrieve vector for user {user_id}")
            logger.info(f"User vector retrieved successfully. Shape: {user_vector.shape}")

            preferences = normalize_preferences(preferences)
            fingerprint = compute_preference_fingerprint(preferences, user_vector)
            logger.info(f"Pool fingerprint for user {user_id} [posts]: {fingerprint}")
            with self._cursor_lock:
                self._pool_fingerprints[str(user_id)] = fingerprint
            future_pool = _executor.submit(
                self.pool_cache.pull_candidates, user_id, "posts", fingerprint
            ) if self.pool_enabled else None

            social_context = None
            if future_social is not None:
                try:
                    social_context = future_social.result()
                except Exception as social_err:
                    logger.warning(f"Social context fetch failed (non-fatal): {social_err}")
            user_vector, social_meta = blend_user_vector(
                user_vector, social_context,
                max_weight=self.social_vector_max_weight,
                min_friends=self.social_min_friends
            )
            if social_meta["applied"]:
                logger.info(f"Social vector blend applied for user {user_id}: "
                            f"weight={social_meta['blendWeight']}, friends={social_meta['friendCount']}")

            # Get cursors — Redis-persisted state survives restarts; fall back to in-memory
            persisted = self.pool_cache.load_cursor(user_id, "posts", fingerprint)
            with self._cursor_lock:
                mem = self.cursor_tracker.get(user_id, {}).get("posts", {})
            cursor = mem.get("cursor") or persisted.get("cursor")
            high_quality_cursor = mem.get("highQualityCursor") or persisted.get("highQualityCursor")
            logger.info(f"Pagination state - cursor: {cursor}, highQualityCursor: {high_quality_cursor}")

            pool_vectors = {}
            if future_pool is not None:
                try:
                    pool_vectors = future_pool.result()
                    logger.info(f"Pool pull: {len(pool_vectors)} unseen candidates available for user {user_id}")
                except Exception as pool_err:
                    logger.warning(f"Pool pull failed (non-fatal): {pool_err}")

            if pool_vectors and preferences:
                rejected = self.metadata_enhancer.filter_hard_rejected(pool_vectors.keys(), preferences)
                if rejected:
                    for post_id in rejected:
                        pool_vectors.pop(post_id, None)
                    logger.info(f"Filtered {len(rejected)} hard-rejected pooled post candidates "
                                f"for user {user_id}")

            # Always fetch fresh candidates from the API so interaction data (e.g. new
            # likes) is re-validated on every request — the pool alone can go stale for
            # up to its TTL and must never be served without this check. Paginates for
            # more if filtering leaves too few, rather than re-showing seen content.
            logger.info(f"Fetching {fetch_limit} candidates from API (pool has {len(pool_vectors)})...")
            candidate_data = self._fetch_fresh_candidates(
                user_id=user_id,
                fetch_limit=fetch_limit,
                content_type="POSTS",
                cursor=cursor,
                high_quality_cursor=high_quality_cursor,
                pool_content_type="posts",
                fingerprint=fingerprint
            )
            fresh_vectors = candidate_data["vectors"]
            # Merge pool candidates into fresh fetch (fresh wins on collision)
            if pool_vectors:
                merged = dict(pool_vectors)
                merged.update(fresh_vectors)
                candidate_data["vectors"] = merged
                logger.info(f"Merged {len(pool_vectors)} pool + {len(fresh_vectors)} fresh = {len(merged)} total candidates")

            social_post_ids = self._inject_social_candidates(
                user_id, candidate_data, social_context, "posts", fetch_limit, fingerprint
            )

            candidate_count = len(candidate_data.get("vectors", {}))
            if not candidate_data["vectors"] and self.pool_enabled:
                # Rotation exhausted: first restart the cursor while KEEPING the
                # shown set so the retry serves genuinely unseen leftovers; only
                # when the pool is fully consumed clear shown and rotate from the
                # top (see the Preview-pool block for the full rationale).
                logger.info(f"Post pool exhausted for user {user_id}; retrying with seen-set kept")
                _incr_metric("cursor_reset_total")
                self.pool_cache.save_cursor(user_id, "posts", None, None, fingerprint)
                candidate_data = self._fetch_fresh_candidates(
                    user_id=user_id,
                    fetch_limit=fetch_limit,
                    content_type="POSTS",
                    cursor=None,
                    high_quality_cursor=None,
                    pool_content_type="posts",
                    fingerprint=fingerprint
                )
                if not candidate_data["vectors"]:
                    logger.info(f"Post pool fully served for user {user_id}; clearing seen and restarting rotation")
                    pool_exhausted = True
                    self.pool_cache.clear_shown(user_id, "posts", fingerprint)
                    self.pool_cache.invalidate(user_id, "posts")
                    candidate_data = self._fetch_fresh_candidates(
                        user_id=user_id,
                        fetch_limit=fetch_limit,
                        content_type="POSTS",
                        cursor=None,
                        high_quality_cursor=None,
                        pool_content_type="posts",
                        fingerprint=fingerprint
                    )

            if not candidate_data["vectors"]:
                logger.warning(f"=== NO CANDIDATES FOUND for user {user_id} ===")
                logger.warning(f"Candidate fetch returned empty result. Distribution: {candidate_data.get('distribution', {})}")
                logger.warning(f"Cursor state at failure - cursor: {cursor}, highQualityCursor: {high_quality_cursor}")
                return {
                    "postIds": [],
                    "scores": [],
                    "explanations": [],
                    "totalCount": 0,
                    "processingTime": time.time() - start_time,
                    "poolExhausted": pool_exhausted,
                    "message": "No candidates found"
                }

            logger.info(f"Fetched {candidate_count} candidates successfully")
            logger.info(f"Candidate distribution: {candidate_data.get('distribution', {})}")

            # Score candidates using vector similarity scoring with metadata enhancement
            scoring_result = self._score_candidates(
                user_id=user_id,
                user_vector=user_vector,
                candidate_data=candidate_data,
                content_type="posts",
                preferences=preferences,
                social_post_ids=social_post_ids,
                anchor_weights=anchor_weights
            )

            # Take top results
            total_scored = len(scoring_result["scored_posts"])
            top_results = scoring_result["scored_posts"][:limit]
            final_post_ids = [int(post_id) for post_id, _ in top_results]
            final_scores = [float(score) for _, score in top_results]
            logger.info(f"Selected top {len(final_post_ids)} from {total_scored} scored candidates")

            # Mark recommended posts as shown (fire-and-forget — doesn't affect response)
            if self.pool_enabled and final_post_ids:
                _executor.submit(self.pool_cache.mark_shown, user_id, "posts", final_post_ids, fingerprint)

            social_candidate_map = {}
            if social_post_ids and social_context:
                social_candidate_map = {
                    int(c["postId"]): c for c in social_context.get("candidates", [])
                    if c.get("postId") is not None and int(c["postId"]) in social_post_ids
                }

            # Generate explanations
            explanations = []
            if include_explanations:
                logger.info(f"Generating explanations for {len(final_post_ids)} recommendations...")
                explanations = self._generate_explanations(
                    user_id=user_id,
                    post_ids=final_post_ids,
                    base_scores=scoring_result["base_scores"],
                    enhanced_scores=scoring_result["enhanced_scores"],
                    rl_actions=scoring_result.get("rl_actions", []),
                    content_type="posts",
                    social_candidate_map=social_candidate_map
                )
                logger.info(f"Generated {len(explanations)} explanations")
            else:
                logger.info("Skipping explanation generation (disabled)")

            processing_time = time.time() - start_time
            result = {
                "postIds": final_post_ids,
                "scores": final_scores,
                "explanations": explanations,
                "totalCount": len(final_post_ids),
                "processingTime": processing_time,
                "hasMore": candidate_data["hasMore"],
                "nextCursor": candidate_data["nextCursor"],
                "nextHighQualityCursor": candidate_data["nextHighQualityCursor"],
                "distribution": candidate_data["distribution"],
                "poolExhausted": pool_exhausted,
                "socialContext": {
                    "enabled": self.social_context_enabled,
                    "vectorBlendApplied": social_meta["applied"],
                    "vectorBlendWeight": social_meta["blendWeight"],
                    "friendCount": social_meta["friendCount"],
                    "socialCandidateCount": len(social_post_ids)
                }
            }

            logger.info(f"=== POST RECOMMENDATIONS COMPLETE for user {user_id} ===")
            logger.info(f"Response summary - posts: {len(final_post_ids)}, processing_time: {processing_time:.3f}s")
            logger.info(f"Score range: [{min(final_scores) if final_scores else 0:.4f}, {max(final_scores) if final_scores else 0:.4f}]")
            logger.info(f"Pagination - hasMore: {candidate_data['hasMore']}, nextCursor: {candidate_data['nextCursor']}")
            return result

        except Exception as e:
            logger.error(f"Error getting post recommendations: {str(e)}", exc_info=True)
            return _error_response(f"Error getting post recommendations: {str(e)}")

    def get_trailer_recommendations(self, user_id: str, limit: int = 20,
                                    jwt_token: str = None, include_explanations: bool = True,
                                    preferences: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Get trailer recommendations using the vector similarity scoring"""
        try:
            # Update JWT token for this request
            self._update_jwt_token(jwt_token)

            start_time = time.time()
            logger.info(f"=== TRAILER RECOMMENDATIONS REQUEST for user {user_id} ===")
            logger.info(f"Request params - limit: {limit}, include_explanations: {include_explanations}")

            fetch_limit = limit * 2
            logger.info(f"Fetching user vector for user {user_id}...")
            future_user_vec = _executor.submit(self._get_user_vector, user_id)
            future_social = _executor.submit(
                self._fetch_social_context, user_id, "TRAILERS"
            ) if self.social_context_enabled else None

            user_vector = future_user_vec.result()
            if user_vector is None:
                logger.error(f"Failed to retrieve user vector for user {user_id} - aborting request")
                return _error_response(f"Could not retrieve vector for user {user_id}")
            logger.info(f"User vector retrieved successfully. Shape: {user_vector.shape}")

            preferences = normalize_preferences(preferences)
            fingerprint = compute_preference_fingerprint(preferences, user_vector)
            logger.info(f"Pool fingerprint for user {user_id} [trailers]: {fingerprint}")
            with self._cursor_lock:
                self._pool_fingerprints[str(user_id)] = fingerprint
            future_pool = _executor.submit(
                self.pool_cache.pull_candidates, user_id, "trailers", fingerprint
            ) if self.pool_enabled else None

            social_context = None
            if future_social is not None:
                try:
                    social_context = future_social.result()
                except Exception as social_err:
                    logger.warning(f"Social context fetch failed (non-fatal): {social_err}")
            user_vector, social_meta = blend_user_vector(
                user_vector, social_context,
                max_weight=self.social_vector_max_weight,
                min_friends=self.social_min_friends
            )
            if social_meta["applied"]:
                logger.info(f"Social vector blend applied for user {user_id}: "
                            f"weight={social_meta['blendWeight']}, friends={social_meta['friendCount']}")

            # Get cursors — Redis-persisted state survives restarts; fall back to in-memory
            persisted = self.pool_cache.load_cursor(user_id, "trailers", fingerprint)
            with self._cursor_lock:
                mem = self.cursor_tracker.get(user_id, {}).get("trailers", {})
            cursor = mem.get("cursor") or persisted.get("cursor")
            high_quality_cursor = mem.get("highQualityCursor") or persisted.get("highQualityCursor")
            logger.info(f"Pagination state - cursor: {cursor}, highQualityCursor: {high_quality_cursor}")

            pool_vectors = {}
            if future_pool is not None:
                try:
                    pool_vectors = future_pool.result()
                    logger.info(f"Pool pull: {len(pool_vectors)} unseen trailer candidates available for user {user_id}")
                except Exception as pool_err:
                    logger.warning(f"Pool pull failed (non-fatal): {pool_err}")

            if pool_vectors and preferences:
                rejected = self.metadata_enhancer.filter_hard_rejected(pool_vectors.keys(), preferences)
                if rejected:
                    for post_id in rejected:
                        pool_vectors.pop(post_id, None)
                    logger.info(f"Filtered {len(rejected)} hard-rejected pooled trailer candidates "
                                f"for user {user_id}")

            # Always fetch fresh candidates from the API so interaction data (e.g. new
            # likes) is re-validated on every request — the pool alone can go stale for
            # up to its TTL and must never be served without this check.
            logger.info(f"Fetching {fetch_limit} trailer candidates from API (pool has {len(pool_vectors)})...")
            candidate_data = self._fetch_fresh_candidates(
                user_id=user_id,
                fetch_limit=fetch_limit,
                content_type="TRAILERS",
                cursor=cursor,
                high_quality_cursor=high_quality_cursor,
                pool_content_type="trailers",
                fingerprint=fingerprint
            )
            fresh_vectors = candidate_data["vectors"]
            # Merge pool candidates into fresh fetch (fresh wins on collision)
            if pool_vectors:
                merged = dict(pool_vectors)
                merged.update(fresh_vectors)
                candidate_data["vectors"] = merged
                logger.info(f"Merged {len(pool_vectors)} pool + {len(fresh_vectors)} fresh = {len(merged)} total trailer candidates")

            social_post_ids = self._inject_social_candidates(
                user_id, candidate_data, social_context, "trailers", fetch_limit, fingerprint
            )

            candidate_count = len(candidate_data.get("vectors", {}))
            if not candidate_data["vectors"]:
                logger.warning(f"=== NO TRAILER CANDIDATES FOUND for user {user_id} ===")
                logger.warning(f"Candidate fetch returned empty result. Distribution: {candidate_data.get('distribution', {})}")
                logger.warning(f"Cursor state at failure - cursor: {cursor}, highQualityCursor: {high_quality_cursor}")
                return {
                    "postIds": [],
                    "scores": [],
                    "explanations": [],
                    "totalCount": 0,
                    "processingTime": time.time() - start_time,
                    "message": "No trailer candidates found"
                }

            logger.info(f"Fetched {candidate_count} trailer candidates successfully")
            logger.info(f"Candidate distribution: {candidate_data.get('distribution', {})}")

            # Score candidates using vector similarity scoring with metadata enhancement
            scoring_result = self._score_candidates(
                user_id=user_id,
                user_vector=user_vector,
                candidate_data=candidate_data,
                content_type="trailers",
                preferences=preferences,
                social_post_ids=social_post_ids
            )

            # Take top results
            total_scored = len(scoring_result["scored_posts"])
            top_results = scoring_result["scored_posts"][:limit]
            final_post_ids = [int(post_id) for post_id, _ in top_results]
            final_scores = [float(score) for _, score in top_results]
            logger.info(f"Selected top {len(final_post_ids)} from {total_scored} scored trailer candidates")

            # Mark recommended trailers as shown (fire-and-forget — doesn't affect response)
            if self.pool_enabled and final_post_ids:
                _executor.submit(self.pool_cache.mark_shown, user_id, "trailers", final_post_ids, fingerprint)

            social_candidate_map = {}
            if social_post_ids and social_context:
                social_candidate_map = {
                    int(c["postId"]): c for c in social_context.get("candidates", [])
                    if c.get("postId") is not None and int(c["postId"]) in social_post_ids
                }

            # Generate explanations
            explanations = []
            if include_explanations:
                logger.info(f"Generating explanations for {len(final_post_ids)} trailer recommendations...")
                explanations = self._generate_explanations(
                    user_id=user_id,
                    post_ids=final_post_ids,
                    base_scores=scoring_result["base_scores"],
                    enhanced_scores=scoring_result["enhanced_scores"],
                    rl_actions=scoring_result.get("rl_actions", []),
                    content_type="trailers",
                    social_candidate_map=social_candidate_map
                )
                logger.info(f"Generated {len(explanations)} explanations")
            else:
                logger.info("Skipping explanation generation (disabled)")

            processing_time = time.time() - start_time
            result = {
                "postIds": final_post_ids,
                "scores": final_scores,
                "explanations": explanations,
                "totalCount": len(final_post_ids),
                "processingTime": processing_time,
                "hasMore": candidate_data["hasMore"],
                "nextCursor": candidate_data["nextCursor"],
                "nextHighQualityCursor": candidate_data["nextHighQualityCursor"],
                "distribution": candidate_data["distribution"],
                "socialContext": {
                    "enabled": self.social_context_enabled,
                    "vectorBlendApplied": social_meta["applied"],
                    "vectorBlendWeight": social_meta["blendWeight"],
                    "friendCount": social_meta["friendCount"],
                    "socialCandidateCount": len(social_post_ids)
                }
            }

            logger.info(f"=== TRAILER RECOMMENDATIONS COMPLETE for user {user_id} ===")
            logger.info(f"Response summary - trailers: {len(final_post_ids)}, processing_time: {processing_time:.3f}s")
            logger.info(f"Score range: [{min(final_scores) if final_scores else 0:.4f}, {max(final_scores) if final_scores else 0:.4f}]")
            logger.info(f"Pagination - hasMore: {candidate_data['hasMore']}, nextCursor: {candidate_data['nextCursor']}")
            return result

        except Exception as e:
            logger.error(f"Error getting trailer recommendations: {str(e)}", exc_info=True)
            return _error_response(f"Error getting trailer recommendations: {str(e)}")

    def _fetch_candidate_vectors(self, user_id: str, limit: int, content_type: str = "POSTS",
                                 cursor: str = None, high_quality_cursor: str = None,
                                 fingerprint: Optional[str] = None,
                                 pool_mode: str = "ALL",
                                 pool_key: Optional[str] = None) -> Dict[str, Any]:
        """Fetch candidate vectors from the Spring API endpoint.

        pool_mode selects the candidate eligibility constraint only; cursor,
        seen-set, and pagination behaviour are identical across pools. pool_key
        namespaces cursor/pool state so PREVIEW and ALL do not clobber each other.
        """
        try:
            pool_key_value = (pool_key or content_type).lower()
            logger.info(f"Fetching candidates for user {user_id} with content_type: {content_type}, pool: {pool_mode}, pool_key: {pool_key_value}")

            url = f"{self.api_base_url}/api/internal/ml/users/{user_id}/candidates"
            params = {
                "limit": limit,
                "contentType": content_type.upper(),
                "includeNewHighQuality": True,
                "newContentRatio": 0.3,
                "interactionLookbackDays": 30,
                "pool": pool_mode.upper()
            }

            # Add cursors if provided
            if cursor:
                params["cursor"] = cursor
            if high_quality_cursor:
                params["highQualityCursor"] = high_quality_cursor

            headers = {}
            # Use current JWT token or fallback to environment token
            logger.info(f"=== TOKEN STATUS FOR CANDIDATE REQUEST ===")
            logger.info(f"self.current_jwt_token: {'SET (' + str(len(self.current_jwt_token)) + ' chars)' if self.current_jwt_token else 'NOT SET (None)'}")
            env_token = os.environ.get('SERVICE_AUTH_TOKEN', '')
            logger.info(f"SERVICE_AUTH_TOKEN env var: {'SET (' + str(len(env_token)) + ' chars)' if env_token else 'NOT SET (empty)'}")

            auth_token = self.current_jwt_token or env_token
            if auth_token:
                headers['Authorization'] = f'Bearer {auth_token}'
                headers['X-Service-Role'] = 'SERVICE'
                token_preview = auth_token[:30] + "..." if len(auth_token) > 30 else auth_token
                logger.info(f"Auth token applied: {token_preview}")
                logger.info(f"Auth token length: {len(auth_token)} characters")
                # Check if it looks like a valid JWT
                if auth_token.count('.') != 2:
                    logger.warning(f"Token does NOT appear to be a valid JWT (expected 2 dots, found {auth_token.count('.')})")
            else:
                logger.error("=== NO AUTH TOKEN AVAILABLE FOR CANDIDATE REQUEST ===")
                logger.error("Both self.current_jwt_token and SERVICE_AUTH_TOKEN are empty!")
                logger.error("This request will likely fail with 401/403/500 error")

            logger.info(f"=== CANDIDATE API REQUEST ===")
            logger.info(f"URL: {url}")
            logger.info(f"Params: {params}")
            logger.info(f"Headers: {dict((k, 'Bearer ***' if k == 'Authorization' else v) for k, v in headers.items())}")
            logger.info(f"Timeout: (connect=10s, read=60s)")

            response = requests.get(url, params=params, headers=headers, timeout=(10, 60))
            
            logger.info(f"=== CANDIDATE API RESPONSE ===")
            logger.info(f"Status Code: {response.status_code}")
            logger.info(f"Response Headers: {dict(response.headers)}")
            logger.info(f"Response Size: {len(response.content)} bytes")

            if response.status_code == 200:
                _incr_metric("candidate_fetch_total")
                response_data = response.json()
                logger.info(f"=== SUCCESSFUL RESPONSE DATA ===")
                logger.info(f"Response structure keys: {list(response_data.keys())}")

                # Extract vectors and convert to proper format
                vectors = response_data.get("vectors", {})
                logger.info(f"Raw vectors count: {len(vectors)}")
                converted_vectors = {}
                conversion_errors = 0
                
                for post_id_str, vector_list in vectors.items():
                    try:
                        post_id = int(post_id_str)
                        vector_array = np.array(vector_list, dtype=np.float32)
                        converted_vectors[post_id] = vector_array
                    except (ValueError, TypeError) as e:
                        conversion_errors += 1
                        logger.warning(f"Error converting vector for post {post_id_str}: {e}")
                        continue

                if conversion_errors > 0:
                    logger.warning(f"Total vector conversion errors: {conversion_errors}")

                # Extract candidate result information
                candidate_result = response_data.get("candidateResult", {})
                logger.info(f"Candidate result keys: {list(candidate_result.keys())}")

                candidates = candidate_result.get("candidates", [])
                # Backward/forward compatible defaults for vector-only retrieval
                for c in candidates:
                    if isinstance(c, dict):
                        c.setdefault("candidateType", "CURSOR_BASED")
                        c.setdefault("metadata", {})
                        if isinstance(c["metadata"], dict):
                            c["metadata"].setdefault("sourceDetails", {})

                result = {
                    "vectors": converted_vectors,
                    "nextCursor": candidate_result.get("nextCursor"),
                    "nextHighQualityCursor": candidate_result.get("nextHighQualityCursor"),
                    "hasMore": candidate_result.get("hasMore", False),
                    "hasMoreHighQuality": candidate_result.get("hasMoreHighQuality", False),
                    "distribution": candidate_result.get("distribution", {}) or {},
                    "candidates": candidates
                }

                # Update cursor tracker (memory + Redis so it survives restarts)
                with self._cursor_lock:
                    if user_id not in self.cursor_tracker:
                        self.cursor_tracker[user_id] = {}
                    self.cursor_tracker[user_id][pool_key_value] = {
                        "cursor": result["nextCursor"],
                        "highQualityCursor": result["nextHighQualityCursor"]
                    }
                self.pool_cache.save_cursor(
                    user_id, pool_key_value,
                    result["nextCursor"], result["nextHighQualityCursor"], fingerprint
                )

                # Insert fresh candidates into the pool cache
                if self.pool_enabled:
                    try:
                        pool_size = self.pool_cache.insert_candidates(
                            user_id=user_id,
                            content_type=pool_key_value,
                            new_vectors=converted_vectors,
                            fingerprint=fingerprint
                        )
                        logger.info(f"Pool cache updated: {pool_size} total entries for user {user_id} [{pool_key_value}]")
                    except Exception as pool_err:
                        logger.warning(f"Pool cache insert failed (non-fatal): {pool_err}")

                logger.info(f"Successfully fetched {len(converted_vectors)} candidates for user {user_id}")
                logger.info(f"Cursor info - Next: {result['nextCursor']}, HighQuality: {result['nextHighQualityCursor']}")
                logger.info(f"Pagination - HasMore: {result['hasMore']}, HasMoreHighQuality: {result['hasMoreHighQuality']}")
                return result

            elif response.status_code == 204:  # No content
                logger.info(f"No candidates available for user {user_id} (204 No Content)")
                return {"vectors": {}, "nextCursor": None, "hasMore": False, "distribution": {}}
            else:
                logger.warning(f"=== CANDIDATE FETCH FAILED for user {user_id} ===")
                logger.warning(f"API returned status {response.status_code} for candidate vectors")
                logger.warning(f"Request URL: {url}")
                logger.warning(f"Request params: {params}")
                logger.warning(f"Auth token present: {bool(auth_token)}")
                try:
                    error_body = response.text[:500] if response.text else "(empty response body)"
                    logger.warning(f"Error response content: {error_body}")
                except:
                    logger.warning("Could not read error response body")

                if response.status_code == 401:
                    logger.error(f"=== AUTHENTICATION FAILED (401) ===")
                    logger.error(f"Token may be expired, invalid, or malformed")
                    logger.error(f"Token present: {bool(auth_token)}")
                    logger.error(f"Token length: {len(auth_token) if auth_token else 0} chars")
                    logger.error(f"Headers sent: Authorization={'present' if 'Authorization' in headers else 'MISSING'}, X-Service-Role={'present' if 'X-Service-Role' in headers else 'MISSING'}")
                    if auth_token:
                        logger.error(f"Token preview: {auth_token[:50]}...")
                        logger.error(f"Token looks like JWT: {auth_token.count('.') == 2}")
                    logger.error("ACTION: Check if SERVICE_AUTH_TOKEN is a valid, non-expired JWT")
                elif response.status_code == 403:
                    logger.error(f"=== AUTHORIZATION FAILED (403) ===")
                    logger.error(f"Token present: {bool(auth_token)}, Service role header: {headers.get('X-Service-Role', 'MISSING')}")
                    logger.error(f"Token is valid but lacks required permissions")
                    logger.error(f"This may indicate: 1) Token lacks SERVICE role, 2) User {user_id} not accessible, 3) Endpoint requires admin permissions")
                    logger.error("ACTION: Ensure token has SERVICE role and appropriate permissions")
                elif response.status_code == 404:
                    logger.warning(f"Candidate endpoint not found (404) - check API base URL: {self.api_base_url}")
                elif response.status_code >= 500:
                    logger.error(f"=== SERVER ERROR ({response.status_code}) ===")
                    logger.error(f"Backend service error accessing candidates for user {user_id}")
                    logger.error(f"Token was {'present' if auth_token else 'NOT present (this may be the cause!)'}")
                    if not auth_token:
                        logger.error("=== LIKELY CAUSE: NO AUTH TOKEN ===")
                        logger.error("The 500 error may be caused by missing authentication")
                        logger.error("Spring API may throw internal error when trying to process unauthenticated request")
                        logger.error("ACTION: Set SERVICE_AUTH_TOKEN environment variable")
                    else:
                        logger.error(f"Token was present (length: {len(auth_token)}), so this is likely a backend issue")
                        logger.error("ACTION: Check Spring service logs for the actual error")

                return {"vectors": {}, "nextCursor": None, "hasMore": False, "distribution": {}}

        except requests.exceptions.Timeout as e:
            logger.error(f"=== CANDIDATE FETCH TIMEOUT for user {user_id} ===")
            logger.error(f"Request timed out (connect=10s, read=60s) - URL: {url}")
            logger.error(f"Timeout details: {str(e)}")
            return {"vectors": {}, "nextCursor": None, "hasMore": False, "distribution": {}}
        except requests.exceptions.ConnectionError as e:
            logger.error(f"=== CANDIDATE FETCH CONNECTION ERROR for user {user_id} ===")
            logger.error(f"Failed to connect to API endpoint: {url}")
            logger.error(f"Connection error details: {str(e)}")
            logger.error(f"Check that Spring API is running at {self.api_base_url}")
            return {"vectors": {}, "nextCursor": None, "hasMore": False, "distribution": {}}
        except requests.exceptions.RequestException as e:
            logger.error(f"=== CANDIDATE FETCH REQUEST ERROR for user {user_id} ===")
            logger.error(f"Request failed - URL: {url}, Params: {params}")
            logger.error(f"Request error details: {str(e)}")
            return {"vectors": {}, "nextCursor": None, "hasMore": False, "distribution": {}}
        except Exception as e:
            logger.error(f"=== CANDIDATE FETCH UNEXPECTED ERROR for user {user_id} ===")
            logger.error(f"Request context - URL: {url}, Content Type: {content_type}")
            logger.error(f"Unexpected error: {str(e)}", exc_info=True)
            return {"vectors": {}, "nextCursor": None, "hasMore": False, "distribution": {}}

    def _fetch_fresh_candidates(self, user_id: str, fetch_limit: int, content_type: str,
                                cursor: Optional[str], high_quality_cursor: Optional[str],
                                pool_content_type: str, fingerprint: Optional[str] = None,
                                max_extra_fetches: int = 2, pool_mode: str = "ALL",
                                seen_key: Optional[str] = None) -> Dict[str, Any]:
        """
        Fetch candidates from the API, filtering out already-shown posts. If
        filtering leaves too few fresh candidates and the API has more to offer
        (hasMore), paginate for additional pages rather than re-showing already-
        seen content - bounded by max_extra_fetches so a user who has seen nearly
        everything doesn't cause unbounded latency/API load on a single request.

        Args:
            user_id: User ID
            fetch_limit: Desired candidate count
            content_type: "POSTS" or "TRAILERS" (API param)
            cursor: Pagination cursor to start from
            high_quality_cursor: High-quality pagination cursor to start from
            pool_content_type: "posts" or "trailers" (pool_cache key)
            max_extra_fetches: Cap on additional pagination requests

        Returns:
            candidate_data dict with "vectors" containing only fresh candidates,
            and pagination fields (nextCursor etc.) reflecting the last fetch made
        """
        effective_seen_key = seen_key or pool_content_type
        candidate_data = self._fetch_candidate_vectors(
            user_id=user_id, limit=fetch_limit, content_type=content_type,
            cursor=cursor, high_quality_cursor=high_quality_cursor,
            fingerprint=fingerprint, pool_mode=pool_mode, pool_key=pool_content_type
        )
        fresh_vectors = self.pool_cache.filter_shown(user_id, effective_seen_key, candidate_data["vectors"], fingerprint)
        filtered_count = len(candidate_data["vectors"]) - len(fresh_vectors)
        if filtered_count:
            logger.info(f"Filtered {filtered_count} already-shown {effective_seen_key} from fresh API fetch")
        candidate_data["vectors"] = fresh_vectors

        extra_fetches = 0
        while (len(candidate_data["vectors"]) < fetch_limit and candidate_data.get("hasMore")
               and extra_fetches < max_extra_fetches):
            extra_fetches += 1
            logger.info(f"Only {len(candidate_data['vectors'])}/{fetch_limit} fresh {pool_content_type} "
                       f"candidates after filtering - fetching more "
                       f"(attempt {extra_fetches}/{max_extra_fetches})")
            next_batch = self._fetch_candidate_vectors(
                user_id=user_id, limit=fetch_limit, content_type=content_type,
                cursor=candidate_data.get("nextCursor"),
                high_quality_cursor=candidate_data.get("nextHighQualityCursor"),
                fingerprint=fingerprint, pool_mode=pool_mode, pool_key=pool_content_type
            )
            next_fresh = self.pool_cache.filter_shown(user_id, effective_seen_key, next_batch["vectors"], fingerprint)
            merged_vectors = dict(candidate_data["vectors"])
            merged_vectors.update(next_fresh)
            # Carry forward pagination state from the latest fetch; accumulate vectors
            candidate_data = {**next_batch, "vectors": merged_vectors}

        return candidate_data

    def _fetch_social_context(self, user_id: str, content_type: str) -> Optional[Dict[str, Any]]:
        """Fetch batched followed-user social context from the Spring API.

        Non-fatal: any failure returns None and the request proceeds with the
        personal vector and standard candidates only.
        """
        if not self.social_context_enabled:
            return None
        try:
            url = f"{self.api_base_url}/api/internal/ml/users/{user_id}/social-context"
            params = {
                "contentType": content_type.upper(),
                "limit": 40,
                "days": 30
            }
            headers = {}
            auth_token = self.current_jwt_token or os.environ.get('SERVICE_AUTH_TOKEN', '')
            if auth_token:
                headers['Authorization'] = f'Bearer {auth_token}'
                headers['X-Service-Role'] = 'SERVICE'

            response = requests.get(url, params=params, headers=headers,
                                    timeout=(5, self.social_context_timeout))
            if response.status_code == 200:
                data = response.json()
                if data.get("success"):
                    logger.info(f"Social context fetched for user {user_id}: "
                                f"friends={data.get('friendCount', 0)}, "
                                f"candidates={len(data.get('candidates', []))}")
                    return data
                logger.warning(f"Social context response unsuccessful for user {user_id}")
            else:
                logger.warning(f"Social context fetch failed for user {user_id}: "
                               f"status={response.status_code}")
        except Exception as e:
            logger.warning(f"Social context fetch error for user {user_id} (non-fatal): {e}")
        return None

    def _inject_social_candidates(self, user_id: str, candidate_data: Dict[str, Any],
                                  social_context: Optional[Dict[str, Any]],
                                  pool_content_type: str, fetch_limit: int,
                                  fingerprint: Optional[str] = None) -> set:
        """Merge friend-engaged posts into the candidate pool before scoring.

        Injected IDs are shown-filtered here because _fetch_fresh_candidates
        already ran its filter on the API candidates. Returns injected IDs.
        """
        if not social_context:
            return set()

        existing_vectors = candidate_data.get("vectors", {})
        expected_dim = 64
        if existing_vectors:
            expected_dim = next(iter(existing_vectors.values())).shape[0]

        max_additions = max(1, int(fetch_limit * self.social_candidate_ratio))
        shown_filter = None
        if self.pool_enabled:
            shown_filter = lambda vecs: self.pool_cache.filter_shown(user_id, pool_content_type, vecs, fingerprint)

        additions, meta_entries = select_social_candidates(
            social_context, existing_vectors, shown_filter, max_additions, expected_dim
        )
        if not additions:
            return set()

        existing_vectors.update(additions)
        candidate_data["vectors"] = existing_vectors
        candidates = list(candidate_data.get("candidates") or [])
        candidates.extend(meta_entries)
        candidate_data["candidates"] = candidates
        logger.info(f"Injected {len(additions)} social candidates for user {user_id} "
                    f"[{pool_content_type}] (cap={max_additions})")
        return set(additions.keys())

    def _log_user_vector(self, user_id: str, source: str, vector: np.ndarray) -> None:
        logger.info(f"User vector for user {user_id}: source={source}, "
                    f"norm={float(np.linalg.norm(vector)):.6f}, shape={vector.shape}")

    def _get_user_vector(self, user_id: str) -> Optional[np.ndarray]:
        """Get user vector from Redis or API"""
        logger.debug(f"Fetching user vector for user {user_id}")

        # Try to get from Redis first
        redis_key = f"{self.user_vector_key_prefix}{user_id}"
        try:
            cached_vector = self.redis_client.get(redis_key)
            if cached_vector:
                vector = np.frombuffer(cached_vector, dtype=np.float32)
                self._log_user_vector(user_id, 'redis', vector)
                return vector
            logger.debug(f"User vector cache miss for user {user_id}")
        except Exception as redis_err:
            logger.warning(f"Redis error while fetching user vector for {user_id}: {redis_err}")

        # Get from API if not in Redis
        url = f"{self.api_base_url}/api/internal/ml/users/{user_id}/vector"
        try:
            headers = {}
            # Use current JWT token or fallback to environment token
            auth_token = self.current_jwt_token or os.environ.get('SERVICE_AUTH_TOKEN', '')
            if auth_token:
                headers['Authorization'] = f'Bearer {auth_token}'
                headers['X-Service-Role'] = 'SERVICE'

            logger.debug(f"Fetching user vector from API: {url}")
            response = requests.get(url, headers=headers, timeout=5)

            if response.status_code == 200:
                vector_data = response.json()
                vector = np.array(vector_data, dtype=np.float32)
                self._log_user_vector(user_id, 'api', vector)

                vector_norm = float(np.linalg.norm(vector))
                cache_ttl = self.vector_cache_ttl if vector_norm > 1e-6 else getattr(
                    self, 'zero_vector_cache_ttl', 60)
                try:
                    self.redis_client.setex(redis_key, cache_ttl, vector.tobytes())
                    logger.debug(f"Cached user vector for user {user_id} with TTL {cache_ttl}s")
                except Exception as cache_err:
                    logger.warning(f"Failed to cache user vector for user {user_id}: {cache_err}")
                return vector
            else:
                logger.warning(f"=== USER VECTOR FETCH FAILED for user {user_id} ===")
                logger.warning(f"API returned status {response.status_code}")
                logger.warning(f"Request URL: {url}")
                try:
                    error_body = response.text[:500]  # Limit error body length
                    logger.warning(f"Response body: {error_body}")
                except:
                    pass
                if response.status_code == 404:
                    logger.warning(f"User {user_id} not found in API - may be new user or invalid ID")
                elif response.status_code == 401 or response.status_code == 403:
                    logger.error(f"Authentication/Authorization failed for user vector request. Token present: {bool(auth_token)}")
                elif response.status_code >= 500:
                    logger.error(f"Server error from API while fetching user vector for user {user_id}")

        except requests.exceptions.Timeout as e:
            logger.error(f"=== USER VECTOR FETCH TIMEOUT for user {user_id} ===")
            logger.error(f"Request timed out after 5s - URL: {url}")
            logger.error(f"Timeout details: {str(e)}")
        except requests.exceptions.ConnectionError as e:
            logger.error(f"=== USER VECTOR FETCH CONNECTION ERROR for user {user_id} ===")
            logger.error(f"Failed to connect to API endpoint: {url}")
            logger.error(f"Connection error details: {str(e)}")
        except requests.exceptions.RequestException as e:
            logger.error(f"=== USER VECTOR FETCH REQUEST ERROR for user {user_id} ===")
            logger.error(f"Request failed - URL: {url}")
            logger.error(f"Request error details: {str(e)}")
        except Exception as e:
            logger.error(f"=== USER VECTOR FETCH UNEXPECTED ERROR for user {user_id} ===")
            logger.error(f"Unexpected error retrieving user vector from API: {e}", exc_info=True)

        # Return default vector if can't retrieve
        logger.warning(f"Using default (zero) vector for user {user_id} - API fetch failed")
        feature_dim = int(os.environ.get('USER_FEATURE_DIM', '64'))
        default_vector = np.zeros(feature_dim, dtype=np.float32)
        self._log_user_vector(user_id, 'default', default_vector)

        zero_ttl = getattr(self, 'zero_vector_cache_ttl', 60)
        try:
            self.redis_client.setex(redis_key, zero_ttl, default_vector.tobytes())
            logger.debug(f"Cached default vector for user {user_id} with short TTL {zero_ttl}s")
        except Exception as cache_err:
            logger.warning(f"Failed to cache default vector for user {user_id}: {cache_err}")
        return default_vector

    def _score_candidates(self, user_id: str, user_vector: np.ndarray,
                          candidate_data: Dict[str, Any], content_type: str,
                          preferences: Optional[Dict[str, Any]] = None,
                          social_post_ids: Optional[set] = None,
                          hybrid: bool = False,
                          anchor_weights: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
        """
        Score candidate posts using the vector similarity scoring with metadata enhancement.

        TMDB ToS Compliant Pipeline:
        1. vector cosine ML scoring (behavioral embeddings)
        2. Eligibility filtering (TMDB boolean pass/fail)
        3. Behavioral boost (app engagement data only)
        4. Diversity reranking (TMDB genre for ordering only)

        Returns:
            Dict containing:
                - scored_posts: List of (post_id, final_score) tuples sorted by score
                - base_scores: Dict mapping post_id to base ML score
                - enhanced_scores: Dict mapping post_id to final enhanced score
                - rl_actions: List of RL actions taken (if RL active)
                - filtered_posts: List of post IDs filtered out (TMDB ToS compliant)
                - diversity_applied: Boolean indicating diversity reranking was applied
        """
        logger.info(f"=== CANDIDATE SCORING START for user {user_id} ===")
        logger.info(f"Content type: {content_type}")
        logger.info(f"Input candidate count: {len(candidate_data.get('vectors', {}))}")
        logger.info(f"User vector shape: {user_vector.shape if user_vector is not None else 'None'}")

        result = {
            "scored_posts": [],
            "base_scores": {},
            "enhanced_scores": {},
            "rl_actions": [],
            "filtered_posts": [],
            "diversity_applied": False
        }

        try:
            vectors = candidate_data["vectors"]
            candidates = candidate_data.get("candidates", [])
            logger.info(f"Processing {len(vectors)} candidate vectors with {len(candidates)} candidate metadata entries")

            if not vectors:
                logger.warning(f"No candidate vectors to score for user {user_id}")
                return result

            # Prepare data for scoring
            post_ids = list(vectors.keys())
            post_vectors = list(vectors.values())
            post_vectors_array = np.array(post_vectors)
            logger.info(f"Prepared {len(post_ids)} candidates for vector cosine scoring")
            logger.debug(f"Candidate post IDs: {post_ids[:10]}{'...' if len(post_ids) > 10 else ''}")
            logger.debug(f"Post vectors array shape: {post_vectors_array.shape}")

            # Reshape user vector for batch processing
            user_batch = np.expand_dims(user_vector, axis=0)
            logger.debug(f"User batch shape: {user_batch.shape}")

            # Calculate base scores using vector similarity scoring
            logger.info(f"Computing vector cosine base scores for {len(post_ids)} candidates...")
            base_scores_array = compute_scores(user_batch, post_vectors_array, content_type)
            logger.info(f"vector cosine scoring complete. Score range: [{base_scores_array.min():.4f}, {base_scores_array.max():.4f}]")
            logger.info(f"Mean base score: {base_scores_array.mean():.4f}, Std: {base_scores_array.std():.4f}")

            # Store base scores
            for i, post_id in enumerate(post_ids):
                result["base_scores"][post_id] = float(base_scores_array[0][i])

            # Apply COMPLIANT metadata enhancement (eligibility filter + behavioral boost)
            logger.info(f"Applying metadata enhancement to {len(post_ids)} candidates...")
            enhanced_scores = self.metadata_enhancer.enhance_scores(
                user_id=user_id,
                post_ids=post_ids,
                base_scores=base_scores_array[0],
                candidates=candidates,
                content_type=content_type,
                preferences=preferences,
                skip_hard_filters=hybrid,
                anchor_weights=anchor_weights
            )
            logger.info(f"Metadata enhancement complete. Enhanced score range: [{enhanced_scores.min():.4f}, {enhanced_scores.max():.4f}]")
            logger.info(f"Mean enhanced score: {enhanced_scores.mean():.4f}, Std: {enhanced_scores.std():.4f}")

            # Store enhanced scores
            for i, post_id in enumerate(post_ids):
                result["enhanced_scores"][post_id] = float(enhanced_scores[i])

            # Track filtered posts (score = 0 after eligibility filtering)
            result["filtered_posts"] = self.metadata_enhancer.get_filtered_posts(
                post_ids, enhanced_scores
            )
            filtered_count = len(result["filtered_posts"])
            if filtered_count > 0:
                logger.info(f"Eligibility filtering removed {filtered_count} candidates (score=0)")
                logger.debug(f"Filtered post IDs: {result['filtered_posts'][:10]}{'...' if filtered_count > 10 else ''}")
            else:
                logger.info(f"Eligibility filtering: All {len(post_ids)} candidates passed")

            if hybrid:
                score_by_id = {pid: float(enhanced_scores[i]) for i, pid in enumerate(post_ids)}
                preview_rank = {}
                for c in candidates:
                    if isinstance(c, dict) and c.get("postId") is not None:
                        sd = (c.get("metadata") or {}).get("sourceDetails") or {}
                        try:
                            preview_rank[int(c["postId"])] = int(sd.get("previewRank", 1000000))
                        except (TypeError, ValueError):
                            preview_rank[int(c["postId"])] = 1000000
                filtered_set = set(result["filtered_posts"])
                kept = [pid for pid in post_ids if pid not in filtered_set and score_by_id[pid] > 0.0]
                kept.sort(key=lambda pid: (-score_by_id[pid], preview_rank.get(pid, 1000000), -pid))
                result["scored_posts"] = [(pid, score_by_id[pid]) for pid in kept]
                result["diversity_applied"] = False
                logger.info(f"Hybrid deterministic ordering: {len(kept)} candidates "
                            f"(dropped {len(post_ids) - len(kept)} hard-rejected/zero-score)")
                return result

            # Get RL actions if available
            if hasattr(self.metadata_enhancer, 'rl_manager'):
                try:
                    pending = getattr(self.metadata_enhancer, '_pending_actions', {})
                    user_pending = pending.get(str(user_id), {})
                    if user_pending and 'action' in user_pending:
                        result["rl_actions"] = [user_pending['action'].to_dict()]
                        logger.info(f"RL action applied for user {user_id}: {result['rl_actions']}")
                    else:
                        logger.debug(f"No pending RL actions for user {user_id}")
                except Exception as e:
                    logger.debug(f"Could not retrieve RL actions: {e}")
            else:
                logger.debug("RL manager not available - skipping RL action retrieval")

            # Apply diversity reranking (TMDB genre for ordering only - ToS compliant)
            logger.info(f"Applying diversity reranking to {len(post_ids)} candidates...")
            reranked_ids, reranked_scores = self.metadata_enhancer.apply_diversity_reranking(
                post_ids, enhanced_scores
            )

            if social_post_ids and len(reranked_ids) > 0:
                score_by_id = dict(zip(reranked_ids, reranked_scores.tolist()))
                reranked_ids = enforce_social_diversity(
                    reranked_ids, social_post_ids, self.social_diversity_max_consecutive
                )
                reranked_scores = np.array([score_by_id[pid] for pid in reranked_ids], dtype=np.float32)

            if len(reranked_ids) > 0:
                result["diversity_applied"] = True
                # Use reranked results
                result["scored_posts"] = list(zip(reranked_ids, reranked_scores.tolist()))
                logger.info(f"Diversity reranking applied: {len(reranked_ids)} candidates reordered")
            else:
                # Fallback to score-sorted order
                scored_posts = list(zip(post_ids, enhanced_scores))
                scored_posts.sort(key=lambda x: x[1], reverse=True)
                if social_post_ids:
                    score_by_id = dict(scored_posts)
                    capped_ids = enforce_social_diversity(
                        [pid for pid, _ in scored_posts], social_post_ids,
                        self.social_diversity_max_consecutive
                    )
                    scored_posts = [(pid, score_by_id[pid]) for pid in capped_ids]
                result["scored_posts"] = scored_posts
                logger.info(f"Diversity reranking not applied - using score-sorted order for {len(scored_posts)} candidates")

            if result["filtered_posts"]:
                filtered_set = set(result["filtered_posts"])
                result["scored_posts"] = [(pid, sc) for pid, sc in result["scored_posts"] if pid not in filtered_set]

            # Log final scoring summary
            remaining_candidates = len(result["scored_posts"])
            logger.info(f"=== CANDIDATE SCORING COMPLETE for user {user_id} ===")
            logger.info(f"Scoring pipeline summary:")
            logger.info(f"  - Input candidates: {len(post_ids)}")
            logger.info(f"  - Filtered out: {filtered_count}")
            logger.info(f"  - Final candidates: {remaining_candidates}")
            logger.info(f"  - Diversity applied: {result['diversity_applied']}")
            if remaining_candidates > 0:
                top_5_posts = result["scored_posts"][:5]
                logger.info(f"  - Top 5 scored posts: {[(pid, f'{score:.4f}') for pid, score in top_5_posts]}")

            return result

        except Exception as e:
            logger.error(f"=== CANDIDATE SCORING FAILED for user {user_id} ===")
            logger.error(f"Error scoring candidates: {e}", exc_info=True)
            logger.error(f"Failure context - Content type: {content_type}, Candidate count: {len(candidate_data.get('vectors', {}))}")
            _incr_metric("hybrid_scoring_error_total")
            # Never return a silently empty successful response: callers wrap
            # this as a degraded/error result so Spring can hit its fallback
            # chain instead of rendering a blank hybrid feed.
            raise

    def _generate_explanations(self, user_id: str, post_ids: List[int],
                               base_scores: Dict[int, float], enhanced_scores: Dict[int, float],
                               rl_actions: List[Dict] = None, content_type: str = "posts",
                               social_candidate_map: Dict[int, Dict] = None) -> List[Dict[str, Any]]:
        """
        Generate explanations for why each post was recommended.

        This is a separate step that analyzes the scoring results and metadata
        to produce human-readable explanations.

        Args:
            user_id: User ID
            post_ids: List of recommended post IDs (in ranked order)
            base_scores: Dict mapping post_id to base ML score
            enhanced_scores: Dict mapping post_id to final enhanced score
            rl_actions: List of RL actions that were applied
            content_type: Type of content (posts/trailers)

        Returns:
            List of explanation dictionaries for each post
        """
        try:
            # Get base and final scores as lists in the same order as post_ids
            base_score_list = [base_scores.get(pid, 0.0) for pid in post_ids]
            final_score_list = [enhanced_scores.get(pid, 0.0) for pid in post_ids]

            # Get user metadata from cache
            user_metadata = self.metadata_enhancer._get_cached_metadata(f"user:{user_id}")
            logger.debug(f"Explainer user_metadata keys: {list(user_metadata.keys()) if user_metadata else 'None'}")

            # Get post metadata from cache
            post_metadata_map = {}
            for post_id in post_ids:
                post_meta = self.metadata_enhancer._get_cached_metadata(f"post:{post_id}")
                if post_meta:
                    post_metadata_map[post_id] = post_meta
            logger.debug(f"Explainer post_metadata_map: {len(post_metadata_map)} posts have metadata")

              # Fetch behaviorally inferred avoidance signals so the explainer can
            # surface why a post was downweighted, not just why it was boosted
            avoided_genre_counts = {}
            avoided_person_counts = {}
            if getattr(self.metadata_enhancer, 'avoided_signal_penalty_enabled', False):
                avoided_genre_counts = self.metadata_enhancer.avoided_signal_tracker.get_counts(
                    str(user_id), 'genre'
                )
                avoided_person_counts = self.metadata_enhancer.avoided_signal_tracker.get_counts(
                    str(user_id), 'person'
                )

            # Call the explainer
            explanation_objects = self.explainer.explain_recommendations(
                user_id=str(user_id),
                post_ids=post_ids,
                base_scores=base_score_list,
                final_scores=final_score_list,
                user_metadata=user_metadata,
                post_metadata_map=post_metadata_map,
                rl_actions=rl_actions,
                content_type=content_type,
                avoided_genre_counts=avoided_genre_counts,
                avoided_person_counts=avoided_person_counts
            )

            # Format for API response
            formatted = self.explainer.format_response(explanation_objects, compact=False)
            if social_candidate_map:
                for exp in formatted:
                    candidate = social_candidate_map.get(exp.get("postId"))
                    if candidate:
                        exp.setdefault("factors", []).append({
                            "factor": "social",
                            "weight": 0.1,
                            "description": "Liked by people you follow",
                            "details": {
                                "friendLikeCount": candidate.get("friendLikeCount", 0),
                                "friendSaveCount": candidate.get("friendSaveCount", 0),
                                "sourceUserIds": candidate.get("sourceUserIds", [])
                            }
                        })
                        exp["socialContext"] = True
            return formatted

        except Exception as e:
            logger.warning(f"Error generating explanations: {e}")
            # Return minimal explanations on error
            return [
                {
                    "postId": pid,
                    "reason": "Recommended based on your preferences",
                    "score": enhanced_scores.get(pid, 0.0)
                }
                for pid in post_ids
            ]

    def _current_pool_fingerprint(self, user_id: str) -> Optional[str]:
        return getattr(self, '_pool_fingerprints', {}).get(str(user_id))

    def process_title_tracking_status(self, request_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Handle Spring's title-tracking status event.

        Contract (POST /interactions, interactionType='title_tracking_status'):
        additionalContext carries tmdbId, mediaType, status, rating,
        previousStatus, previousRating and source. Only status/rating transitions
        are consumed here. Private note text and TV progress are never accepted,
        logged, or forwarded to any ML payload.

        WATCHED is a hard purge from both 24h candidate pools (using the shared
        remove_candidates helper) so a scored-but-not-shown card cannot resurface.
        Ratings 4-5/1-2 create taste/soft-avoid signals in a dedicated tracker;
        rating 3 is neutral. 'want' gets a small bounded boost, 'watching' is
        neutral. This path does NOT touch RL rewards.
        """
        context = request_data.get('additionalContext') or {}
        user_id = request_data.get('userId')
        post_id = request_data.get('postId')
        status = str(context.get('status') or '').lower()

        if status not in ('want', 'watching', 'watched'):
            logger.warning(f"Unknown title-tracking status for user {user_id}, post {post_id}: {status}")
            return {"error": f"Invalid title-tracking status: {status}"}

        if status == 'watched' and self.pool_enabled:
            # Reuse the not_interested purge: it removes from pool:vectors:* AND
            # pool:shown:*, which also blocks stale in-flight re-offers.
            fingerprint = self._current_pool_fingerprint(user_id)
            for content_type in ('posts', 'trailers'):
                self.pool_cache.remove_candidates(str(user_id), content_type, [int(post_id)], fingerprint)

        if hasattr(self.metadata_enhancer, 'process_tracking_status_feedback'):
            self.metadata_enhancer.process_tracking_status_feedback(
                user_id=str(user_id),
                post_id=int(post_id),
                status=status,
                rating=context.get('rating'),
                previous_status=context.get('previousStatus'),
                previous_rating=context.get('previousRating'),
            )
        else:
            logger.warning("MetadataEnhancer has no tracking handler; "
                           "title-tracking signals were not applied")

        logger.info(f"Applied title-tracking signals: user {user_id}, post {post_id}, {status}")
        return {
            "success": True,
            "message": f"Applied title-tracking {status} signals for user {user_id}",
            "rl_processed": False,
            "signals_applied": True,
        }

    def process_user_interaction(self, request_data: Dict[str, Any], jwt_token: str = None) -> Dict[str, Any]:
        """
        Process user interaction feedback for RL learning.

        Args:
            request_data: Dictionary containing:
                - userId: User ID (required)
                - postId: Post ID that was interacted with (required)
                - interactionType: Type of interaction (required)
                - additionalContext: Optional additional context

        Returns:
            Success/error response
        """
        try:
            # Update JWT token for this request
            self._update_jwt_token(jwt_token)

            user_id = request_data.get("userId")
            post_id = request_data.get("postId")
            interaction_type = request_data.get("interactionType")

            if not all([user_id, post_id, interaction_type]):
                return {"error": "userId, postId, and interactionType are required"}

            if interaction_type == 'title_tracking_status':
                # Dedicated handler: no RL rewards are reused for tracking, and
                # signals_applied is true even without RL so Spring's ack is truthful.
                return self.process_title_tracking_status(request_data)

            if interaction_type in (
                'not_interested', 'like', 'save', 'watchlist_add'
            ):
                # Any consumed interaction must not resurface from the 24h
                # candidate pool (even after a rotation clears the shown set).
                if self.pool_enabled:
                    fingerprint = self._current_pool_fingerprint(user_id)
                    for content_type in ('posts', 'trailers'):
                        self.pool_cache.remove_candidates(str(user_id), content_type, [int(post_id)], fingerprint)

            # Avoidance signals are ranking inputs, not RL-learning inputs. Apply
            # them through the base enhancer even when RL is unavailable so the
            # dismissal HTTP response is a truthful ack for the next page.
            signals_applied = interaction_type in (
                'not_interested', 'not_interested_undo', 'like', 'save',
                'watchlist_add', 'title_tracking_status'
            )
            if signals_applied and not hasattr(self.metadata_enhancer, 'process_user_interaction'):
                self.metadata_enhancer.process_not_interested_feedback(
                    str(user_id), int(post_id), increment=(interaction_type == 'not_interested')
                )

            # Check if RL-enhanced metadata enhancer is available
            if not hasattr(self.metadata_enhancer, 'process_user_interaction'):
                logger.info(f"RL not active, interaction logged but not processed: user {user_id}, post {post_id}, type {interaction_type}")
                return {
                    "success": True,
                    "message": f"Interaction logged (RL not active): {interaction_type} for user {user_id}",
                    "rl_processed": False,
                    "signals_applied": signals_applied
                }

            # Process through RL-enhanced metadata enhancer
            additional_context = request_data.get("additionalContext", {})
            additional_context.update({
                'timestamp': time.time(),
                'service': 'core-recommendations'
            })

            self.metadata_enhancer.process_user_interaction(
                user_id=str(user_id),
                post_id=int(post_id),
                interaction_type=interaction_type,
                additional_context=additional_context
            )

            logger.info(f"Processed RL interaction: user {user_id}, post {post_id}, type {interaction_type}")

            return {
                "success": True,
                "message": f"Processed {interaction_type} interaction for user {user_id}",
                "rl_processed": True,
                "signals_applied": signals_applied
            }

        except Exception as e:
            logger.error(f"Error processing user interaction: {e}", exc_info=True)
            return {"error": f"Error processing interaction: {str(e)}"}

    def invalidate_user_cache(self, user_id: str, post_id: Optional[Any] = None) -> List[str]:
        """Delete the user's vector/pool keys and targeted metadata for this feedback event."""
        user_id = str(user_id)
        deleted_keys = []
        vector_key = f"{self.user_vector_key_prefix}{user_id}"
        try:
            if self.redis_client.keys(vector_key):
                self.redis_client.delete(vector_key)
                deleted_keys.append(vector_key)
        except Exception as e:
            logger.warning(f"User vector invalidation failed for {vector_key}: {e}")

        try:
            deleted_keys.extend(self.pool_cache.invalidate_user(user_id))
        except Exception as e:
            logger.warning(f"Pool invalidation failed for user {user_id}: {e}")

        metadata_enhancer = getattr(self, 'metadata_enhancer', None)
        if metadata_enhancer is not None and hasattr(metadata_enhancer, 'invalidate_metadata'):
            for metadata_key in [f"user:{user_id}"] + ([f"post:{post_id}"] if post_id else []):
                try:
                    if metadata_enhancer.invalidate_metadata(metadata_key):
                        deleted_keys.append(f"metadata:{metadata_key}")
                except Exception as e:
                    logger.warning(f"Targeted metadata invalidation failed for {metadata_key}: {e}")

        cursor_tracker = getattr(self, 'cursor_tracker', None)
        if cursor_tracker is not None:
            cursor_tracker.pop(user_id, None)
        fingerprints = getattr(self, '_pool_fingerprints', None)
        if fingerprints is not None:
            fingerprints.pop(user_id, None)

        logger.info(f"Invalidated {len(deleted_keys)} cache keys for user {user_id}")
        return deleted_keys

    def get_service_stats(self) -> Dict[str, Any]:
        """Get service statistics including RL stats"""
        try:
            with self._cursor_lock:
                cursors_tracked_count = len(self.cursor_tracker)

            base_stats = {
                "modelLoaded": True,
                "cacheStatus": {
                    "redisConnected": self.redis_client.ping()
                },
                "serviceConnections": {
                    "commentService": self.comment_service_url,
                    "apiBaseUrl": self.api_base_url
                },
                "cursorsTracked": cursors_tracked_count,
                "version": os.environ.get("SERVICE_VERSION", "1.1.0")
            }

            # Candidate pool stats
            with self._cursor_lock:
                cursors_tracked = len(self.cursor_tracker)
                cursor_user_sample = list(self.cursor_tracker.keys())[:10]
            base_stats["candidatePool"] = {
                "enabled": self.pool_enabled,
                "cap": 200,
                "usersTracked": cursors_tracked,
                "poolSizes": {
                    uid: {
                        ct: self.pool_cache.get_pool_size(uid, ct)
                        for ct in ["posts", "trailers"]
                    }
                    for uid in cursor_user_sample
                }
            }

            base_stats["socialContext"] = {
                "enabled": self.social_context_enabled,
                "maxVectorWeight": self.social_vector_max_weight,
                "minFriends": self.social_min_friends,
                "candidateRatio": self.social_candidate_ratio,
                "diversityMaxConsecutive": self.social_diversity_max_consecutive,
                "boostEnabled": getattr(self.metadata_enhancer, 'social_boost_enabled', False),
                "boostCap": getattr(self.metadata_enhancer, 'social_boost_cap', 0.10)
            }

            # Check RL status
            is_rl_enhancer = hasattr(self.metadata_enhancer, 'get_rl_stats')
            base_stats["rl_active"] = is_rl_enhancer and self.rl_enabled

            # Add RL statistics
            try:
                if is_rl_enhancer:
                    rl_stats = self.metadata_enhancer.get_rl_stats()
                    base_stats["rl_enhancement"] = rl_stats.get("rl_enhancement", {})
                    base_stats["metadata_enhancement"] = {
                        "cache_size": rl_stats.get("cache_size", 0),
                        "boost_factors": rl_stats.get("boost_factors", {}),
                        "redis_available": rl_stats.get("redis_available", False)
                    }
                else:
                    # Basic metadata enhancer stats
                    enhancement_stats = self.metadata_enhancer.get_enhancement_stats()
                    base_stats["rl_enhancement"] = {
                        "enabled": False,
                        "mode": "metadata_only",
                        "message": "RL agent not active, using basic metadata enhancement"
                    }
                    base_stats["metadata_enhancement"] = {
                        "cache_size": enhancement_stats.get("cache_size", 0),
                        "boost_factors": enhancement_stats.get("boost_factors", {}),
                        "redis_available": enhancement_stats.get("redis_available", False)
                    }
            except Exception as e:
                logger.warning(f"Error getting enhancement stats: {e}")
                base_stats["rl_enhancement"] = {"error": str(e)}
                base_stats["metadata_enhancement"] = {"error": str(e)}

            return base_stats

        except Exception as e:
            logger.error(f"Error getting service stats: {e}")
            return {"error": str(e)}

# Create service instance
core_service = CoreRecommendationsService()

# API Routes

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    try:
        return jsonify({
            "status": "healthy",
            "service": "core-recommendations",
            "version": "1.0.0",
            "stats": core_service.get_service_stats()
        })
    except Exception as e:
        logger.error(f"Error in health check: {e}")
        return jsonify({
            "status": "unhealthy",
            "error": str(e)
        }), 500

@app.route('/health/recommendations', methods=['GET'])
def recommendation_health_check():
    return jsonify({
        "status": "healthy",
        "service": "core-recommendations",
        "recommendations": core_service.telemetry.snapshot()
    })

@app.route('/recommendations', methods=['POST'])
def get_recommendations():
    """API endpoint for getting recommendations"""
    try:
        request_data = request.json
        if not request_data:
            return jsonify({"error": "No request data provided"}), 400

        # Extract JWT token from request headers
        jwt_token = None
        if extract_jwt_token:
            jwt_token = extract_jwt_token()
        
        response = core_service.get_recommendations(request_data, jwt_token=jwt_token)
        return jsonify(response)
    except Exception as e:
        logger.error(f"Error in recommendations endpoint: {e}", exc_info=True)
        return jsonify({"error": str(e), "postIds": [], "totalCount": 0}), 500

@app.route('/recommendations/posts', methods=['POST'])
def get_post_recommendations():
    """API endpoint for getting post recommendations"""
    try:
        request_data = request.json or {}
        user_id = request_data.get("userId")
        limit = request_data.get("limit", 20)
        include_explanations = request_data.get("includeExplanations", True)

        if not user_id:
            return jsonify({"error": "userId is required"}), 400

        # Extract JWT token from request headers
        jwt_token = None
        if extract_jwt_token:
            jwt_token = extract_jwt_token()

        response = core_service.get_post_recommendations(
            user_id, limit,
            jwt_token=jwt_token,
            include_explanations=include_explanations
        )
        return jsonify(response)
    except Exception as e:
        logger.error(f"Error in post recommendations endpoint: {e}", exc_info=True)
        return jsonify({"error": str(e), "postIds": [], "totalCount": 0}), 500


@app.route('/recommendations/trailers', methods=['POST'])
def get_trailer_recommendations():
    """API endpoint for getting trailer recommendations"""
    try:
        request_data = request.json or {}
        user_id = request_data.get("userId")
        limit = request_data.get("limit", 20)
        include_explanations = request_data.get("includeExplanations", True)

        if not user_id:
            return jsonify({"error": "userId is required"}), 400

        # Extract JWT token from request headers
        jwt_token = None
        if extract_jwt_token:
            jwt_token = extract_jwt_token()

        response = core_service.get_trailer_recommendations(
            user_id, limit,
            jwt_token=jwt_token,
            include_explanations=include_explanations
        )
        return jsonify(response)
    except Exception as e:
        logger.error(f"Error in trailer recommendations endpoint: {e}", exc_info=True)
        return jsonify({"error": str(e), "postIds": [], "totalCount": 0}), 500

@app.route('/interactions', methods=['POST'])
def process_interaction():
    """API endpoint for processing user interactions (RL learning)"""
    try:
        request_data = request.json
        if not request_data:
            return jsonify({"error": "No request data provided"}), 400

        # Extract JWT token from request headers
        jwt_token = None
        if extract_jwt_token:
            jwt_token = extract_jwt_token()
        
        response = core_service.process_user_interaction(request_data, jwt_token=jwt_token)
        
        if "error" in response:
            return jsonify(response), 400
        else:
            return jsonify(response)
            
    except Exception as e:
        logger.error(f"Error in interaction endpoint: {e}", exc_info=True)
        return jsonify({"error": str(e)}), 500


@app.route('/api/internal/ml/users/<user_id>/cache/invalidate', methods=['POST'])
@require_service_role
def invalidate_user_cache(user_id):
    """Invalidate a user's vector, targeted metadata, and preference-scoped pool caches."""
    try:
        args = getattr(request, "args", None)
        post_id = (args.get("postId") if args else None) or (request.get_json(silent=True) or {}).get("postId")
        deleted_keys = core_service.invalidate_user_cache(user_id, post_id=post_id)
        return jsonify({
            "success": True,
            "userId": user_id,
            "deletedKeys": deleted_keys,
        })
    except Exception as e:
        logger.error(f"Error invalidating cache for user {user_id}: {e}", exc_info=True)
        return jsonify({"error": str(e)}), 500


@app.route('/api/internal/ml/users/<user_id>/feedback/summary', methods=['GET', 'POST'])
@require_service_role
def feedback_summary(user_id):
    """Read or replace the explicit feedback summary used by the stage gate."""
    try:
        if request.method == 'POST':
            payload = request.get_json(silent=True) or {}
            summary = core_service.store_feedback_summary(user_id, payload)
            return jsonify({
                "success": True,
                "userId": user_id,
                "feedbackSummary": summary,
            })

        return jsonify({
            "success": True,
            "userId": user_id,
            "feedbackSummary": core_service.get_feedback_summary(user_id),
        })
    except Exception as e:
        logger.error(f"Error handling feedback summary for user {user_id}: {e}", exc_info=True)
        return jsonify({"error": str(e)}), 500

@app.route('/metrics', methods=['GET'])
def get_metrics():
    """Process-local counters for pool rotation, scoring failures, cursor resets."""
    with _metrics_lock:
        snapshot = dict(_metrics)
    snapshot["uptimeSeconds"] = int(time.time() - _START_TIME)
    return jsonify(snapshot)


@app.route('/stats', methods=['GET'])
def get_stats():
    """API endpoint for getting service statistics"""
    try:
        stats = core_service.get_service_stats()
        return jsonify(stats)
    except Exception as e:
        logger.error(f"Error in stats endpoint: {e}", exc_info=True)
        return jsonify({"error": str(e)}), 500


@app.route('/rl/enable', methods=['POST'])
def enable_rl():
    """Enable RL processing"""
    try:
        if not RL_AVAILABLE:
            return jsonify({"error": "RL components not available"}), 400

        if hasattr(core_service.metadata_enhancer, 'rl_manager'):
            core_service.metadata_enhancer.rl_manager.enable_rl()
            core_service.rl_enabled = True
            return jsonify({"success": True, "message": "RL processing enabled"})
        else:
            return jsonify({"error": "RL manager not initialized"}), 400
    except Exception as e:
        logger.error(f"Error enabling RL: {e}", exc_info=True)
        return jsonify({"error": str(e)}), 500


@app.route('/rl/disable', methods=['POST'])
def disable_rl():
    """Disable RL processing"""
    try:
        if hasattr(core_service.metadata_enhancer, 'rl_manager'):
            core_service.metadata_enhancer.rl_manager.disable_rl()
            core_service.rl_enabled = False
            return jsonify({"success": True, "message": "RL processing disabled"})
        else:
            return jsonify({"success": True, "message": "RL was not active"})
    except Exception as e:
        logger.error(f"Error disabling RL: {e}", exc_info=True)
        return jsonify({"error": str(e)}), 500


@app.route('/rl/status', methods=['GET'])
def get_rl_status():
    """Get detailed RL status"""
    try:
        status = {
            "rl_components_available": RL_AVAILABLE,
            "rl_enabled_in_config": core_service.rl_enabled if hasattr(core_service, 'rl_enabled') else False,
            "rl_enhancer_active": hasattr(core_service.metadata_enhancer, 'rl_manager'),
        }

        if hasattr(core_service.metadata_enhancer, 'rl_manager'):
            rl_manager = core_service.metadata_enhancer.rl_manager
            status["rl_manager_status"] = {
                "is_enabled": rl_manager.is_enabled,
                "learning_mode": rl_manager.learning_mode,
                "a_b_test_ratio": rl_manager.a_b_test_ratio,
                "integration_stats": rl_manager.get_integration_stats()
            }

        if hasattr(core_service.metadata_enhancer, 'get_rl_stats'):
            status["rl_stats"] = core_service.metadata_enhancer.get_rl_stats()

        return jsonify(status)
    except Exception as e:
        logger.error(f"Error getting RL status: {e}", exc_info=True)
        return jsonify({"error": str(e)}), 500

@app.route('/', methods=['GET'])
def root():
    """Root endpoint with service information"""
    rl_status = {
        "available": RL_AVAILABLE,
        "enabled": core_service.rl_enabled if hasattr(core_service, 'rl_enabled') else False,
        "active": hasattr(core_service.metadata_enhancer, 'get_rl_stats')
    }

    return jsonify({
        "service": "Core Recommendations Service",
        "version": "1.1.0",
        "description": "ML recommendations with RL-enhanced metadata boosting",
        "rl_status": rl_status,
        "endpoints": {
            "health": "/health",
            "recommendations": "/recommendations",
            "post_recommendations": "/recommendations/posts",
            "trailer_recommendations": "/recommendations/trailers",
            "interactions": "/interactions (RL feedback)",
            "stats": "/stats",
            "cache_invalidate": "/api/internal/ml/users/{userId}/cache/invalidate"
        },
        "features": {
            "vector_cosine_scoring": "User-Post embedding similarity scoring",
            "metadata_enhancement": "Language, genre, cast/crew, recency boosting",
            "rl_enhancement": "Adaptive boost factors based on user interactions" if rl_status["active"] else "Disabled",
            "social_context": "Followed-user taste vector and candidate injection (feature-flagged)"
        }
    })

if __name__ == '__main__':
    port = int(os.environ.get('CORE_SERVICE_PORT', os.environ.get('PORT', 5000)))
    debug = os.environ.get('DEBUG', 'False').lower() == 'true'

    logger.info(f"Starting Core Recommendations Service on port {port}")
    app.run(host='0.0.0.0', port=port, debug=debug)