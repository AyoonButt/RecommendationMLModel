import fnmatch
import logging
import threading
import time

logger = logging.getLogger("mock-redis")


class MockRedis:
    """Simple in-memory mock for Redis when no real Redis is available."""

    def __init__(self, decode_responses=True):
        self.data = {}
        self.expiry = {}
        self.client_name = "default"
        self._lock = threading.Lock()
        logger.info("Initialized MockRedis for local development")

    def get(self, key):
        """Get value for key, respecting expiration times."""
        with self._lock:
            self._check_expiry(key)
            value = self.data.get(key)
        logger.debug(f"GET {key} -> {value if value is None else '(data)'}")
        return value

    def mget(self, keys):
        """Get values for multiple keys in a single call."""
        return [self.get(key) for key in keys]

    def set(self, key, value):
        """Set key to value without expiration."""
        logger.debug(f"SET {key}")
        with self._lock:
            self.data[key] = value
        return True

    def setex(self, key, ttl, value):
        """Set key to value with expiration time in seconds."""
        logger.debug(f"SETEX {key} {ttl}s")
        with self._lock:
            self.data[key] = value
            self.expiry[key] = time.time() + ttl
        return True

    def expire(self, key, ttl):
        """Set an expiration time (seconds) on an existing key."""
        with self._lock:
            if key in self.data:
                self.expiry[key] = time.time() + ttl
                return True
        return False

    def hincrby(self, key, field, amount=1):
        """Atomically increment a hash field, creating the hash if needed."""
        with self._lock:
            self._check_expiry(key)
            hash_value = self.data.get(key)
            if not isinstance(hash_value, dict):
                hash_value = {}
                self.data[key] = hash_value
            new_value = int(hash_value.get(field, 0)) + int(amount)
            hash_value[field] = new_value
            return new_value

    def hset(self, key, field, value):
        """Set a single hash field."""
        with self._lock:
            self._check_expiry(key)
            hash_value = self.data.get(key)
            if not isinstance(hash_value, dict):
                hash_value = {}
                self.data[key] = hash_value
            is_new = field not in hash_value
            hash_value[field] = value
            return 1 if is_new else 0

    def hgetall(self, key):
        """Return the whole hash as a field -> value dict."""
        with self._lock:
            self._check_expiry(key)
            value = self.data.get(key)
            return dict(value) if isinstance(value, dict) else {}

    def hdel(self, key, *fields):
        """Delete one or more hash fields, returning the number removed."""
        count = 0
        with self._lock:
            self._check_expiry(key)
            hash_value = self.data.get(key)
            if isinstance(hash_value, dict):
                for field in fields:
                    if field in hash_value:
                        del hash_value[field]
                        count += 1
        return count

    def hlen(self, key):
        """Return the number of fields in a hash (0 if missing)."""
        with self._lock:
            self._check_expiry(key)
            value = self.data.get(key)
            return len(value) if isinstance(value, dict) else 0

    def delete(self, *keys):
        """Delete one or more keys."""
        count = 0
        with self._lock:
            for key in keys:
                logger.debug(f"DEL {key}")
                if key in self.data:
                    del self.data[key]
                    count += 1
                    if key in self.expiry:
                        del self.expiry[key]
        return count

    def keys(self, pattern):
        """Find all keys matching pattern."""
        with self._lock:
            self._check_all_expiry()
            matched_keys = [key for key in self.data.keys() if fnmatch.fnmatch(key, pattern)]
        logger.debug(f"KEYS {pattern} -> {len(matched_keys)} matches")
        return matched_keys

    def ping(self):
        """Test connectivity - always returns True."""
        logger.debug("PING -> PONG")
        return True

    def client_setname(self, name):
        """Set the client name."""
        logger.debug(f"CLIENT SETNAME {name}")
        self.client_name = name
        return True

    def client_getname(self):
        """Get the client name."""
        return self.client_name

    def _check_expiry(self, key):
        """Check if a key has expired and remove it if so. Caller must hold self._lock."""
        if key in self.expiry and self.expiry[key] < time.time():
            del self.data[key]
            del self.expiry[key]

    def _check_all_expiry(self):
        """Check all keys for expiration. Caller must hold self._lock."""
        now = time.time()
        expired_keys = [k for k, exp in self.expiry.items() if exp < now]
        for key in expired_keys:
            if key in self.data:
                del self.data[key]
            del self.expiry[key]