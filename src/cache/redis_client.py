
"""
Redis cache client for storing query-response pairs.
"""

import json
import logging
from typing import Optional, Any
import redis

logger = logging.getLogger(__name__)


class RedisCache:
    """
    Redis-based cache for RAG system responses.
    """

    def __init__(
        self,
        redis_url: str = "redis://localhost:6379/0",
        default_ttl: int = 3600,
        enabled: bool = True
    ):
        self.redis_url = redis_url
        self.default_ttl = default_ttl
        self.enabled = enabled
        self.client = None

        if self.enabled:
            try:
                self.client = redis.from_url(redis_url, decode_responses=True)
                self.client.ping()
                logger.info("✅ Redis connected successfully.")
            except Exception as e:
                logger.warning(f"Redis connection failed: {e}. Cache disabled.")
                self.enabled = False

    def _build_key(self, query: str, user_id: str = "default") -> str:
        """Generate cache key from query and user."""
        normalized = " ".join(query.strip().split())
        return f"rag:cache:{user_id}:{normalized}"

    def get(self, query: str, user_id: str = "default") -> Optional[dict]:
        """Get cached response."""
        if not self.enabled or not self.client:
            return None
        try:
            key = self._build_key(query, user_id)
            data = self.client.get(key)
            if data:
                logger.info(f"✅ Cache HIT: {query[:30]}...")
                return json.loads(data)
            logger.info(f"❌ Cache MISS: {query[:30]}...")
            return None
        except Exception as e:
            logger.warning(f"Cache get failed: {e}")
            return None

    def set(self, query: str, response: dict, user_id: str = "default", ttl: Optional[int] = None) -> bool:
        """Store response in cache."""
        if not self.enabled or not self.client:
            return False
        try:
            key = self._build_key(query, user_id)
            ttl = ttl or self.default_ttl
            self.client.setex(key, ttl, json.dumps(response, ensure_ascii=False))
            logger.info(f"✅ Cached: {query[:30]}...")
            return True
        except Exception as e:
            logger.warning(f"Cache set failed: {e}")
            return False

    def invalidate(self, query: str, user_id: str = "default") -> bool:
        """Remove cached response."""
        if not self.enabled or not self.client:
            return False
        try:
            key = self._build_key(query, user_id)
            self.client.delete(key)
            return True
        except Exception:
            return False

    def clear(self) -> bool:
        """Clear all cache."""
        if not self.enabled or not self.client:
            return False
        try:
            keys = self.client.keys("rag:cache:*")
            if keys:
                self.client.delete(*keys)
            logger.info("Cache cleared.")
            return True
        except Exception:
            return False