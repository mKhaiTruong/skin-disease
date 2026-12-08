# --- CACHE
import time
import hashlib

class ResponseCache:
    def __init__(self, ttl_seconds: int = 3):
        self.cache: dict[str, dict] = {}
        self.ttl   = ttl_seconds
        self.stats = {"hits": 0, "misses": 0, "hit_rate": "0%", "cached_entries": 0}
    
    def _make_key(self, query: str) -> str:
        normalized = query.lower().strip()
        return hashlib.md5(normalized.encode()).hexdigest()
    
    def get(self, query: str):
        key = self._make_key(query)
        
        if key not in self.cache:
            self._record_miss()
            return None
        
        entry = self.cache[key]
        if time.time() - entry["timestamp"] > self.ttl:
            del self.cache[key]
            self._record_miss()
            return None
        
        self._record_hit()
        return entry["response"]
    
    def set(self, query: str, response: str):
        key = self._make_key(query)
        self.cache[key] = {
            "response": response,
            "timestamp": time.time()
        }
        self._update_stats()
    
    def _record_hit(self):
        self.stats["hits"]  += 1
        self._update_stats()
    
    def _record_miss(self):
        self.stats["misses"] += 1
        self._update_stats()

    def _update_stats(self):
        total = self.stats["hits"] + self.stats["misses"]
        self.stats["hit_rate"] = f"{self.stats['hits']/total*100:.2f}%" if total else "0%"
        self.stats["cached_entries"] = len(self.cache)
       
import pytest
import time

class TestResponseCache:
    
    def setup_method(self):
        self.cache = ResponseCache(ttl_seconds=3)
        
    # >>> Basic get/set
    def test_miss_on_empty_cache(self):
        result = self.cache.get("What is Python?")
        assert result is None
        
    def test_set_and_get(self):
        self.cache.set("What is Python?", "Python is a programming language")
        result = self.cache.get("What is Python?")
        assert result == "Python is a programming language"

    def test_case_insensitive(self):
        self.cache.set("What is Python?", "Python is a programming language")
        result = self.cache.get("what is python?")
        assert result == "Python is a programming language"

    def test_whitespace_insensitive(self):
        self.cache.set("  What is Python?  ", "Python is a programming language")
        result = self.cache.get("What is Python?")
        assert result == "Python is a programming language"
        
    # >>> TTL
    def test_expired_entry_returns_none(self):
        self.cache.set("What is Python?", "Python is a programming language")
        time.sleep(4)
        result = self.cache.get("What is Python?")
        assert result is None

    def test_entry_valid_before_expiry(self):
        self.cache.set("What is Python?", "Python is a programming language")
        time.sleep(1)
        result = self.cache.get("What is Python?")
        assert result == "Python is a programming language"
        
    # >>> Stats
    def test_stats_hits_misses(self):
        self.cache.get("nonexistent")           # miss
        self.cache.set("key", "value")
        self.cache.get("key")                   # hit
        self.cache.get("key")                   # hit

        assert self.cache.stats["hits"]   == 2
        assert self.cache.stats["misses"] == 1

    def test_stats_hit_rate(self):
        self.cache.get("nonexistent")           # miss
        self.cache.set("key", "value")
        self.cache.get("key")                   # hit

        assert self.cache.stats["hit_rate"] == "50.00%"

    def test_cached_entries_count(self):
        self.cache.set("key1", "value1")
        self.cache.set("key2", "value2")
        assert self.cache.stats["cached_entries"] == 2

    def test_expired_entry_removed_from_count(self):
        self.cache.set("key", "value")
        assert self.cache.stats["cached_entries"] == 1
        time.sleep(4)
        self.cache.get("key")  # trigger expiry cleanup
        assert self.cache.stats["cached_entries"] == 0
        
# pytest tests/test_cache.py -v