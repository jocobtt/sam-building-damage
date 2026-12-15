"""Just enough of a Redis client for sam_plat.jobs.RedisQueue, to test its logic without a server.

It checks nothing about Redis itself (that is what running against a real server is for: docs/jobs.md); it makes the queue's own
sequencing of commands testable. Values are stored as bytes, as a real client returns them; expiry is by a settable clock.
"""

from typing import Any, Dict, List, Optional


class FakeRedis:
    def __init__(self) -> None:
        self.now = 1000.0
        self.data: Dict[str, Any] = {}
        self.expires: Dict[str, float] = {}

    @staticmethod
    def b(value: Any) -> bytes:
        return value if isinstance(value, bytes) else str(value).encode()

    def alive(self, key: str) -> bool:
        if key in self.expires and self.expires[key] <= self.now:
            self.data.pop(key, None)
            del self.expires[key]
        return key in self.data

    def ping(self) -> bool:
        return True

    def hset(self, key: str, mapping: Dict[str, Any]) -> int:
        self.alive(key)
        row = self.data.setdefault(key, {})
        for k, v in mapping.items():
            row[self.b(k)] = self.b(v)
        return len(mapping)

    def hgetall(self, key: str) -> Dict[bytes, bytes]:
        return dict(self.data[key]) if self.alive(key) else {}

    def hget(self, key: str, field: str) -> Optional[bytes]:
        return self.hgetall(key).get(self.b(field))

    def hincrby(self, key: str, field: str, amount: int = 1) -> int:
        self.alive(key)
        row = self.data.setdefault(key, {})
        row[self.b(field)] = self.b(int(row.get(self.b(field), b"0")) + amount)
        return int(row[self.b(field)])

    def hdel(self, key: str, *fields: str) -> int:
        row = self.data.get(key, {}) if self.alive(key) else {}
        return sum(row.pop(self.b(f), None) is not None for f in fields)

    def expire(self, key: str, seconds: int) -> bool:
        if self.alive(key):
            self.expires[key] = self.now + seconds
        return key in self.data

    def set(self, key: str, value: Any, ex: Optional[int] = None) -> bool:
        self.data[key] = self.b(value)
        if ex is not None:
            self.expires[key] = self.now + ex
        else:
            self.expires.pop(key, None)
        return True

    def get(self, key: str) -> Optional[bytes]:
        return self.data[key] if self.alive(key) else None

    def delete(self, *keys: str) -> int:
        return sum(self.data.pop(k, None) is not None for k in keys)

    def exists(self, key: str) -> int:
        return int(self.alive(key))

    def lst(self, key: str) -> List[bytes]:
        return self.data.setdefault(key, [])

    def llen(self, key: str) -> int:
        return len(self.data.get(key, []))

    def lpush(self, key: str, *values: Any) -> int:
        for v in values:
            self.lst(key).insert(0, self.b(v))
        return len(self.lst(key))

    def rpush(self, key: str, *values: Any) -> int:
        for v in values:
            self.lst(key).append(self.b(v))
        return len(self.lst(key))

    def lrem(self, key: str, count: int, value: Any) -> int:
        items = self.lst(key)
        removed = 0
        while self.b(value) in items and (count == 0 or removed < abs(count)):
            items.remove(self.b(value))
            removed += 1
        return removed

    def lrange(self, key: str, start: int, stop: int) -> List[bytes]:
        items = self.data.get(key, [])
        return list(items[start : None if stop == -1 else stop + 1])

    def lindex(self, key: str, index: int) -> Optional[bytes]:
        items = self.data.get(key, [])
        return items[index] if -len(items) <= index < len(items) else None

    def lpos(self, key: str, value: Any) -> Optional[int]:
        items = self.data.get(key, [])
        return items.index(self.b(value)) if self.b(value) in items else None

    def lmove(self, source: str, destination: str, src: str = "LEFT", dest: str = "RIGHT") -> Optional[bytes]:
        items = self.data.get(source, [])
        if not items:
            return None
        value = items.pop(-1 if src == "RIGHT" else 0)
        self.lst(destination).insert(0, value) if dest == "LEFT" else self.lst(destination).append(value)
        return value

    def blmove(self, source: str, destination: str, timeout: float, src: str = "LEFT", dest: str = "RIGHT") -> Optional[bytes]:
        return self.lmove(source, destination, src, dest)  # nothing else is running: an empty list stays empty

    def pipeline(self) -> "Pipeline":
        return Pipeline(self)


class Pipeline:
    def __init__(self, client: FakeRedis) -> None:
        self.client, self.calls = client, []

    def __getattr__(self, name: str) -> Any:
        def queued(*args: Any, **kwargs: Any) -> "Pipeline":
            self.calls.append((name, args, kwargs))
            return self

        return queued

    def execute(self) -> List[Any]:
        calls, self.calls = self.calls, []
        return [getattr(self.client, name)(*args, **kwargs) for name, args, kwargs in calls]
