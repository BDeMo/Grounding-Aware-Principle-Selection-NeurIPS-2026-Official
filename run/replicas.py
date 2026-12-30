"""Route complete principle requests to independent OpenAI-compatible servers."""
import asyncio
import os
from urllib.parse import urlsplit


def parse_urls(value: str) -> tuple[str, ...]:
    """Validate server roots before sending any image to a replica."""
    urls = []
    for item in value.split(","):
        root = item.strip().rstrip("/")
        url = urlsplit(root)
        if (url.scheme not in ("http", "https") or not url.hostname or url.username is not None
                or url.port == 0 or url.netloc.endswith(":") or "?" in root or "#" in root
                or "\\" in root or any(c.isspace() for c in root)):
            raise ValueError("Expected comma-separated HTTP(S) server roots without credentials")
        host = f"[{url.hostname}]" if ":" in url.hostname else url.hostname
        default_port = 443 if url.scheme == "https" else 80
        port = f":{url.port}" if url.port not in (None, default_port) else ""
        urls.append(f"{url.scheme}://{host}{port}{url.path}")
    if len(set(urls)) != len(urls):
        raise ValueError("Each model replica must have a distinct URL")
    return tuple(urls)


def configured_urls():
    return parse_urls(os.environ.get("QWEN_URLS", os.environ.get("QWEN_URL", "http://127.0.0.1:8001")))


class ReplicaPool:
    """One pool per event loop. Each server has its own in-flight request limit."""

    def __init__(self, urls, concurrency):
        if not urls or concurrency < 1:
            raise ValueError("Require a model replica and positive QWEN_CONCURRENCY")
        self.urls = tuple(urls)
        self._limits = [asyncio.Semaphore(concurrency) for _ in self.urls]
        self.capacity = len(self.urls) * concurrency
        self._next = 0

    def reserve(self, count=1):
        # Reserve a whole generation without yielding to other concurrent questions.
        start = self._next
        self._next = (start + count) % len(self.urls)
        return [(start + i) % len(self.urls) for i in range(count)]

    async def post(self, client, replica, path, payload):
        async with self._limits[replica]:
            return await client.post(self.urls[replica] + "/" + path.lstrip("/"), json=payload)
