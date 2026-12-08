"""Polite HTTP session: per-domain rate limit, robots.txt, retry with backoff, on-disk cache.

robots.txt is enforced for crawled pages (respect_robots=True, the default). Documented APIs
(MediaWiki API, figshare API, GitHub API, HF) are called with respect_robots=False and follow
their own API usage policies instead; callers must pass that explicitly.
"""
from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path
from urllib import robotparser
from urllib.parse import urlencode, urlparse

import requests

log = logging.getLogger(__name__)

RETRY_STATUS = {429, 500, 502, 503, 504}


class RobotsDisallowed(RuntimeError):
    pass


class FetchError(RuntimeError):
    pass


class PoliteSession:
    def __init__(self, user_agent: str, min_interval_s: float = 1.0, max_retries: int = 5,
                 backoff_base_s: float = 2.0, timeout_s: float = 60):
        self.user_agent = user_agent
        self.min_interval_s = min_interval_s
        self.max_retries = max_retries
        self.backoff_base_s = backoff_base_s
        self.timeout_s = timeout_s
        self.s = requests.Session()
        self.s.headers["User-Agent"] = user_agent
        self._last: dict[str, float] = {}
        self._robots: dict[str, robotparser.RobotFileParser] = {}
        self.robots_txt: dict[str, str] = {}

    @classmethod
    def from_config(cls, cfg: dict) -> "PoliteSession":
        from .config import user_agent
        h = cfg["http"]
        return cls(user_agent(cfg), h["min_interval_s"], h["max_retries"], h["backoff_base_s"], h["timeout_s"])

    # -- rate limiting ------------------------------------------------------
    def _wait(self, url: str) -> None:
        domain = urlparse(url).netloc
        last = self._last.get(domain)
        if last is not None:
            delay = self.min_interval_s - (time.monotonic() - last)
            if delay > 0:
                time.sleep(delay)
        self._last[domain] = time.monotonic()

    # -- robots -------------------------------------------------------------
    def robots_allowed(self, url: str) -> bool:
        p = urlparse(url)
        base = f"{p.scheme}://{p.netloc}"
        if base not in self._robots:
            rp = robotparser.RobotFileParser()
            resp = self._request("GET", base + "/robots.txt", allow_status={404, 401, 403, 410})
            if resp.status_code == 200:
                self.robots_txt[base] = resp.text
                rp.parse(resp.text.splitlines())
            elif resp.status_code in (401, 403):
                rp.disallow_all = True
            else:  # 404/410: no robots.txt -> allowed
                rp.allow_all = True
            self._robots[base] = rp
        return self._robots[base].can_fetch(self.user_agent, url)

    # -- core request with retries -----------------------------------------
    def _request(self, method: str, url: str, allow_status: set[int] | None = None,
                 **kw) -> requests.Response:
        allow_status = allow_status or set()
        kw.setdefault("timeout", self.timeout_s)
        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            self._wait(url)
            try:
                resp = self.s.request(method, url, **kw)
            except (requests.ConnectionError, requests.Timeout) as e:
                last_err = e
                sleep = self.backoff_base_s * (2 ** attempt)
                log.warning("%s %s -> %s; retry %d in %.1fs", method, url, type(e).__name__, attempt + 1, sleep)
                time.sleep(sleep)
                continue
            if resp.status_code in RETRY_STATUS:
                retry_after = resp.headers.get("Retry-After")
                sleep = float(retry_after) if retry_after and retry_after.isdigit() else self.backoff_base_s * (2 ** attempt)
                last_err = FetchError(f"HTTP {resp.status_code} for {url}")
                log.warning("%s %s -> HTTP %d; retry %d in %.1fs", method, url, resp.status_code, attempt + 1, sleep)
                resp.close()
                time.sleep(sleep)
                continue
            if resp.status_code >= 400 and resp.status_code not in allow_status:
                body = resp.text[:500] if not kw.get("stream") else ""
                raise FetchError(f"HTTP {resp.status_code} for {resp.url}: {body}")
            return resp
        raise FetchError(f"Giving up on {url} after {self.max_retries + 1} attempts: {last_err!r}")

    def get(self, url: str, params: dict | None = None, *, respect_robots: bool = True,
            cache_dir: Path | None = None, headers: dict | None = None,
            stream: bool = False) -> requests.Response | "CachedResponse":
        full = url + ("?" + urlencode(sorted(params.items())) if params else "")
        if respect_robots and not self.robots_allowed(full):
            raise RobotsDisallowed(f"robots.txt disallows {full} for UA {self.user_agent!r}")
        if cache_dir is not None and not stream:
            cached = CachedResponse.load(cache_dir, full)
            if cached is not None:
                return cached
        resp = self._request("GET", url, params=params, headers=headers, stream=stream)
        if cache_dir is not None and not stream:
            CachedResponse.save(cache_dir, full, resp)
        return resp

    def read_prefix(self, url: str, n_bytes: int, *, headers: dict | None = None,
                    respect_robots: bool = True) -> bytes:
        """Read only the first n_bytes of a (possibly huge) resource, via Range + streaming."""
        if respect_robots and not self.robots_allowed(url):
            raise RobotsDisallowed(f"robots.txt disallows {url}")
        hdrs = {"Range": f"bytes=0-{n_bytes - 1}", **(headers or {})}
        resp = self._request("GET", url, headers=hdrs, stream=True)
        try:
            buf = bytearray()
            for chunk in resp.iter_content(65536):
                buf.extend(chunk)
                if len(buf) >= n_bytes:
                    break
            return bytes(buf[:n_bytes])
        finally:
            resp.close()


class CachedResponse:
    """Minimal response stand-in for cache hits (status_code, url, content, text, json())."""

    def __init__(self, url: str, status_code: int, content: bytes, encoding: str | None):
        self.url, self.status_code, self.content, self.encoding = url, status_code, content, encoding
        self.from_cache = True

    @property
    def text(self) -> str:
        return self.content.decode(self.encoding or "utf-8", errors="replace")

    def json(self):
        return json.loads(self.text)

    @staticmethod
    def _key(url: str) -> str:
        return hashlib.sha256(url.encode()).hexdigest()

    @classmethod
    def load(cls, cache_dir: Path, url: str) -> "CachedResponse | None":
        k = cls._key(url)
        body, meta = cache_dir / f"{k}.body", cache_dir / f"{k}.meta.json"
        if body.exists() and meta.exists():
            m = json.loads(meta.read_text(encoding="utf-8"))
            return cls(m["url"], m["status_code"], body.read_bytes(), m.get("encoding"))
        return None

    @classmethod
    def save(cls, cache_dir: Path, url: str, resp: requests.Response) -> None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        k = cls._key(url)
        (cache_dir / f"{k}.body").write_bytes(resp.content)
        meta = {"url": resp.url, "request_url": url, "status_code": resp.status_code,
                "encoding": resp.encoding, "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        (cache_dir / f"{k}.meta.json").write_text(json.dumps(meta), encoding="utf-8")
