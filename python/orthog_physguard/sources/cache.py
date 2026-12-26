# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Deterministic SHA-256 Disk Cache and Zero-Dependency HTTP Fetcher for External Knowledge Sources.

Design invariants:
  - Pure Python standard library only (``urllib.request``, ``hashlib``, ``json``).
  - Air-gap safe: setting ``ORTHOG_PHYSGUARD_OFFLINE=1`` disables all outbound HTTP requests.
  - Bounded downloads: refuses payloads exceeding ``MAX_DOWNLOAD_BYTES`` to protect workstation RAM.
  - Tamper-evident cache entries: every cached artifact stores and verifies its SHA-256 digest.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any, Dict, Optional, Tuple
import urllib.error
import urllib.request

DEFAULT_TIMEOUT_SEC: float = 15.0
MAX_DOWNLOAD_BYTES: int = 25 * 1024 * 1024  # 25 MiB cap (covers full QUDT TTL ~12 MiB safely)
USER_AGENT: str = (
    "OrthogPhysGuard/0.3 (+https://github.com/AReCoS-LLC/orthogAndphysGuardLLM; info@arecos.net)"
)


class OfflineModeError(RuntimeError):
    """Raised when an outbound network lookup is attempted while offline mode is active."""


class ExternalFetchError(RuntimeError):
    """Raised when an external knowledge source cannot be fetched or exceeds safety bounds."""


def is_offline_mode() -> bool:
    val = os.environ.get("ORTHOG_PHYSGUARD_OFFLINE", "").strip().lower()
    return val in ("1", "true", "yes", "on")


def get_cache_dir() -> Path:
    override = os.environ.get("ORTHOG_PHYSGUARD_CACHE_DIR", "").strip()
    if override:
        return Path(override)
    return Path.home() / ".cache" / "orthog_physguard"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def fetch_url_bytes(
    url: str,
    *,
    timeout: float = DEFAULT_TIMEOUT_SEC,
    headers: Optional[Dict[str, str]] = None,
    max_bytes: int = MAX_DOWNLOAD_BYTES,
) -> Tuple[bytes, Dict[str, str]]:
    """Fetch raw bytes from ``url`` using pure stdlib ``urllib`` with bounded memory safety."""
    if is_offline_mode():
        raise OfflineModeError(
            f"Outbound lookup to '{url}' blocked because ORTHOG_PHYSGUARD_OFFLINE is enabled."
        )
    req_headers = {
        "User-Agent": USER_AGENT,
        "Accept": "application/json, text/plain, application/xml, text/turtle, */*",
    }
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, headers=req_headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            content_len = resp.headers.get("Content-Length")
            if content_len is not None:
                try:
                    if int(content_len) > max_bytes:
                        raise ExternalFetchError(
                            f"Response from '{url}' declares {content_len} bytes (> {max_bytes} byte safety limit)."
                        )
                except ValueError:
                    pass
            chunks = []
            total = 0
            while True:
                buf = resp.read(65536)
                if not buf:
                    break
                total += len(buf)
                if total > max_bytes:
                    raise ExternalFetchError(
                        f"Response from '{url}' exceeded {max_bytes} byte safety limit."
                    )
                chunks.append(buf)
            resp_headers = {k.lower(): v for k, v in resp.headers.items()}
            return b"".join(chunks), resp_headers
    except (OfflineModeError, ExternalFetchError):
        raise
    except urllib.error.HTTPError as exc:
        raise ExternalFetchError(f"HTTP {exc.code} fetching '{url}': {exc.reason}") from exc
    except urllib.error.URLError as exc:
        raise ExternalFetchError(f"Network error fetching '{url}': {exc.reason}") from exc
    except OSError as exc:
        raise ExternalFetchError(f"I/O error fetching '{url}': {exc}") from exc


def fetch_url_json(
    url: str,
    *,
    timeout: float = DEFAULT_TIMEOUT_SEC,
    headers: Optional[Dict[str, str]] = None,
) -> Any:
    raw, _ = fetch_url_bytes(url, timeout=timeout, headers=headers)
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ExternalFetchError(f"Invalid JSON payload from '{url}': {exc}") from exc


def _safe_cache_key(key: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", key.strip()).strip("._-")
    digest = sha256_text(key)[:12]
    if not cleaned:
        return digest
    if len(cleaned) > 64:
        cleaned = cleaned[:64]
    return f"{cleaned}_{digest}"


class SourceCache:
    """SHA-256 verified local disk cache for synced metrology & equation knowledge sources."""

    def __init__(self, root: Optional[Path] = None) -> None:
        self.root = Path(root) if root is not None else get_cache_dir()

    def _entry_path(self, namespace: str, key: str) -> Path:
        safe_ns = re.sub(r"[^A-Za-z0-9_-]+", "_", namespace.strip()) or "default"
        return self.root / safe_ns / f"{_safe_cache_key(key)}.json"

    def get_json(self, namespace: str, key: str) -> Optional[Dict[str, Any]]:
        path = self._entry_path(namespace, key)
        if not path.is_file():
            return None
        try:
            envelope = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        payload = envelope.get("payload")
        recorded_sha = envelope.get("payload_sha256", "")
        if payload is None or not recorded_sha:
            return None
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        if sha256_bytes(canonical) != recorded_sha:
            # Corrupted or tampered cache entry: refuse silently using it
            return None
        return envelope

    def put_json(
        self,
        namespace: str,
        key: str,
        payload: Any,
        *,
        source_url: str = "",
        source_version: str = "",
        raw_sha256: str = "",
    ) -> Path:
        path = self._entry_path(namespace, key)
        path.parent.mkdir(parents=True, exist_ok=True)
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        envelope = {
            "key": key,
            "namespace": namespace,
            "source_url": source_url,
            "source_version": source_version,
            "raw_sha256": raw_sha256,
            "payload_sha256": sha256_bytes(canonical),
            "cached_at_utc": utc_now_iso(),
            "payload": payload,
        }
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(envelope, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)
        return path

    def list_namespace(self, namespace: str) -> Dict[str, Dict[str, Any]]:
        safe_ns = re.sub(r"[^A-Za-z0-9_-]+", "_", namespace.strip()) or "default"
        ns_dir = self.root / safe_ns
        if not ns_dir.is_dir():
            return {}
        out: Dict[str, Dict[str, Any]] = {}
        for p in sorted(ns_dir.glob("*.json")):
            try:
                env = json.loads(p.read_text(encoding="utf-8"))
                k = env.get("key")
                payload = env.get("payload")
                recorded_sha = env.get("payload_sha256", "")
                if not isinstance(k, str) or payload is None or not recorded_sha:
                    continue
                canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
                if sha256_bytes(canonical) != recorded_sha:
                    continue
                out[k] = env
            except (OSError, json.JSONDecodeError):
                continue
        return out


__all__ = [
    "DEFAULT_TIMEOUT_SEC",
    "ExternalFetchError",
    "MAX_DOWNLOAD_BYTES",
    "OfflineModeError",
    "SourceCache",
    "USER_AGENT",
    "fetch_url_bytes",
    "fetch_url_json",
    "get_cache_dir",
    "is_offline_mode",
    "sha256_bytes",
    "sha256_text",
    "utc_now_iso",
]
