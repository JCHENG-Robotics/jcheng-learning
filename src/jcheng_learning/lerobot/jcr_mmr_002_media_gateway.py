"""JCR-MMR-002 media gateway fetcher.

Ported from B3 ``lerobot-jcr-mmr-002`` ``robots/jcr-mmr-002/recording.py`` ``JcrMmr002MediaFetcher``.
It resolves a sealed ``media_reference`` through the token gateway
(``POST /v1/resolve`` then ``GET <fetch_path>``), verifies size and SHA-256, and
decodes ``rgb8``/``z16`` payloads. Standard library plus numpy only; no bridge,
policy or device import.

The fetcher is structurally compatible with the ``MediaFetcher`` protocol in
``jcheng_learning.lerobot.jcr_mmr_002_media``: it is a callable that returns an array.
4xx responses are deterministic media/auth/hash failures and are not retried.
"""

from __future__ import annotations

import hashlib
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Mapping

import numpy as np

MEDIA_UNRESOLVABLE = "MEDIA_UNRESOLVABLE"
MEDIA_SIZE_MISMATCH = "MEDIA_SIZE_MISMATCH"
MEDIA_HASH_MISMATCH = "MEDIA_HASH_MISMATCH"

_KINDS = {
    "IMAGE": 0,
    "DEPTH_IMAGE": 1,
    "VIDEO_FRAME": 2,
    "POINT_CLOUD": 3,
    "OTHER": 4,
}
_TIMESTAMP_QUALITIES = {
    "EXACT_JCRMMR002_MONOTONIC": 0,
    "ALIGNED_EXTERNAL": 1,
    "RECEIPT_ANCHORED_EXTERNAL": 2,
    "RECEIPT_ESTIMATED": 3,
    "UNKNOWN": 4,
}
DEFAULT_MAX_BYTES = 64 * 1024 * 1024


class JcrMmr002MediaGatewayError(RuntimeError):
    """The gateway rejected or corrupted a media reference; ``code`` is stable."""

    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(f"{code}: {message}")


class JcrMmr002MediaGateway:
    """Fetch JCR-MMR-002 MediaReference bytes through the token media gateway."""

    def __init__(
        self,
        base_url: str,
        secret: str,
        timeout_s: float = 3.0,
        *,
        max_retries: int = 2,
        retry_sleep_s: float = 0.05,
        max_bytes: int = DEFAULT_MAX_BYTES,
    ):
        if max_retries < 0:
            raise ValueError("max_retries must be non-negative")
        if timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        if max_bytes <= 0:
            raise ValueError("max_bytes must be positive")
        self.base_url = base_url.rstrip("/")
        self.secret = secret
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.retry_sleep_s = retry_sleep_s
        self.max_bytes = max_bytes

    @staticmethod
    def gateway_reference(reference: Mapping[str, Any]) -> dict[str, Any]:
        """Normalize event JSON to the gateway reference schema."""
        out = dict(reference)
        out.pop("schema", None)
        out.pop("type", None)
        out["sha256_hex"] = str(reference.get("sha256_hex") or reference.get("sha256") or "")
        out.pop("sha256", None)
        kind = reference.get("kind", 0)
        if isinstance(kind, str):
            out["kind"] = _KINDS.get(kind.upper(), _KINDS["OTHER"])
        quality = reference.get("timestamp_quality", 0)
        if isinstance(quality, str):
            out["timestamp_quality"] = _TIMESTAMP_QUALITIES.get(
                quality.upper(), _TIMESTAMP_QUALITIES["UNKNOWN"]
            )
        return out

    def _resolve(self, gateway_ref: dict[str, Any]) -> str:
        body = json.dumps({"media_reference": gateway_ref}).encode("utf-8")
        request = urllib.request.Request(
            self.base_url + "/v1/resolve",
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.secret}",
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
            resolved = json.loads(response.read().decode("utf-8"))
        fetch_path = resolved.get("fetch_path") if isinstance(resolved, dict) else None
        if not isinstance(fetch_path, str) or not fetch_path:
            raise JcrMmr002MediaGatewayError(MEDIA_UNRESOLVABLE, "gateway response has no fetch_path")
        split = urllib.parse.urlsplit(fetch_path)
        if split.scheme or split.netloc or not fetch_path.startswith("/"):
            raise JcrMmr002MediaGatewayError(
                MEDIA_UNRESOLVABLE, "gateway fetch_path must be an absolute path, not a URL"
            )
        return fetch_path

    def _fetch_once(self, reference: Mapping[str, Any]) -> bytes:
        gateway_ref = self.gateway_reference(reference)
        fetch_path = self._resolve(gateway_ref)
        with urllib.request.urlopen(self.base_url + fetch_path, timeout=self.timeout_s) as response:
            payload = response.read(self.max_bytes + 1)
        if len(payload) > self.max_bytes:
            raise JcrMmr002MediaGatewayError(
                MEDIA_SIZE_MISMATCH,
                f"media payload is larger than {self.max_bytes} bytes",
            )
        return payload

    def __call__(self, reference: Mapping[str, Any]) -> np.ndarray:
        payload: bytes | None = None
        last_error: BaseException | None = None
        for attempt in range(self.max_retries + 1):
            try:
                payload = self._fetch_once(reference)
                break
            except urllib.error.HTTPError as exc:
                # 4xx is a deterministic media/auth/hash failure; retrying it
                # cannot repair the reference.
                if 400 <= exc.code < 500:
                    code = MEDIA_UNRESOLVABLE
                    detail = str(exc)
                    try:
                        body = json.loads(exc.read().decode("utf-8"))
                        error = body.get("error") if isinstance(body, dict) else None
                        if isinstance(error, dict):
                            code = str(error.get("code", code))
                            detail = str(error.get("message", detail))
                    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError):
                        pass
                    raise JcrMmr002MediaGatewayError(
                        code, f"media gateway rejected reference: {detail}"
                    ) from exc
                last_error = exc
                if attempt >= self.max_retries:
                    raise JcrMmr002MediaGatewayError(
                        MEDIA_UNRESOLVABLE, f"media fetch failed after retries: {exc}"
                    ) from exc
                time.sleep(self.retry_sleep_s)
            except JcrMmr002MediaGatewayError:
                raise
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
                last_error = exc
                if attempt >= self.max_retries:
                    raise JcrMmr002MediaGatewayError(
                        MEDIA_UNRESOLVABLE, f"media fetch failed after retries: {exc}"
                    ) from exc
                time.sleep(self.retry_sleep_s)
        if payload is None:
            raise JcrMmr002MediaGatewayError(MEDIA_UNRESOLVABLE, f"media fetch failed: {last_error}")

        expected_size = int(reference.get("content_size_bytes", 0) or 0)
        if expected_size and len(payload) != expected_size:
            raise JcrMmr002MediaGatewayError(
                MEDIA_SIZE_MISMATCH,
                f"media size mismatch: expected {expected_size}, got {len(payload)}",
            )
        expected_hash = str(
            reference.get("sha256") or reference.get("sha256_hex") or ""
        ).lower()
        if expected_hash and hashlib.sha256(payload).hexdigest() != expected_hash:
            raise JcrMmr002MediaGatewayError(MEDIA_HASH_MISMATCH, "media sha256 mismatch")

        encoding = str(reference.get("encoding", ""))
        height = int(reference.get("height", 0) or 0)
        width = int(reference.get("width", 0) or 0)
        if encoding == "rgb8" and height > 0 and width > 0:
            if len(payload) != height * width * 3:
                raise JcrMmr002MediaGatewayError(
                    MEDIA_SIZE_MISMATCH, "rgb8 payload does not match dimensions"
                )
            return np.frombuffer(payload, dtype=np.uint8).reshape(height, width, 3).copy()
        if encoding == "z16" and height > 0 and width > 0:
            if float(reference.get("depth_unit_m", 0.0) or 0.0) <= 0.0:
                raise JcrMmr002MediaGatewayError(
                    MEDIA_UNRESOLVABLE, "z16 depth_unit_m must be positive"
                )
            if len(payload) != height * width * 2:
                raise JcrMmr002MediaGatewayError(
                    MEDIA_SIZE_MISMATCH, "z16 payload does not match dimensions"
                )
            return np.frombuffer(payload, dtype=np.uint16).reshape(height, width, 1).copy()
        raise JcrMmr002MediaGatewayError(
            MEDIA_UNRESOLVABLE, f"unsupported media encoding: {encoding!r}"
        )
