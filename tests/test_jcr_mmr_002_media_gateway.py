import hashlib
import http.server
import json
import threading

import numpy as np
import pytest

from jcheng_learning.lerobot.jcr_mmr_002_media_gateway import (
    JcrMmr002MediaGateway,
    JcrMmr002MediaGatewayError,
)


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def _send(self, status, payload, content_type="application/json"):
        body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length))
        state = self.server.state
        state["posts"].append((self.path, body, self.headers.get("Authorization")))
        status = state.get("resolve_status", 200)
        if status != 200:
            self._send(status, state.get("resolve_body", {"error": {"code": "DENIED"}}))
            return
        self._send(200, {"fetch_path": state.get("fetch_path", "/blob")})

    def do_GET(self):
        state = self.server.state
        state["gets"] += 1
        if state.get("fail_times", 0) > 0:
            state["fail_times"] -= 1
            self._send(state.get("fail_status", 500), {"error": {"code": "REFRESH"}})
            return
        status = state.get("get_status", 200)
        if status != 200:
            self._send(status, state.get("get_body", {"error": {"code": "DENIED"}}))
            return
        self._send(200, state["payload"], "application/octet-stream")


@pytest.fixture
def gateway():
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.state = {"posts": [], "gets": 0}
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server, f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def rgb_payload(width=6, height=4):
    return bytes(range(width * height * 3))


def reference(**overrides):
    ref = {
        "schema": "ercs.jcr-mmr-002.media_reference.v1",
        "type": "media_reference",
        "encoding": "rgb8",
        "width": 6,
        "height": 4,
        "content_size_bytes": 4 * 6 * 3,
        "sha256": hashlib.sha256(rgb_payload()).hexdigest(),
        "kind": "IMAGE",
        "timestamp_quality": "EXACT_JCRMMR002_MONOTONIC",
    }
    ref.update(overrides)
    return ref


def test_rgb8_fetch_returns_the_image_and_normalizes_the_reference(gateway):
    server, base = gateway
    server.state["payload"] = rgb_payload()
    image = JcrMmr002MediaGateway(base, "s3cret", retry_sleep_s=0)(reference())
    assert image.shape == (4, 6, 3)
    assert image.dtype == np.uint8
    assert image.flags.writeable
    assert server.state["posts"][0][0] == "/v1/resolve"
    assert server.state["posts"][0][2] == "Bearer s3cret"
    media = server.state["posts"][0][1]["media_reference"]
    assert "schema" not in media and "type" not in media and "sha256" not in media
    assert media["sha256_hex"] == reference()["sha256"]
    assert media["kind"] == 0
    assert media["timestamp_quality"] == 0
    assert server.state["gets"] == 1


def test_z16_fetch_returns_depth(gateway):
    server, base = gateway
    depth = (np.arange(4 * 6, dtype=np.uint16) * 3).tobytes()
    server.state["payload"] = depth
    ref = reference(
        encoding="z16",
        depth_unit_m=0.001,
        content_size_bytes=len(depth),
        sha256=hashlib.sha256(depth).hexdigest(),
    )
    image = JcrMmr002MediaGateway(base, "secret", retry_sleep_s=0)(ref)
    assert image.shape == (4, 6, 1)
    assert image.dtype == np.uint16
    assert image[0, 1, 0] == 3


def test_size_and_hash_mismatches_are_reported(gateway):
    server, base = gateway
    server.state["payload"] = rgb_payload()
    client = JcrMmr002MediaGateway(base, "secret", retry_sleep_s=0)
    with pytest.raises(JcrMmr002MediaGatewayError) as caught:
        client(reference(content_size_bytes=10))
    assert caught.value.code == "MEDIA_SIZE_MISMATCH"
    with pytest.raises(JcrMmr002MediaGatewayError) as caught:
        client(reference(sha256="0" * 64))
    assert caught.value.code == "MEDIA_HASH_MISMATCH"


def test_4xx_is_not_retried_and_keeps_the_gateway_code(gateway):
    server, base = gateway
    server.state["get_status"] = 401
    server.state["get_body"] = {"error": {"code": "MEDIA_EXPIRED", "message": "expired"}}
    with pytest.raises(JcrMmr002MediaGatewayError) as caught:
        JcrMmr002MediaGateway(base, "secret", retry_sleep_s=0)(reference())
    assert caught.value.code == "MEDIA_EXPIRED"
    assert server.state["gets"] == 1


def test_5xx_is_retried(gateway):
    server, base = gateway
    server.state["payload"] = rgb_payload()
    server.state["fail_times"] = 2
    client = JcrMmr002MediaGateway(base, "secret", max_retries=2, retry_sleep_s=0)
    image = client(reference())
    assert image.shape == (4, 6, 3)
    assert server.state["gets"] == 3


def test_absolute_fetch_path_is_rejected(gateway):
    server, base = gateway
    server.state["fetch_path"] = "http://evil.example/blob"
    with pytest.raises(JcrMmr002MediaGatewayError) as caught:
        JcrMmr002MediaGateway(base, "secret", retry_sleep_s=0)(reference())
    assert caught.value.code == "MEDIA_UNRESOLVABLE"
    assert server.state["gets"] == 0


def test_unsupported_encoding_and_bad_z16_unit(gateway):
    server, base = gateway
    server.state["payload"] = b"\x00" * 10
    client = JcrMmr002MediaGateway(base, "secret", retry_sleep_s=0)
    digest = hashlib.sha256(b"\x00" * 10).hexdigest()
    with pytest.raises(JcrMmr002MediaGatewayError) as caught:
        client(reference(encoding="jpeg", content_size_bytes=10, sha256=digest))
    assert caught.value.code == "MEDIA_UNRESOLVABLE"
    with pytest.raises(JcrMmr002MediaGatewayError) as caught:
        client(reference(encoding="z16", depth_unit_m=0, content_size_bytes=10, sha256=digest))
    assert caught.value.code == "MEDIA_UNRESOLVABLE"


def test_payload_larger_than_the_limit_is_rejected(gateway):
    server, base = gateway
    server.state["payload"] = rgb_payload()
    client = JcrMmr002MediaGateway(base, "secret", retry_sleep_s=0, max_bytes=10)
    with pytest.raises(JcrMmr002MediaGatewayError) as caught:
        client(reference())
    assert caught.value.code == "MEDIA_SIZE_MISMATCH"


def test_gateway_reference_accepts_unknown_strings_as_other():
    media = JcrMmr002MediaGateway.gateway_reference(
        {"sha256_hex": "ab", "kind": "lidar", "timestamp_quality": "weird"}
    )
    assert media["sha256_hex"] == "ab"
    assert media["kind"] == 4
    assert media["timestamp_quality"] == 4
