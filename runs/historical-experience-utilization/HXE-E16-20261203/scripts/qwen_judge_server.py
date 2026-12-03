#!/usr/bin/env python3
"""Qwen crop-verification service for HXE-E16 (no SAM3, no motion).

Given an image and a bbox, builds a dimmed overlay with a red box and asks Qwen
the fixed T1 yes/no question for a product query. Returns answer + p_yes.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from PIL import Image, ImageDraw

T1 = (
    "Image 1 is the original frame. Image 2 highlights one region with a red box "
    "and dims the rest. Is the highlighted region a {q}? Answer only yes or no."
)


def b64_bytes(data: bytes) -> str:
    return base64.b64encode(data).decode()


def b64_file(path: str) -> str:
    return b64_bytes(open(path, "rb").read())


def judge(qwen_url: str, orig: Image.Image, bbox, query: str):
    arr = np.array(orig).copy()
    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    overlay = (arr.astype(np.float32) * 0.25).astype(np.uint8)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(arr.shape[1] - 1, x2), min(arr.shape[0] - 1, y2)
    overlay[y1:y2 + 1, x1:x2 + 1] = arr[y1:y2 + 1, x1:x2 + 1]
    im = Image.fromarray(overlay)
    d = ImageDraw.Draw(im)
    d.rectangle([x1, y1, x2, y2], outline=(255, 0, 0), width=3)
    buf = io.BytesIO()
    orig.save(buf, format="PNG")
    orig_b64 = b64_bytes(buf.getvalue())
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    ov_b64 = b64_bytes(buf.getvalue())
    content = [
        {"type": "text", "text": T1.format(q=query)},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + orig_b64}},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + ov_b64}},
    ]
    body = {"model": "qwen", "messages": [{"role": "user", "content": content}],
            "max_tokens": 1, "temperature": 0, "logprobs": True, "top_logprobs": 10}
    req = urllib.request.Request(qwen_url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        data = json.load(r)
    ch = data["choices"][0]
    lp = (ch.get("logprobs") or {}).get("content") or []
    tops = (lp[0].get("top_logprobs") if lp else []) or []
    vals = {}
    for x in tops:
        tok = str(x.get("token", "")).strip().lower()
        val = float(x.get("logprob"))
        vals[tok] = max(vals.get(tok, -30.0), val)
    ly, ln = vals.get("yes", -30.0), vals.get("no", -30.0)
    m = max(ly, ln)
    py, pn = math.exp(ly - m), math.exp(ln - m)
    p_yes = py / (py + pn) if (py + pn) > 0 else 0.5
    return str(ch["message"]["content"]).strip(), round(p_yes, 4)


class Handler(BaseHTTPRequestHandler):
    qwen_url = ""
    started = time.time()

    def log_message(self, fmt, *args):
        pass

    def _json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            ok = False
            try:
                with urllib.request.urlopen(
                    self.qwen_url.rsplit("/v1", 1)[0] + "/health", timeout=3
                ) as r:
                    ok = b"ok" in r.read()
            except Exception:
                pass
            self._json(200, {"ok": True, "qwen": ok,
                             "pid": __import__("os").getpid(),
                             "uptime_s": round(time.time() - self.started, 1)})
        else:
            self._json(404, {"ok": False, "error": "not found"})

    def do_POST(self):
        if self.path != "/judge":
            self._json(404, {"ok": False, "error": "not found"})
            return
        try:
            n = int(self.headers.get("Content-Length", 0))
            req = json.loads(self.rfile.read(n))
            img = Image.open(io.BytesIO(base64.b64decode(req["image_b64"]))).convert("RGB")
            ans, p_yes = judge(self.qwen_url, img, req["bbox"], req["query"])
            self._json(200, {"ok": True, "answer": ans, "p_yes": p_yes})
        except Exception as e:
            self._json(500, {"ok": False, "error": repr(e)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qwen-url", default="http://127.0.0.1:8080/v1/chat/completions")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8093)
    args = ap.parse_args()
    Handler.qwen_url = args.qwen_url
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"qwen judge listening on {args.host}:{args.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
