#!/usr/bin/env python3
"""SAM3 top-K bottle proposal service for HXE-E15 (no Qwen, no motion)."""

from __future__ import annotations

import argparse
import base64
import io
import json
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import torch
from PIL import Image, ImageDraw
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor


def colour_ratios(img, mask):
    hsv = np.array(img.convert("HSV"), dtype=np.uint8)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    green = (h >= 50) & (h <= 120) & (s >= 100) & (v >= 50)
    red = ((h <= 15) | (h >= 240)) & (s >= 120) & (v >= 50)
    n = int(mask.sum())
    if n == 0:
        return {"green": 0.0, "red": 0.0}
    return {"green": float((green & mask).sum() / n),
            "red": float((red & mask).sum() / n)}


class Engine:
    def __init__(self, ckpt):
        self.proc = Sam3Processor(
            build_sam3_image_model(checkpoint_path=ckpt, device="cuda", load_from_HF=False),
            resolution=1008,
            device="cuda",
        )
        self.lock = threading.Lock()

    def infer(self, image_b64=None, sam_prompt="bottle", top_k=5):
        if not image_b64:
            raise ValueError("image_b64 is required")
        if len(image_b64) > 12_000_000:
            raise ValueError("image_b64 exceeds 12 MB")
        img = Image.open(io.BytesIO(base64.b64decode(image_b64))).convert("RGB")
        t0 = time.time()
        with self.lock:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                state = self.proc.set_image(img)
                out = self.proc.set_text_prompt(prompt=sam_prompt, state=state)
                sc = out.get("scores")
                ms = out.get("masks")
        if sc is None or len(sc) == 0:
            return {"ok": True, "candidates": [], "timings": {"total_s": round(time.time() - t0, 2)}}
        order = torch.argsort(sc, descending=True)[:max(1, int(top_k))]
        candidates = []
        for idx in order:
            score = float(sc[int(idx)])
            mask = np.squeeze(ms[int(idx)].float().cpu().numpy()) > 0.5
            ys, xs = np.where(mask)
            bbox = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())] if len(xs) else []
            candidates.append({
                "score": round(score, 4),
                "bbox": bbox,
                "area": int(mask.sum()),
                "mask_colours": colour_ratios(img, mask),
                "mask_rle": base64.b64encode(np.packbits(mask, axis=None).tobytes()).decode(),
            })
        return {"ok": True, "candidates": candidates,
                "timings": {"total_s": round(time.time() - t0, 2)}}


class Handler(BaseHTTPRequestHandler):
    engine = None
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
            self._json(200, {"ok": True, "model": True,
                             "pid": __import__("os").getpid(),
                             "uptime_s": round(time.time() - self.started, 1)})
        else:
            self._json(404, {"ok": False, "error": "not found"})

    def do_POST(self):
        if self.path != "/infer":
            self._json(404, {"ok": False, "error": "not found"})
            return
        try:
            n = int(self.headers.get("Content-Length", 0))
            req = json.loads(self.rfile.read(n))
            res = self.engine.infer(image_b64=req.get("image_b64"),
                                    sam_prompt=req.get("sam_prompt", "bottle"),
                                    top_k=int(req.get("top_k", 5)))
            self._json(200, res)
        except Exception as e:
            self._json(500, {"ok": False, "error": repr(e)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="sam3.pt")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8092)
    args = ap.parse_args()
    Handler.engine = Engine(args.ckpt)
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"topk service listening on {args.host}:{args.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
