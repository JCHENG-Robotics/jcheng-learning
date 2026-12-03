#!/usr/bin/env python3
"""Target-aware SAM3 + Qwen advisor (local copy for HXE-E09).

Differences from the existing advisor:
  - `sam_prompt` and `judge_query` are separate: SAM3 can be prompted with
    "transparent glass bottle" while Qwen is asked a SKU-specific question.
  - Returns green/red pixel ratios inside the mask so the client can reject a
    mask that is a Sprite/Coca-Cola instead of the clear BE WTR bottle.
  - No DDS, no device access, no motion. Same T1 yes/no judge template.
"""

import argparse, base64, io, json, math, threading, time, urllib.request, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np, torch
from PIL import Image, ImageDraw
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

T1 = (
    "Image 1 is the original frame. Image 2 highlights one region with a red box "
    "and dims the rest. Is the highlighted region a {q}? Answer only yes or no."
)


def b64_file(path):
    return base64.b64encode(open(path, "rb").read()).decode()


def b64_bytes(data):
    return base64.b64encode(data).decode()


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
    def __init__(self, ckpt, qwen_url, gate=0.8):
        self.proc = Sam3Processor(
            build_sam3_image_model(checkpoint_path=ckpt, device="cuda", load_from_HF=False),
            resolution=1008,
            device="cuda",
        )
        self.qwen_url = qwen_url
        self.gate = gate
        self.lock = threading.Lock()
        self.overlay_dir = "/tmp/advisor"
        import os

        os.makedirs(self.overlay_dir, exist_ok=True)

    def _overlay(self, img, mask):
        arr = np.array(img).copy()
        m = mask.astype(bool)
        out = (arr.astype(np.float32) * 0.25).astype(np.uint8)
        out[m] = arr[m]
        im = Image.fromarray(out)
        d = ImageDraw.Draw(im)
        ys, xs = np.where(m)
        if len(xs):
            d.rectangle(
                [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
                outline=(255, 0, 0),
                width=3,
            )
        path = self.overlay_dir + "/" + uuid.uuid4().hex + ".png"
        im.save(path)
        return path

    def _judge(self, orig, overlay, query):
        if isinstance(orig, str):
            orig_b64 = b64_file(orig)
        else:
            buf = io.BytesIO()
            orig.save(buf, format="PNG")
            orig_b64 = b64_bytes(buf.getvalue())
        content = [
            {"type": "text", "text": T1.format(q=query)},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + orig_b64}},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64_file(overlay)}},
        ]
        body = {
            "model": "qwen",
            "messages": [{"role": "user", "content": content}],
            "max_tokens": 1,
            "temperature": 0,
            "logprobs": True,
            "top_logprobs": 10,
        }
        req = urllib.request.Request(
            self.qwen_url,
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=120) as r:
            d = json.load(r)
        ch = d["choices"][0]
        lp = (ch.get("logprobs") or {}).get("content") or []
        tops = (lp[0].get("top_logprobs") if lp else []) or []
        vals = {}
        for x in tops:
            tok = str(x.get("token", "")).strip().lower()
            val = float(x.get("logprob"))
            vals[tok] = max(vals.get(tok, -30.0), val)
        ly = vals.get("yes", -30.0)
        ln = vals.get("no", -30.0)
        m = max(ly, ln)
        py = math.exp(ly - m)
        pn = math.exp(ln - m)
        p_yes = py / (py + pn) if (py + pn) > 0 else 0.5
        return str(ch["message"]["content"]).strip(), round(p_yes, 4)

    def infer(self, image_path=None, image_b64=None, sam_prompt="", judge_query=None):
        t0 = time.time()
        if image_b64:
            if len(image_b64) > 12_000_000:
                raise ValueError("image_b64 exceeds 12 MB")
            img = Image.open(io.BytesIO(base64.b64decode(image_b64))).convert("RGB")
        elif image_path:
            img = Image.open(image_path).convert("RGB")
        else:
            raise ValueError("image_path or image_b64 is required")
        query = judge_query or sam_prompt
        with self.lock:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                t = time.time()
                state = self.proc.set_image(img)
                enc_s = time.time() - t
                t = time.time()
                out = self.proc.set_text_prompt(prompt=sam_prompt, state=state)
                prompt_s = time.time() - t
                sc = out.get("scores")
                ms = out.get("masks")
            if sc is None or len(sc) == 0:
                return {
                    "ok": True, "gate": "NO_MASK", "score": 0,
                    "timings": {"encode_s": round(enc_s, 2), "prompt_s": round(prompt_s, 2)},
                }
            bi = int(torch.argmax(sc))
            score = float(sc[bi])
            mask = np.squeeze(ms[bi].float().cpu().numpy()) > 0.5
            area = int(mask.sum())
            ys, xs = np.where(mask)
            bbox = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())] if len(xs) else []
            rle = b64_bytes(np.packbits(mask, axis=None).tobytes())
            colours = colour_ratios(img, mask)
            if score < self.gate:
                return {
                    "ok": True, "gate": "SKIP", "score": round(score, 3),
                    "area": area, "bbox": bbox, "mask_rle": rle,
                    "mask_colours": colours,
                    "timings": {"encode_s": round(enc_s, 2), "prompt_s": round(prompt_s, 2)},
                }
            overlay = self._overlay(img, mask)
            t = time.time()
            ans, p_yes = self._judge(img, overlay, query)
            judge_s = time.time() - t
            try:
                import os

                os.remove(overlay)
            except OSError:
                pass
            return {
                "ok": True, "gate": "JUDGE", "score": round(score, 3),
                "area": area, "bbox": bbox, "mask_rle": rle,
                "mask_colours": colours,
                "judge": {"answer": ans, "p_yes": p_yes, "query": query},
                "timings": {
                    "encode_s": round(enc_s, 2), "prompt_s": round(prompt_s, 2),
                    "judge_s": round(judge_s, 2), "total_s": round(time.time() - t0, 2),
                },
            }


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
            qwen_ok = False
            try:
                with urllib.request.urlopen(
                    self.engine.qwen_url.rsplit("/v1", 1)[0] + "/health", timeout=3
                ) as r:
                    qwen_ok = b"ok" in r.read()
            except Exception:
                pass
            self._json(200, {"ok": True, "model": True, "qwen": qwen_ok,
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
            res = self.engine.infer(
                image_path=req.get("image_path"),
                image_b64=req.get("image_b64"),
                sam_prompt=req.get("sam_prompt", req.get("prompt", "")),
                judge_query=req.get("judge_query"),
            )
            self._json(200, res)
        except Exception as e:
            self._json(500, {"ok": False, "error": repr(e)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="sam3.pt")
    ap.add_argument("--qwen-url", default="http://127.0.0.1:8080/v1/chat/completions")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--gate", type=float, default=0.8)
    args = ap.parse_args()
    Handler.engine = Engine(args.ckpt, args.qwen_url, args.gate)
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"target advisor listening on {args.host}:{args.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
