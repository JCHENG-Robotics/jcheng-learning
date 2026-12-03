#!/usr/bin/env python3
"""Export the E11 accepted BE WTR boxes as a human-correctable YOLO/COCO set.

The images and labels are written outside the repository. Only the manifest and
this script are committed.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

import cv2
import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True, type=Path)
    ap.add_argument("--results", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--jpeg-quality", type=int, default=95)
    args = ap.parse_args()

    out = args.out
    for sub in ("images", "labels"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    (out / "classes.txt").write_text("BE WTR\n")
    (out / "README.md").write_text(
        "# BE WTR box set (E11 accepted, SAM3 pseudo-boxes)\n\n"
        "140 accepted 0826 frames from HXE-E11; **pseudo-boxes, not ground truth**.\n"
        "Correct them before using as detector labels: one box around the clear\n"
        "BE WTR bottle, exclude Coke/Sprite/background; delete the box if the target\n"
        "is not visible.\n\n"
        "## Layout\n\n"
        "- `images/` 224x224 JPEG frames\n"
        "- `labels/` YOLO labels: `0 cx cy w h` (normalized)\n"
        "- `classes.txt` one class: `BE WTR`\n"
        "- `coco.json` COCO detection annotations\n"
        "- `manifest.json` per-box provenance (session/episode/frame, SAM3 score, Qwen judge)\n"
        "- `boxes.csv` quick inspection table\n\n"
        "## Correction\n\n"
        "- labelImg: open `images/`, load `classes.txt`, draw/delete boxes, save YOLO to `labels/`.\n"
        "- CVAT / Label Studio: import `coco.json`, correct, export COCO or YOLO.\n"
        "- Keep one box per image; clamp to the 224x224 frame.\n\n"
        "## Do not\n\n"
        "- Do not train on the uncorrected pseudo-boxes as if they were human labels;\n"
        "  E11 showed transparent-bottle boxes can include background products and\n"
        "  confuse Coke.\n"
    )

    z = np.load(args.cache)
    data = json.loads(args.results.read_text())
    accepted = [r for r in data["results"] if r.get("accepted") and r.get("bbox")]
    images, annotations, manifest, rows = [], [], [], []
    skipped = []
    for image_id, r in enumerate(accepted, 1):
        ep, fr = int(r["episode"]), int(r["frame"])
        idx = np.where((z["episode"] == ep) & (z["frame"] == fr))[0]
        if len(idx) != 1:
            skipped.append({"episode": ep, "frame": fr, "reason": "cache index not unique"})
            continue
        rgb = z["wrist"][int(idx[0])]
        h, w = rgb.shape[:2]
        x1, y1, x2, y2 = [float(v) for v in r["bbox"]]
        x1, x2 = max(0.0, min(x1, w)), max(0.0, min(x2, w))
        y1, y2 = max(0.0, min(y1, h)), max(0.0, min(y2, h))
        bw, bh = x2 - x1, y2 - y1
        if bw < 2 or bh < 2:
            skipped.append({"episode": ep, "frame": fr, "reason": "degenerate box"})
            continue
        stem = f"0826_ep{ep:03d}_f{fr:03d}"
        image_name = f"{stem}.jpg"
        cv2.imwrite(str(out / "images" / image_name),
                    cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, args.jpeg_quality])
        cx, cy = (x1 + bw / 2) / w, (y1 + bh / 2) / h
        (out / "labels" / f"{stem}.txt").write_text(
            f"0 {cx:.6f} {cy:.6f} {bw / w:.6f} {bh / h:.6f}\n"
        )
        images.append({"id": image_id, "file_name": image_name, "width": w, "height": h})
        annotations.append({
            "id": image_id, "image_id": image_id, "category_id": 1,
            "bbox": [round(x1, 3), round(y1, 3), round(bw, 3), round(bh, 3)],
            "area": round(bw * bh, 3), "iscrowd": 0,
        })
        entry = {
            "id": image_id, "file_name": f"images/{image_name}",
            "label_file": f"labels/{stem}.txt", "width": w, "height": h,
            "bbox_xyxy": [round(x1, 3), round(y1, 3), round(x2, 3), round(y2, 3)],
            "bbox_xywh": [round(x1, 3), round(y1, 3), round(bw, 3), round(bh, 3)],
            "session": r["session"], "episode": ep, "frame": fr,
            "sam_score": r.get("score"), "judge": r.get("judge"),
            "prompt": r.get("chosen_prompt"), "mask_colours": r.get("mask_colours"),
        }
        manifest.append(entry)
        rows.append([entry["id"], entry["file_name"], ep, fr,
                     round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2),
                     r.get("score"), (r.get("judge") or {}).get("answer")])

    coco = {
        "info": {"description": "E11 accepted BE WTR pseudo-boxes",
                 "date_created": "2026-12-03"},
        "images": images,
        "annotations": annotations,
        "categories": [{"id": 1, "name": "BE WTR", "supercategory": "product"}],
    }
    (out / "coco.json").write_text(json.dumps(coco, indent=2) + "\n")
    (out / "manifest.json").write_text(json.dumps({
        "source": "HXE-E11 accepted BE WTR expansion",
        "note": "SAM3 pseudo-boxes; correct before training",
        "count": len(manifest),
        "episodes": len({m["episode"] for m in manifest}),
        "entries": manifest,
        "skipped": skipped,
    }, indent=2) + "\n")
    with (out / "boxes.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "file", "episode", "frame", "x1", "y1", "x2", "y2",
                         "sam_score", "judge"])
        writer.writerows(rows)

    print(json.dumps({"out": str(out), "images": len(images), "labels": len(manifest),
                      "episodes": len({m["episode"] for m in manifest}),
                      "skipped": skipped}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
