"""QA:用离线检测结果+动作流核验每条示教 episode,输出 qa_report.json 与复核图。

核验逻辑(每 episode):
  1. 夹爪闭合事件: action[14/15] hi→lo 且保持 hold_frames(见 config)
  2. 货架库存核验(front): 起始窗口内按品牌对检测框中心聚类(半径50px)= "货架位置";
     终止窗口内每个位置若 60px 内已无该品牌框 → 该位置商品被取走。
     用位置匹配而非逐帧计数: 被拎走的瓶子仍可能出现在 front 画面(位置移动),
     逐帧计数会把取走抵消掉。
  3. 时刻核验: 任务品牌位置消失时刻应落在闭合事件 ±drop_match_tol_s 内；该结果作为
     `drop_time_in_tol` 诊断量记录，不再直接否决（front 货架跟踪会因手臂遮挡/慢起升
     失真，腕相机才是直接核验）。其它品牌只有在**有明确消失时刻且落在容差内**时
     才计为歧义（结束窗口不可见不等于被拿走）
  4. 腕部核验: 闭合 ±15 帧内, 动作臂 wrist 相机应检出任务品牌
     (det_conf≥wrist_check_conf，支持 `wrist_check_conf_by_brand` 按品牌覆盖)；
     命中 [wrist_advisory_conf, 阈值) 记为 WRIST_LOW_CONF（advisory），
     只有完全未检出才算 WRIST_UNVERIFIED。YOLO 无框/低置信时，用闭合帧的 wrist
     中心 crop + 现有 DINOv2 品牌参考图做 fallback；中心 crop 命中任务品牌即 OK。
  5. 歧义统计: 各品牌 margin<0.05 或颜色兜底占比
  6. FLAGGED episode 存复核图(front: 闭合前0.5s; wrist: 闭合时刻)

用法(yolo env): python qa.py
"""
import argparse
import json
import os

import av
import cv2
import pyarrow.parquet as pq

from .common import (cam_file_episodes, gripper_close_events, load_dataset_meta,
                    load_frames_arrays, task_to_brand, load_config)
from .detector import MARGIN, TwoStageShelfDetector
from .verdict import classify_verdict, drop_near_events, wrist_band

FPS = 25.0
CLUSTER_R = 50.0    # 起始窗口内框中心聚类半径(px)
LOC_R = 60.0        # 位置存在性匹配半径(px)


def boxes_by_frame(cam_rows):
    """detections rows → dict ep → dict fr → list[box]"""
    out = {}
    for r in cam_rows:
        out.setdefault(r["ep"], {}).setdefault(r["fr"], []).append(r)
    return out


def cluster_centers(boxes):
    """贪心聚类框中心, 返回 [(cx, cy, n)]"""
    cents = []
    for b in boxes:
        cx, cy = (b["x1"] + b["x2"]) / 2, (b["y1"] + b["y2"]) / 2
        for c in cents:
            if (c[0] - cx) ** 2 + (c[1] - cy) ** 2 < CLUSTER_R ** 2:
                c[0] = (c[0] * c[2] + cx) / (c[2] + 1)
                c[1] = (c[1] * c[2] + cy) / (c[2] + 1)
                c[2] += 1
                break
        else:
            cents.append([cx, cy, 1])
    return [tuple(c) for c in cents]


def present_series(bframes, L, cx, cy, brand):
    """逐帧: 该品牌是否有框中心落在 (cx,cy) 60px 内"""
    ser = []
    for fr in range(L):
        ok = False
        for bx in bframes.get(fr, []):
            if bx["neg_hit"] or bx["brand"] != brand:
                continue
            dx = (bx["x1"] + bx["x2"]) / 2 - cx
            dy = (bx["y1"] + bx["y2"]) / 2 - cy
            if abs(dx) < LOC_R and abs(dy) < LOC_R:
                ok = True
                break
        ser.append(ok)
    return ser


def close_wrist_frames(info, eps, events_by_ep):
    """ep -> BGR frame at the close event, decoded once per wrist video file.

    Used by the wrist centre-crop check: the held bottle dominates the centre
    of the wrist view, so a fixed centre crop is a reliable brand query even
    when YOLO-World misses the transparent bottle.
    """
    by_cam = {}
    for ep, events in events_by_ep.items():
        if not events:
            continue
        t, arm = events[0]
        cam = "wrist_left" if arm == "left" else "wrist_right"
        files = cam_file_episodes(eps, info, cam)
        for fidx, fdesc in files.items():
            for e, ls, _le in fdesc["eps"]:
                if e == ep:
                    by_cam.setdefault((cam, fidx), []).append((ep, ls + t, fdesc["path"]))
                    break
    frames = {}
    for _key, items in by_cam.items():
        wanted = {j: ep for ep, j, _path in items}
        cont = av.open(items[0][2])
        stream = next(s for s in cont.streams if s.type == "video")
        j = 0
        for frame in cont.decode(stream):
            ep = wanted.get(j)
            if ep is not None:
                frames[ep] = frame.to_ndarray(format="bgr24")
            j += 1
        cont.close()
    return frames


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(os.path.dirname(__file__), "config", "jcr_mmr_002_bottle_owner-teleop.yaml"))
    ap.add_argument("--only-episodes", default=None)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    root, out_dir = cfg["dataset_root"], cfg["out_dir"]

    info, eps = load_dataset_meta(root)
    data = load_frames_arrays(root)
    dmeta = json.load(open(os.path.join(out_dir, "detections_meta.json")))
    brands = dmeta["brands"]["front"]

    dt = pq.read_table(os.path.join(out_dir, "detections.parquet"))
    rows = dt.to_pylist()
    by_cam = {"front": [], "wrist_left": [], "wrist_right": []}
    for r in rows:
        r["brand"] = brands[r["brand_idx"]] if 0 <= r["brand_idx"] < len(brands) else None
        by_cam[r["camera"]].append(r)
    front = boxes_by_frame(by_cam["front"])
    wrist = {"left": boxes_by_frame(by_cam["wrist_left"]),
             "right": boxes_by_frame(by_cam["wrist_right"])}

    gc = cfg["gripper_close"]
    s0, s1 = cfg["inventory_start_s"]
    e0, e1 = cfg["inventory_end_s"]
    tol0, tol1 = cfg["drop_match_tol_s"]

    only_eps = None
    if args.only_episodes:
        only_eps = {int(x) for x in args.only_episodes.split(",")}

    info["_root"] = root
    events_by_ep = {
        ep: gripper_close_events(
            data["action"][data["episode_index"] == ep], gc["hi"], gc["lo"], gc["hold_frames"]
        )
        for ep in range(len(eps["episode_index"]))
    }
    center_frames, center_det = {}, None
    if cfg.get("wrist_center_check", True):
        selected = {
            ep: ev for ep, ev in events_by_ep.items()
            if only_eps is None or ep in only_eps
        }
        try:
            center_frames = close_wrist_frames(info, eps, selected)
        except Exception as exc:  # keep QA usable without the wrist videos
            print(f"wrist centre check disabled: {exc}")
            center_frames = {}
        if center_frames:
            try:
                center_det = TwoStageShelfDetector(
                    cfg["weights"], cfg["refs_dir"], cfg["refs_neg_dir"]
                )
            except Exception as exc:  # keep QA usable without the detector weights
                print(f"wrist centre check disabled: {exc}")

    amb_stats = {b: {"total": 0, "ambiguous": 0} for b in brands}
    for r in by_cam["front"]:
        if not r["neg_hit"] and r["brand"]:
            amb_stats[r["brand"]]["total"] += 1
            if r["via_color"] or r["margin"] < MARGIN:
                amb_stats[r["brand"]]["ambiguous"] += 1

    report, flagged = [], []
    for ep in range(len(eps["episode_index"])):
        if only_eps is not None and ep not in only_eps:
            continue
        task_text = eps["tasks"][ep][0]
        tb = task_to_brand(task_text, cfg["task_brand_rules"])
        L = eps["length"][ep]
        events = events_by_ep[ep]
        f_ep = front.get(ep, {})

        si0, si1 = int(s0 * FPS), int(s1 * FPS)
        ei0 = max(0, int(L + e0 * FPS))
        shelf, drops, drop_times_all = {}, {}, {b: [] for b in brands}
        for b in brands:
            start_boxes = [bx for fr in range(si0, si1) for bx in f_ep.get(fr, [])
                           if bx["brand"] == b and not bx["neg_hit"]]
            centers = cluster_centers(start_boxes)
            shelf[b] = len(centers)
            gone = 0
            for cx, cy, _n in centers:
                ser = present_series(f_ep, L, cx, cy, b)
                if any(ser[:si1]) and not any(ser[ei0:]):
                    gone += 1
                    for t in range(L):
                        if ser[t]:
                            j = t
                            while j < L and ser[j]:
                                j += 1
                            if j - t >= 15 and not any(ser[j:]):
                                # j is the first absent frame of the last run.
                                drop_times_all[b].append(j / FPS)
                                break
            drops[b] = gone
        t_drop = drops[tb]
        event_frames = [{"frame": t} for t, _arm in events]
        event_times = [t / FPS for t, _arm in events]
        drop_times = {}
        for b in brands:
            times = drop_times_all[b]
            if times and event_times:
                drop_times[b] = min(times, key=lambda x: min(abs(x - e) for e in event_times))
            elif times:
                drop_times[b] = min(times)
            else:
                drop_times[b] = None
        other_near_brands = [
            b for b in brands
            if b != tb and drops[b] > 0
            and any(drop_near_events(t, event_frames, tol0, tol1, FPS) for t in drop_times_all[b])
        ]
        other_near = len(other_near_brands)

        advisory_conf = float(cfg.get("wrist_advisory_conf", 0.2))
        check_conf = float(
            cfg.get("wrist_check_conf_by_brand", {}).get(tb, cfg["wrist_check_conf"])
        )
        ev_info = []
        for t, arm in events:
            w = wrist[arm].get(ep, {})
            w_conf = 0.0
            for fr in range(max(0, t - 15), min(L, t + 15) + 1):
                for bx in w.get(fr, []):
                    if bx["brand"] == tb and not bx["neg_hit"]:
                        w_conf = max(w_conf, bx["det_conf"])
            band = wrist_band(w_conf, check_conf, advisory_conf)
            center_ok, center_brand, center_margin = False, None, None
            frame = center_frames.get(ep)
            if frame is not None and center_det is not None:
                h, w = frame.shape[:2]
                crop = frame[int(h * 0.30):int(h * 1.0), int(w * 0.20):int(w * 0.80)]
                res = center_det.classify_crops([crop])[0]
                if res:
                    center_brand, center_margin, _via = res
                    center_ok = center_brand == tb
            ev_info.append({"frame": t, "arm": arm,
                            "wrist_ok": band == "ok", "wrist_low": band == "low",
                            "wrist_conf": round(w_conf, 3),
                            "wrist_check_conf": check_conf,
                            "wrist_center_ok": center_ok,
                            "wrist_center_brand": center_brand,
                            "wrist_center_margin": (round(center_margin, 3)
                                                    if center_margin is not None else None)})

        verdict = classify_verdict(
            events=ev_info, t_drop=t_drop, other_near=other_near,
        )
        drop_time_in_tol = drop_near_events(
            drop_times[tb], event_frames, tol0, tol1, FPS,
        )

        rec = {"ep": ep, "task": task_text, "task_brand": tb, "length": L,
               "events": ev_info, "shelf_counts_start": shelf, "dropped": drops,
               "drop_time_s": drop_times[tb],
               "drop_times_s": sorted(round(t, 3) for t in drop_times_all[tb]),
               "drop_time_in_tol": drop_time_in_tol,
               "other_near_brands": other_near_brands,
               "other_near_count": other_near, "verdict": verdict}
        report.append(rec)
        if verdict != "OK":
            flagged.append(rec)
        print(f"ep{ep:02d} {tb:7s} {verdict:18s} shelf={shelf} dropped={drops} "
              f"other_near={other_near_brands} "
              f"events={[(e['frame'], e['arm'], e['wrist_ok'], e['wrist_low']) for e in ev_info]}")

    if flagged:
        dump_review(flagged, cfg, info, eps, front, wrist)

    amb = {b: {"boxes": s["total"],
               "ambiguous_rate": round(s["ambiguous"] / s["total"], 3) if s["total"] else None}
           for b, s in amb_stats.items()}
    summary = {"episodes": len(report),
               "verdicts": {v: sum(1 for r in report if r["verdict"] == v)
                            for v in set(r["verdict"] for r in report)},
               "front_brand_ambiguity": amb}
    json.dump({"summary": summary, "episodes": report},
              open(os.path.join(out_dir, "qa_report.json"), "w"), indent=1, ensure_ascii=False)
    print("\nSUMMARY:", json.dumps(summary["verdicts"]))
    print("歧义率(参考图余量不足/颜色兜底):", json.dumps(amb))
    print(f"qa_report.json 已写出; FLAGGED episodes: {[r['ep'] for r in flagged]}")


def dump_review(flagged, cfg, info, eps, front, wrist):
    """FLAGGED episode: front 取闭合前0.5s、wrist 取闭合时刻, 解码画框存 review/"""
    rev_dir = os.path.join(cfg["out_dir"], "review")
    os.makedirs(rev_dir, exist_ok=True)
    info["_root"] = cfg["dataset_root"]
    local_of = {}
    for cam in ("front", "wrist_left", "wrist_right"):
        m = {}
        for fidx, fd in cam_file_episodes(eps, info, cam).items():
            for ep, ls, _le in fd["eps"]:
                m[ep] = (fd["path"], ls)
        local_of[cam] = m

    def decode_at(path, local):
        cont = av.open(path)
        stream = next(s for s in cont.streams if s.type == "video")
        img = None
        for j, frame in enumerate(cont.decode(stream)):
            if j == local:
                img = frame.to_ndarray(format="bgr24")
                break
        cont.close()
        return img

    for rec in flagged:
        ep = rec["ep"]
        for ev in rec["events"]:
            t = ev["frame"]
            jobs = [("front", front, max(0, t - 12), "front"),
                    ("wrist_" + ev["arm"], wrist[ev["arm"]], t, "wrist_" + ev["arm"])]
            for cam_key, dets, fr, name in jobs:
                path, ls = local_of[cam_key].get(ep, (None, None))
                if path is None:
                    continue
                img = decode_at(path, ls + fr)
                if img is None:
                    continue
                for bx in dets.get(ep, {}).get(fr, []):
                    br = bx["brand"] or "NEG"
                    cv2.rectangle(img, (int(bx["x1"]), int(bx["y1"])),
                                  (int(bx["x2"]), int(bx["y2"])), (0, 255, 0), 2)
                    cv2.putText(img, f"{br} {bx['det_conf']:.2f} m{bx['margin']:.2f}",
                                (int(bx["x1"]), max(int(bx["y1"]) - 6, 12)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                cv2.putText(img, f"ep{ep} {rec['verdict']} f{fr} {rec['task_brand']}",
                            (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                cv2.imwrite(os.path.join(rev_dir, f"ep{ep:03d}_ev{ev['frame']}_{name}.jpg"), img)
    print(f"复核图已存: {rev_dir}")


if __name__ == "__main__":
    main()
