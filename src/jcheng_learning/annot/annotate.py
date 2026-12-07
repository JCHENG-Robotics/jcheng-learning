"""对 1012-color 数据集逐帧离线两阶段检测, 结果写 JSONL(按全局 index)。

对齐恒等式(第一轮审计已验证): 每路相机按 file-000,001,... 顺序解码的第 j 帧
落在 episode e 的文件局部帧区间 [round(from_ts*fps), round(to_ts*fps)) 内, 其
全局 index = dataset_from_index[e] + (j - local_start)。episode 边界处断言校验。

wrist 相机只跑夹爪闭合事件窗口(见 config.yaml wrist_window_s), front 全量。
可断点续跑: 已有 JSONL 中最后 index 之前的帧只解码计数、不再过模型。

用法(yolo conda env):
  python annotate.py --camera front
  python annotate.py --camera wrist_left --only-episodes 0,3,5   # 冒烟
"""
import argparse
import json
import os
import time

import av

from .common import (cam_file_episodes, gripper_close_events, load_dataset_meta,
                    load_frames_arrays, load_config)
from .detector import TwoStageShelfDetector


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(os.path.dirname(__file__), "config", "jcr_mmr_002_bottle_owner-teleop.yaml"))
    ap.add_argument("--camera", required=True, choices=["front", "wrist_left", "wrist_right"])
    ap.add_argument("--only-episodes", default=None, help="逗号分隔 ep 号(冒烟用)")
    ap.add_argument("--limit-model-frames", type=int, default=0, help="最多过模型帧数(0=不限)")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    root = cfg["dataset_root"]
    out_dir = cfg["out_dir"]
    os.makedirs(out_dir, exist_ok=True)
    cam = args.camera
    out_path = os.path.join(out_dir, f"annot_{cam}.jsonl")

    info, eps = load_dataset_meta(root)
    info["_root"] = root
    fps = float(info["fps"])
    files = cam_file_episodes(eps, info, cam)

    only_eps = None
    if args.only_episodes:
        only_eps = {int(x) for x in args.only_episodes.split(",")}

    # wrist: 预计算闭合事件窗口 → 每 episode 需过模型的局部帧区间(episode 内 0-based)
    # front: 全量(None)
    targets = {}
    if cam == "front":
        targets = {ep: None for ep in range(len(eps["episode_index"]))}
    else:
        data = load_frames_arrays(root)
        gc = cfg["gripper_close"]
        w0, w1 = cfg["wrist_window_s"]
        for ep in range(len(eps["episode_index"])):
            a = data["action"][data["episode_index"] == ep]
            iv = []
            for t, _arm in gripper_close_events(a, gc["hi"], gc["lo"], gc["hold_frames"]):
                lo = max(0, int(t - abs(w0) * fps))
                hi = min(eps["length"][ep], int(t + w1 * fps) + 1)
                iv.append((lo, hi))
            targets[ep] = iv

    det = TwoStageShelfDetector(cfg["weights"], cfg["refs_dir"], cfg["refs_neg_dir"])
    brands = det.class_names  # 与 refs/ 目录名一致(coke/fanta/glass/sprite)
    bidx = {b: i for i, b in enumerate(brands)}
    json.dump({"camera": cam, "brands": brands},
              open(os.path.join(out_dir, f"annot_{cam}.brands.json"), "w"))

    last_done = -1
    if os.path.exists(out_path):
        with open(out_path) as f:
            lines = [ln for ln in f if ln.strip()]
        if lines:
            last_done = json.loads(lines[-1])["i"]
            print(f"断点续跑: 已有标注到 index={last_done}, 之前的帧只解码跳过")
    outf = open(out_path, "a" if last_done >= 0 else "w")

    n_model, t0 = 0, time.time()
    stop_early = False
    for fidx in sorted(files):
        fdesc = files[fidx]
        eps_iv = sorted(fdesc["eps"])
        # 文件局部帧 j → (global_index, ep, 是否过模型)
        lut = {}
        for ep, ls, le in eps_iv:
            if only_eps is not None and ep not in only_eps:
                continue
            gs = int(eps["dataset_from_index"][ep])
            t_iv = targets[ep]
            for j in range(ls, le):
                k = j - ls
                do = (t_iv is None) or any(lo <= k < hi for lo, hi in t_iv)
                lut[j] = (gs + k, ep, do, k)
        expected_j = eps_iv[-1][2]

        cont = av.open(fdesc["path"])
        stream = next(s for s in cont.streams if s.type == "video")
        buf, buf_ref = [], []
        j = 0
        for frame in cont.decode(stream):
            gi, ep, do, k = lut.get(j, (None, None, False, None))
            if do and gi > last_done:
                buf.append(frame.to_ndarray(format="bgr24"))
                buf_ref.append((gi, ep, k))
                if len(buf) >= cfg["batch"]:
                    n_model = _flush(det, buf, buf_ref, outf, cfg, bidx, fps, n_model)
                    buf, buf_ref = [], []
                    if args.limit_model_frames and n_model >= args.limit_model_frames:
                        stop_early = True
                        break
            j += 1
        if buf and not stop_early:
            n_model = _flush(det, buf, buf_ref, outf, cfg, bidx, fps, n_model)
        cont.close()
        if stop_early:
            break
        assert j == expected_j, f"{cam} file-{fidx}: 解码 {j} 帧 != 期望 {expected_j}"
        outf.flush()
        print(f"{cam} file-{fidx:03d}: 解码 {j} 帧, 累计过模型 {n_model}, "
              f"{n_model / (time.time() - t0):.1f} fps")

    outf.close()
    if stop_early:
        print(f"达到 --limit-model-frames={args.limit_model_frames}, 提前停止(未写 .done)")
        return
    with open(out_path + ".done", "w") as f:
        f.write(str(n_model))
    print(f"{cam} 完成: {n_model} 帧过模型, 用时 {(time.time() - t0) / 60:.1f} 分钟")


def _flush(det, buf, buf_ref, outf, cfg, bidx, fps, n_model):
    gis, eps_, ks = zip(*buf_ref)
    for gi, ep, k, boxes in zip(gis, eps_, ks,
                                det.detect_batch(buf, imgsz=cfg["imgsz"], conf=cfg["conf"],
                                                 iou=cfg["iou"])):
        rec = {"i": gi, "ep": ep, "fr": k, "t": round(k / fps, 3),
               "b": [[round(x, 1) for x in bx["xyxy"]] +
                     [round(bx["det_conf"], 3),
                      bidx.get(bx["brand"], -1) if not bx["neg_hit"] else -1,
                      round(bx["margin"], 3), int(bx["via_color"]), int(bx["neg_hit"])]
                     for bx in boxes]}
        outf.write(json.dumps(rec, separators=(",", ":")) + "\n")
        n_model += 1
    return n_model


if __name__ == "__main__":
    main()
