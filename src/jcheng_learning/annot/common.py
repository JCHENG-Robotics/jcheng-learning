"""annotate.py / qa.py 共用:数据集元数据加载、夹爪闭合事件检测。"""
import json
import os

import numpy as np
import pyarrow.parquet as pq


def load_config(path):
    """Load a YAML config and expand the environment paths.

    Required environment variables:
      JCR_MMR_002_DATASET_ROOT  LeRobot v3 dataset root (e.g. the OwnerTeleop 1015 corpus)
      JCR_MMR_002_AGENT_ROOT    JCR-MMR-002-Agent tree (refs/, refs_neg/, YOLO-World weights)
      JCR_MMR_002_ANNOT_OUT     output directory (defaults to ./annot_out)
    """
    import yaml

    cfg = yaml.safe_load(open(path, encoding='utf-8'))

    def expand(value):
        if not isinstance(value, str):
            return value
        out = os.path.expandvars(value)
        return "" if "${" in out else out

    for key in ('dataset_root', 'refs_dir', 'refs_neg_dir', 'weights', 'out_dir'):
        if key in cfg:
            cfg[key] = expand(cfg[key])
    if not cfg.get('dataset_root'):
        raise ValueError('dataset_root is empty; set JCR_MMR_002_DATASET_ROOT')
    if not cfg.get('out_dir'):
        cfg['out_dir'] = 'annot_out'
    return cfg


ACTION_GRIPPER_DIMS = {"left": 14, "right": 15}  # data parquet action[16] 布局


def load_dataset_meta(root):
    info = json.load(open(os.path.join(root, "meta", "info.json")))
    eps_t = pq.read_table(os.path.join(root, "meta", "episodes", "chunk-000", "file-000.parquet"))
    eps = {k: eps_t.column(k).to_pylist() for k in eps_t.schema.names}
    assert eps["episode_index"] == list(range(len(eps["episode_index"])))
    return info, eps


def cam_file_episodes(eps, info, cam):
    """camera → {file_index: [ep,...]}; 每 episode 在该文件内的局部帧区间
    [round(from_ts*fps), round(to_ts*fps))。file 路径用 info.json video_path 模板。"""
    fps = info["fps"]
    key = f"videos/observation.images.{cam}"
    out = {}
    for ep in range(len(eps["episode_index"])):
        fidx = eps[f"{key}/file_index"][ep]
        cidx = eps[f"{key}/chunk_index"][ep]
        ls = int(round(eps[f"{key}/from_timestamp"][ep] * fps))
        le = int(round(eps[f"{key}/to_timestamp"][ep] * fps))
        if le - ls != eps["length"][ep]:
            raise AssertionError(f"{cam} ep{ep}: 局部帧数 {le-ls} != length {eps['length'][ep]}")
        path = info["video_path"].format(video_key=f"observation.images.{cam}",
                                         chunk_index=cidx, file_index=fidx)
        out.setdefault(fidx, {"chunk": cidx, "path": os.path.join(info.get("_root", ""), path),
                              "eps": []})
        out[fidx]["eps"].append((ep, ls, le))
    return out


def ep_global_range(eps, ep):
    """data parquet 的全局 index 区间 [from, to)。优先用 dataset_from_index 列。"""
    return int(eps["dataset_from_index"][ep]), int(eps["dataset_to_index"][ep])


def load_frames_arrays(root):
    """data parquet → dict(index, episode_index, action[N,16], timestamp)。"""
    t = pq.read_table(os.path.join(root, "data", "chunk-000", "file-000.parquet"),
                      columns=["index", "episode_index", "action", "timestamp"])
    idx = np.asarray(t.column("index").to_pylist(), dtype=np.int64)
    ep = np.asarray(t.column("episode_index").to_pylist(), dtype=np.int64)
    action = np.asarray([list(r) for r in t.column("action").to_pylist()], dtype=np.float32)
    ts = np.asarray(t.column("timestamp").to_pylist(), dtype=np.float64)
    return {"index": idx, "episode_index": ep, "action": action, "timestamp": ts}


def gripper_close_events(action_ep, hi, lo, hold_frames):
    """action 夹爪维 hi→lo 且保持 ≥hold_frames → 闭合事件。
    返回 [(frame_idx_in_episode, arm), ...], frame 0-based(episode 内)。"""
    ev = []
    for arm, d in ACTION_GRIPPER_DIMS.items():
        a = action_ep[:, d]
        below = a < lo
        t = 1
        while t < len(a):
            if below[t] and not below[t - 1]:
                j = t
                while j < len(a) and below[j]:
                    j += 1
                if j - t >= hold_frames and bool((a[:t] > hi).any()):
                    ev.append((t, arm))
                t = j
            else:
                t += 1
    return sorted(ev)


def task_to_brand(task_text, rules):
    low = task_text.lower()
    for k, b in rules.items():
        if k.lower() in low:
            return b
    raise ValueError(f"task 文本无法映射品牌: {task_text!r}")
