"""Publish held-out dataset frames as CompressedImage on domain 42.

Temporary e2e feeder for the M3 mock loop. It reuses the learning adapter's
frame conversion and the held-out lerobot export; it is not a product node.
"""

from __future__ import annotations

import io
import json
import time

import numpy as np
import rclpy
from PIL import Image
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CompressedImage

DATASET = "/home/jerichocheng/datasets/jcheng-work/m2-formal-20261130/lerobot-val"
TOP = "/perception/uplink/top/image_compressed"
WRIST = "/perception/uplink/left_wrist/image_compressed"
FRAMES = 240
FPS = 20.0


def _to_pil(value) -> Image.Image:
    array = value.detach().cpu().numpy()
    if array.ndim == 3 and array.shape[0] in (1, 3):
        array = np.transpose(array, (1, 2, 0))
    if array.dtype != np.uint8:
        array = np.clip(array * 255.0, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(array)


def _jpeg(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=90)
    return buffer.getvalue()


def main() -> int:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    info = json.loads(open(f"{DATASET}/meta/info.json").read())
    dataset = LeRobotDataset("local/m2-adapter-smoke", root=DATASET)
    count = min(FRAMES, len(dataset))
    print(f"preloading {count} frames from {len(dataset)}", flush=True)
    payloads = []
    for index in range(count):
        sample = dict(dataset[index])
        payloads.append(
            (
                _jpeg(_to_pil(sample["observation.images.top"])),
                _jpeg(_to_pil(sample["observation.images.left_wrist"])),
            )
        )
    print(f"preloaded, fps={info['fps']}", flush=True)

    rclpy.init()
    node = Node("m3_frame_feeder")
    qos = QoSProfile(
        depth=1,
        history=HistoryPolicy.KEEP_LAST,
        reliability=ReliabilityPolicy.BEST_EFFORT,
        durability=DurabilityPolicy.VOLATILE,
    )
    top_pub = node.create_publisher(CompressedImage, TOP, qos)
    wrist_pub = node.create_publisher(CompressedImage, WRIST, qos)
    period = 1.0 / FPS
    index = 0
    try:
        while rclpy.ok():
            top_data, wrist_data = payloads[index % count]
            stamp = node.get_clock().now().to_msg()
            top = CompressedImage()
            top.header.stamp = stamp
            top.format = "jpeg"
            top.data = top_data
            wrist = CompressedImage()
            wrist.header.stamp = stamp
            wrist.format = "jpeg"
            wrist.data = wrist_data
            top_pub.publish(top)
            wrist_pub.publish(wrist)
            index += 1
            time.sleep(period)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
