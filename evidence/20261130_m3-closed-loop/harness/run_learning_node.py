"""Launch the learning inference node with the formal checkpoint on domain 42."""

import sys

PARAMS = [
    "--ros-args",
    "-p", "profile_id:=piper_x",
    "-p", "checkpoint:=/opt/jcheng/models/m2-formal-piper-x-v1-20261130/checkpoints/008000/pretrained_model",
    "-p", "expected_model_sha256:=sha256:29de9ffe7a402e113b93d0ac3a0a1452f215b497c5c1067f4f9dfcf355b25ec4",
    "-p", "model_id:=m2-formal-piper-x-v1",
    "-p", "task:=商品整理",
    "-p", "device:=cuda",
    "-p", "fps:=30.0",
    "-p", "max_rate_hz:=5.0",
    "-p", "observation_age_max_ms:=500.0",
    "-p", "max_step_rad:=0.3",
    "-p", "max_gripper_step_m:=0.1",
    "-p", "state_topic:=/jcheng/telemetry/state",
    "-p", "top_topic:=/perception/uplink/top/image_compressed",
    "-p", "wrist_topic:=/perception/uplink/left_wrist/image_compressed",
]
sys.argv = ["jcheng_learning_inference"] + PARAMS
from jcheng_learning_inference.node import main

raise SystemExit(main())
