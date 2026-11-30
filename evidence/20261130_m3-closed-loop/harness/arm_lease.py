"""Arm the mock runtime and acquire an arm lease on domain 42 (e2e helper)."""

from __future__ import annotations

import sys

import rclpy
from rclpy.node import Node
from jcheng_interfaces.msg import ContractVersion as ContractMsg
from jcheng_interfaces.srv import AcquireLease, ArmSystem, ResetSafety

from jcheng_system_core.config import load_contract

ROOT = "/home/jerichocheng/01_Projects/jcheng-robotics/.worktrees/state-relay-20261130"
ARM_CONFIRM = "I_HAVE_A_CLEAR_WORKSPACE_AND_SUPPORT"


def contract_msg():
    version = load_contract(f"{ROOT}/configs/contract.yaml").version
    return ContractMsg(
        major=version.major,
        minor=version.minor,
        patch=version.patch,
        contract_hash=version.contract_hash,
    )


def main() -> int:
    rclpy.init()
    node = Node("m3_e2e_operator")
    from jcheng_interfaces.msg import RobotState

    state_holder = {}

    def on_state(message):
        state_holder["state"] = message

    node.create_subscription(RobotState, "/jcheng/telemetry/state", on_state, 10)
    reset_client = node.create_client(ResetSafety, "/jcheng/safety/reset")
    arm_client = node.create_client(ArmSystem, "/jcheng/safety/arm")
    lease_client = node.create_client(AcquireLease, "/jcheng/authority/acquire_lease")
    try:
        for client, name in (
            (reset_client, "reset"),
            (arm_client, "arm"),
            (lease_client, "lease"),
        ):
            if not client.wait_for_service(timeout_sec=10.0):
                print(f"{name} service unavailable", file=sys.stderr)
                return 1
        deadline = rclpy.duration.Duration(seconds=10)
        end = node.get_clock().now() + deadline
        while "state" not in state_holder and node.get_clock().now() < end:
            rclpy.spin_once(node, timeout_sec=0.2)
        state = state_holder.get("state")
        if state is None:
            print("no state on /jcheng/telemetry/state", file=sys.stderr)
            return 1
        contract = contract_msg()
        reset_request = ResetSafety.Request()
        reset_request.operator_id = "m3-e2e"
        reset_request.reason = "stale-state latch after sim discovery"
        reset_request.confirm_phrase = "I_HAVE_VERIFIED_THE_BUS_AND_CLEARED_THE_STOP"
        reset_request.contract = contract
        reset_future = reset_client.call_async(reset_request)
        rclpy.spin_until_future_complete(node, reset_future, timeout_sec=10.0)
        reset_response = reset_future.result()
        print(
            "reset: accepted={} state={} message={}".format(
                reset_response.accepted,
                reset_response.safety.state,
                reset_response.message,
            )
        )
        arm_request = ArmSystem.Request()
        arm_request.operator_id = "m3-e2e"
        arm_request.checklist_hash = "m3-mock-loop"
        arm_request.confirm_phrase = ARM_CONFIRM
        arm_request.contract = contract
        arm_request.profile_hash = state.profile_hash
        arm_future = arm_client.call_async(arm_request)
        rclpy.spin_until_future_complete(node, arm_future, timeout_sec=10.0)
        arm_response = arm_future.result()
        print(f"arm: armed={arm_response.armed} message={arm_response.message}")
        if not arm_response.armed:
            return 1

        lease_request = AcquireLease.Request()
        lease_request.holder = "m3-e2e"
        lease_request.scope = "arm"
        lease_request.mode = "exclusive"
        lease_request.priority = 40
        lease_request.ttl_ms = 300000
        lease_request.deadman_required = False
        lease_request.contract = contract
        lease_future = lease_client.call_async(lease_request)
        rclpy.spin_until_future_complete(node, lease_future, timeout_sec=10.0)
        lease_response = lease_future.result()
        print(
            "lease: granted={} id={} reason={} message={}".format(
                lease_response.granted,
                lease_response.lease.lease_id,
                lease_response.reason_code,
                lease_response.message,
            )
        )
        return 0 if lease_response.granted else 1
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
