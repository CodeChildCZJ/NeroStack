"""doctor 判定逻辑 (11-19 当天真实出现过的几种 CAN 状态)。"""
from realstack.apps.doctor import classify_can, pick_leader_by_j7


def test_classify_can_states_seen_on_11_19():
    ok = {"0": {"follower": 0, "leader": 1225, "other": 244}, "1": {"follower": 936, "leader": 0, "other": 1304}}
    assert classify_can(0, ok)[0] == "ok"
    stuck = {"0": {"follower": 924, "leader": 0, "other": 1340}, "1": {"follower": 980, "leader": 0, "other": 1352}}
    assert classify_can(0, stuck)[0] == "leader_stuck_controlled"
    silent = {"0": {"follower": 0, "leader": 0, "other": 0}, "1": {"follower": 0, "leader": 0, "other": 0}}
    assert classify_can(0, silent)[0] == "no_frames"
    assert classify_can(3221226356, None)[0] == "adapter_bad"
    assert classify_can(None, None)[0] == "timeout"


def test_pick_leader_by_j7_limit():
    assert pick_leader_by_j7({"0": 90.0, "1": 98.0}) == "0"
    assert pick_leader_by_j7({"0": 98.0, "1": 90.0}) == "1"
    assert pick_leader_by_j7({"0": 98.0, "1": 98.0}) is None
    assert pick_leader_by_j7({"0": None, "1": 90.0}) is None
