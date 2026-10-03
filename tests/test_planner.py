from __future__ import annotations

import math

import numpy as np
import pytest
from arena_planners.sdk import Step

import planner


@pytest.fixture(scope="module")
def omnivla() -> planner.OmniVlaEdge:
    if not planner._WEIGHTS.is_file():
        pytest.skip(f"weights missing at {planner._WEIGHTS}, run `arena feature planners add omnivla-edge`")
    return planner.OmniVlaEdge({"device": "cpu"})


def test_goal_in_robot_frame_rotates_by_heading():
    robot = np.array([1.0, 1.0, math.pi / 2])
    goal = planner.goal_in_robot_frame(robot, {"x": 1.0, "y": 3.0, "theta": math.pi / 2})
    np.testing.assert_allclose(goal, [20.0, 0.0, 1.0, 0.0], atol=1e-5)


def test_goal_in_robot_frame_left_is_positive_y():
    robot = np.array([0.0, 0.0, 0.0])
    goal = planner.goal_in_robot_frame(robot, {"x": 0.0, "y": 2.0, "theta": math.pi / 2})
    np.testing.assert_allclose(goal, [0.0, 20.0, 0.0, 1.0], atol=1e-5)


def test_goal_in_robot_frame_clips_to_30m():
    robot = np.array([0.0, 0.0, 0.0])
    goal = planner.goal_in_robot_frame(robot, {"x": 60.0, "y": 0.0, "theta": 0.0})
    assert goal[0] == pytest.approx(300.0)


def test_waypoint_straight_ahead_caps_linear():
    assert planner.waypoint_to_velocity(np.array([3.0, 0.0, 1.0, 0.0]), 0.3, 0.3) == pytest.approx([0.3, 0.0])


def test_waypoint_turn_keeps_radius_when_capping_angular():
    v, w = planner.waypoint_to_velocity(np.array([1.0, 0.5, 1.0, 0.0]), 0.3, 0.3)
    assert w == pytest.approx(0.3)
    assert v / w == pytest.approx(0.3)


def test_pose_goal_steers_toward_goal(omnivla: planner.OmniVlaEdge):
    image = np.random.default_rng(0).integers(0, 256, (224, 224, 3), dtype=np.uint8)
    robot = np.array([2.0, -1.0, math.pi / 2], dtype=np.float32)
    omegas = {}
    for side, goal_x in (("left", -3.0), ("right", 7.0)):
        omnivla.reset({"goal_pose": {"x": goal_x, "y": -1.0, "theta": 0.0}, "instruction": ""})
        for _ in range(planner._CONTEXT_SIZE + 1):
            v, omegas[side] = omnivla.step({"camera": image, "robot_pose": robot})
        assert v > 0.0
    assert omegas["left"] > 0.0
    assert omegas["right"] < 0.0


def test_no_goal_stands_still(omnivla: planner.OmniVlaEdge):
    omnivla.reset(None)
    image = np.zeros((224, 224, 3), dtype=np.uint8)
    assert omnivla.step({"camera": image, "robot_pose": np.zeros(3)}) == [0.0, 0.0]


@pytest.mark.parametrize(
    ("state", "mode_id"),
    [
        ({"goal_pose": {"x": 1.0, "y": 0.0, "theta": 0.0}}, 4),
        ({"goal_pose": {"x": 1.0, "y": 0.0, "theta": 0.0}, "instruction": ""}, 4),
        ({"instruction": "go to the door"}, 7),
        ({"goal_pose": {"x": 1.0, "y": 0.0, "theta": 0.0}, "instruction": "go to the door"}, 8),
        (None, None),
    ],
)
def test_mode_follows_revealed_inputs(omnivla: planner.OmniVlaEdge, state: dict | None, mode_id: int | None):
    omnivla.reset(state)
    assert omnivla.mode_id() == mode_id


def test_instruction_only_drives_without_robot_pose(omnivla: planner.OmniVlaEdge):
    image = np.random.default_rng(1).integers(0, 256, (224, 224, 3), dtype=np.uint8)
    omnivla.reset({"instruction": "go to the door"})
    v, w = omnivla.step({"camera": image, "robot_pose": None})
    assert math.isfinite(v) and math.isfinite(w)
    assert (v, w) != (0.0, 0.0)


def _steps_toward(omnivla: planner.OmniVlaEdge, goal_x: float, signal: str) -> list:
    image = np.random.default_rng(0).integers(0, 256, (224, 224, 3), dtype=np.uint8)
    omnivla.reset({"goal_pose": {"x": goal_x, "y": 0.0, "theta": 0.0}, "signal": signal})
    return [omnivla.step({"camera": image, "robot_pose": np.zeros(3)}) for _ in range(planner._CONTEXT_SIZE + 1)]


@pytest.mark.parametrize(
    ("signal", "goal_x", "arrives"), [("arrived", 0.2, True), ("arrived", 4.0, False), ("", 0.2, False)]
)
def test_arrived_signaled_only_when_asked_and_near(
    omnivla: planner.OmniVlaEdge, signal: str, goal_x: float, arrives: bool
):
    results = _steps_toward(omnivla, goal_x, signal)
    signaled = [isinstance(r, Step) and r.signal == "arrived" for r in results]
    assert any(signaled) is arrives
    if arrives:
        assert signaled.index(True) >= omnivla.arrive_ticks - 1
