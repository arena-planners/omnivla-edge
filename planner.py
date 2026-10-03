"""OmniVLA-edge wrapper for the arena_planners bridge."""

from __future__ import annotations

import collections
import logging
import math
import pathlib

import clip
import numpy as np
import torch
from arena_planners.sdk import Step, load_manifest, main_loop
from PIL import Image

from model_omnivla_edge import OmniVLA_edge

_DIR = pathlib.Path(__file__).parent
_WEIGHTS = _DIR / "model" / "omnivla-edge.pth"
_CLIP_DIR = _DIR / "model" / "clip"

_CONTEXT_SIZE = 5
_IMG_SIZE = (96, 96)
_IMG_SIZE_CLIP = (224, 224)
_WAYPOINT_SPACING = 0.1  # meters per model unit, both for the goal input and the waypoint output
_GOAL_CLIP_M = 30.0
_WAYPOINT_INDEX = 4
_DT = 1.0 / 3.0
_NO_INSTRUCTION = "xxxx"  # upstream's placeholder prompt when language is masked out

_MODE_IDS: dict[tuple[bool, bool], int] = {(True, False): 4, (False, True): 7, (True, True): 8}  # (pose, language)

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

_log = logging.getLogger("omnivla-edge")


def _to_tensor(img: Image.Image | np.ndarray) -> torch.Tensor:
    arr = (np.asarray(img, dtype=np.float32) / 255.0 - _IMAGENET_MEAN) / _IMAGENET_STD
    return torch.from_numpy(arr.transpose(2, 0, 1).copy()).unsqueeze(0)


def clip_angle(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


def goal_in_robot_frame(robot: np.ndarray, goal: dict) -> np.ndarray:
    """Model goal input `[fwd, left, cos dyaw, sin dyaw]`, positions in waypoint units, clipped to 30 m."""
    rx, ry, rtheta = (float(v) for v in robot[:3])
    dx, dy = goal["x"] - rx, goal["y"] - ry
    fwd = dx * math.cos(rtheta) + dy * math.sin(rtheta)
    left = -dx * math.sin(rtheta) + dy * math.cos(rtheta)
    radius = math.hypot(fwd, left)
    if radius > _GOAL_CLIP_M:
        fwd, left = fwd * _GOAL_CLIP_M / radius, left * _GOAL_CLIP_M / radius
    dyaw = goal["theta"] - rtheta
    scaled = (fwd / _WAYPOINT_SPACING, left / _WAYPOINT_SPACING, math.cos(dyaw), math.sin(dyaw))
    return np.array(scaled, dtype=np.float32)


def waypoint_to_velocity(waypoint: np.ndarray, max_linear: float, max_angular: float) -> list[float]:
    """Upstream's controller: steer at one waypoint, then cap (v, omega) preserving the turn radius."""
    dx, dy = float(waypoint[0]) * _WAYPOINT_SPACING, float(waypoint[1]) * _WAYPOINT_SPACING
    hx, hy = float(waypoint[2]), float(waypoint[3])
    eps = 1e-8
    if abs(dx) < eps and abs(dy) < eps:
        v, w = 0.0, clip_angle(math.atan2(hy, hx)) / _DT
    elif abs(dx) < eps:
        v, w = 0.0, math.copysign(math.pi / (2 * _DT), dy)
    else:
        v, w = dx / _DT, math.atan(dy / dx) / _DT
    v = float(np.clip(v, 0.0, 0.5))
    w = float(np.clip(w, -1.0, 1.0))

    if abs(v) <= max_linear:
        if abs(w) <= max_angular:
            return [v, w]
        radius = v / w
        return [max_angular * math.copysign(1.0, v) * abs(radius), max_angular * math.copysign(1.0, w)]
    if abs(w) <= 0.001:
        return [max_linear * math.copysign(1.0, v), 0.0]
    radius = v / w
    if abs(radius) >= max_linear / max_angular:
        return [max_linear * math.copysign(1.0, v), max_linear * math.copysign(1.0, w) / abs(radius)]
    return [max_angular * math.copysign(1.0, v) * abs(radius), max_angular * math.copysign(1.0, w)]


class OmniVlaEdge:
    def __init__(self, config: dict) -> None:
        self.arrive_distance = float(config.get("arrive_distance", 3.0))
        self.arrive_ticks = int(config.get("arrive_ticks", 2))
        self.max_linear = float(config.get("max_linear", 0.3))
        self.max_angular = float(config.get("max_angular", 0.3))
        device = str(config.get("device", "auto"))
        self.device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device)

        self.model = OmniVLA_edge(
            context_size=_CONTEXT_SIZE,
            len_traj_pred=8,
            learn_angle=True,
            obs_encoder="efficientnet-b0",
            obs_encoding_size=1024,
            late_fusion=False,
            mha_num_attention_heads=4,
            mha_num_attention_layers=4,
            mha_ff_dim_factor=4,
        )
        self.model.load_state_dict(torch.load(_WEIGHTS, map_location=self.device), strict=True)
        self.model.to(self.device).eval()
        self.text_encoder, _ = clip.load("ViT-B/32", device=self.device, download_root=str(_CLIP_DIR))
        self.text_encoder.to(torch.float32).eval()
        _log.warning("omnivla-edge: loaded on %s", self.device)

        black = np.zeros((*_IMG_SIZE, 3), dtype=np.uint8)
        self._blank = _to_tensor(black).to(self.device)
        self._text_cache: dict[str, torch.Tensor] = {}
        self._context: collections.deque[Image.Image] = collections.deque(maxlen=_CONTEXT_SIZE + 1)
        self.goal: dict | None = None
        self.instruction = ""
        self.signal = ""
        self._near_ticks = 0

    def reset(self, initial_state: dict | None) -> None:
        self._context.clear()
        self._near_ticks = 0
        state = initial_state or {}
        self.goal = state.get("goal_pose")
        self.instruction = str(state.get("instruction", ""))
        self.signal = str(state.get("signal", ""))

    def mode_id(self) -> int | None:
        """Model goal-mask id for the inputs this goal revealed, None when it revealed neither."""
        return _MODE_IDS.get((self.goal is not None, bool(self.instruction)))

    def _text_features(self, text: str) -> torch.Tensor:
        if text not in self._text_cache:
            tokens = clip.tokenize(text, truncate=True).to(self.device)
            self._text_cache[text] = self.text_encoder.encode_text(tokens).float()
        return self._text_cache[text]

    @torch.inference_mode()
    def waypoints(self, image: np.ndarray, robot_pose: np.ndarray | None) -> tuple[np.ndarray, float]:
        """Trajectory `(8, 4)` of `[x, y, cos, sin]` (waypoint units, x forward, y left) and the distance head."""
        mode_id = self.mode_id()
        assert mode_id is not None
        frame = Image.fromarray(np.ascontiguousarray(image[..., :3]))
        self._context.append(frame.resize(_IMG_SIZE))
        context = list(self._context)
        context = [context[0]] * (_CONTEXT_SIZE + 1 - len(context)) + context
        obs = torch.cat([_to_tensor(img) for img in context], dim=1).to(self.device)
        current = obs[:, -3:]
        current_large = _to_tensor(frame.resize(_IMG_SIZE_CLIP)).to(self.device)
        map_images = torch.cat((self._blank, self._blank, current), dim=1)

        goal_pose = torch.zeros(1, 4, dtype=torch.float32, device=self.device)
        if self.goal is not None and robot_pose is not None:
            goal_pose[0] = torch.from_numpy(goal_in_robot_frame(robot_pose, self.goal))

        text = self._text_features(self.instruction or _NO_INSTRUCTION)
        mode = torch.tensor([mode_id], device=self.device)
        actions, distance, _mask = self.model(obs, goal_pose, map_images, self._blank, mode, text, current_large)
        return actions[0].float().cpu().numpy(), float(distance.reshape(-1)[0])

    def step(self, features: dict) -> list[float] | Step:
        image = features.get("camera")
        robot_pose = features.get("robot_pose")
        if self.mode_id() is None or image is None or np.asarray(image).ndim != 3:
            return [0.0, 0.0]
        if self.goal is not None and robot_pose is None:
            return [0.0, 0.0]
        waypoints, distance = self.waypoints(np.asarray(image), None if robot_pose is None else np.asarray(robot_pose))
        self._near_ticks = self._near_ticks + 1 if distance < self.arrive_distance else 0
        if self.signal == "arrived" and self._near_ticks >= self.arrive_ticks:
            return Step([0.0, 0.0], signal="arrived")
        return waypoint_to_velocity(waypoints[_WAYPOINT_INDEX], self.max_linear, self.max_angular)


_planner: OmniVlaEdge | None = None


def on_init(config: dict) -> None:
    global _planner
    _planner = OmniVlaEdge(config)


def on_reset(episode_id: str, initial_state: dict | None) -> None:
    assert _planner is not None
    _planner.reset(initial_state)


def step(features: dict) -> list[float] | Step:
    assert _planner is not None
    return _planner.step(features)


if __name__ == "__main__":
    logging.basicConfig()
    manifest = load_manifest(_DIR / "planner.yaml")
    main_loop(step, manifest=manifest, on_reset=on_reset, on_init=on_init)
