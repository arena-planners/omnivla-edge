# omnivla-edge

[OmniVLA-edge](https://omnivla-nav.github.io/) (Hirose et al., ICRA 2026) behind the arena_planners bridge. It drives
from the front camera toward a goal given as a 2D pose, a language instruction, or both, and returns `[v, omega]` at
3 Hz, the rate the model was trained at.

```sh
arena feature planners add omnivla-edge
arena launch sim:=gazebo robot:=turtlebot robot.planner:=omnivla-edge robot.mobile.goal:=instruction
```

`robot.planner:=omnivla-edge` selects `robot.mobile:=vla`. The robot needs an `image` sensor in `model_params.yaml`, the
camera frame is resized to 224x224 on the bridge side.

## Goal inputs

`robot.mobile.goal` picks what the planner is told, the model's goal mask follows from it.

| `robot.mobile.goal` | Model input |
|---|---|
| `pose+instruction` (default) | pose and instruction, pose only for goals without an instruction |
| `pose` | pose only |
| `instruction` | instruction only, the goal pose never reaches the planner |

`robot.mobile.instruction:=<text>` stands in for goals that carry none.

For a goto phase with `signal: arrived`, the goal ends only when the planner signals arrival, as in VLN benchmarks. The
planner stops and signals once the model's distance head reads below `arrive_distance` for `arrive_ticks` consecutive
ticks, and otherwise keeps driving. Offline, with a pose goal, that head tracks the goal distance (about 2 to 3 at 0.2 m, 10 to 12 at 1 m, saturating near 20 past 2 m).
With the instruction alone it has not been validated.

## Config

Set in `planner.yaml > config`, override per launch with `robot.mobile.config.<key>:=<value>`.

| Key | Default | Effect |
|---|---|---|
| `device` | `auto` | Torch device, `auto` picks CUDA when available. |
| `arrive_distance` | `3.0` | Distance-head reading below which the planner counts itself arrived. |
| `arrive_ticks` | `2` | Consecutive ticks below `arrive_distance` before signaling `arrived`. |
| `max_linear`, `max_angular` | `0.3`, `0.3` | Velocity caps of upstream's controller, applied before the robot's own limits. |

Instructions come from the scenario, per goto phase:

```yaml
robots:
  - start: [1.0, 1.0, 0.0]
    phases:
      - goto: [8.0, 8.0, 0.0]
        instruction: go to the red chair by the window
```

The goal pose always decides success, so `robot.mobile.goal:=instruction` runs score how well the instruction alone
leads to it.

## Notes

- The text encoder is OpenAI CLIP ViT-B/32, declared in `weights.yaml` and fetched into `model/clip/` with the checkpoint (about 350 MB).
- One step costs 120 to 220 ms on CPU (6-frame context, measured offline on a desktop CPU).
