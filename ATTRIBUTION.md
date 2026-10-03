Model code adapted from NHirose/OmniVLA (commit 5182600, 2026-03-25).
Source: https://github.com/NHirose/OmniVLA
`model_omnivla_edge.py` is `inference/model_omnivla_edge.py` verbatim except `obs_img.get_device()` became
`obs_img.device`, upstream's index form is -1 on CPU and fails there. `planner.py` ports the preprocessing,
goal encoding and waypoint-to-velocity controller of `inference/run_omnivla_edge.py` and `inference/utils_policy.py`.
Weights: https://huggingface.co/NHirose/omnivla-edge
See LICENSE for upstream terms (MIT).
