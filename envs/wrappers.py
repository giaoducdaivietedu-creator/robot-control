# envs/wrappers.py
# New (safe to add; this file name doesn't collide with rl.envs.wrappers)
from __future__ import annotations
from typing import Any
import numpy as np

class ActionSmoothingWrapper:
    """
    Wraps an env and replaces the action passed to step() with a smoothed version
    produced by `smoother(a_raw)`. PPO should still sample & store the RAW action
    and its log-prob upstream; this wrapper only alters what the env receives.
    """
    def __init__(self, env, smoother):
        self.env = env
        self.smoother = smoother

    # --- Gym-like API passthroughs ---
    @property
    def action_space(self):
        return getattr(self.env, "action_space")

    @property
    def observation_space(self):
        return getattr(self.env, "observation_space")

    def reset(self, *args, **kwargs):
        # reset smoother’s ring buffer each episode
        if hasattr(self.smoother, "reset"):
            self.smoother.reset()
        return self.env.reset(*args, **kwargs)

    def step(self, a_raw):
        # Accept torch.Tensor or list; convert to 1D np array
        if hasattr(a_raw, "detach"):
            a_raw = a_raw.detach().cpu().numpy()
        a_raw = np.asarray(a_raw, dtype=np.float64).reshape(-1)

        # Smooth & clip to env bounds (defensive)
        a_env = self.smoother(a_raw)
        if hasattr(self.env, "action_space") and hasattr(self.env.action_space, "high"):
            low, high = self.env.action_space.low, self.env.action_space.high
            a_env = np.clip(a_env, low, high)

        return self.env.step(a_env)

    def render(self, *args, **kwargs):
        return self.env.render(*args, **kwargs)

    def close(self):
        return self.env.close()

    # Proxy everything else (robot, unwrapped, etc.)
    def __getattr__(self, name: str) -> Any:
        return getattr(self.env, name)
