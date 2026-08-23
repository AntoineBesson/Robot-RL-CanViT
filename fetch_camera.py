r"""Shared camera + env factory for the step-2 data-collection pipeline.

Deliberately separate from train_baseline.py / evaluate.py (the RL loop);
this module serves the recording pipeline that will feed a future
V-JEPA-2-AC-style world-model training phase.

Rendering uses mujoco.Renderer (offscreen, bundled with the mujoco wheel --
no new dependency, no WSL/Docker) bound to the live env's MjData, with an
explicitly configured fixed MjvCamera so the view is deterministic and
tunable via CameraConfig below.
"""

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class CameraConfig:
    """Fixed extrinsics/intrinsics for the recording camera.

    Framed (empirically) so both the Fetch gripper's whole random-walk
    workspace and the goal-sampling region stay visible.
    """

    name: str
    lookat: tuple[float, float, float]
    distance: float
    azimuth: float
    elevation: float
    width: int = 224
    height: int = 224


# Tuned against outputs/render_test/*.png -- adjust freely.
DEFAULT_CAMERA_CONFIG = CameraConfig(
    name="fixed_threequarter",
    lookat=(1.38, 0.78, 0.58),
    distance=1.35,
    azimuth=-115.0,
    elevation=-25.0,
    width=224,
    height=224,
)


def make_recording_env(
    env_id: str = "FetchReach-v4",
    *,
    max_steps: int = 200,
):
    """Create a bare FetchReach env for data collection (no wrappers).

    max_steps overrides the RL TimeLimit (registry default 50 control steps =
    2 s) because world-model data wants longer temporal context per rollout;
    the RL training pipeline is untouched.
    """
    import gymnasium as gym
    import gymnasium_robotics  # noqa: F401 -- registers Fetch envs

    return gym.make(env_id, max_episode_steps=max_steps)


def control_timestep(env) -> float:
    """Control-period seconds (physics dt * n_substeps). FetchReach: 0.04 s."""
    return float(env.unwrapped.dt)


class FixedCameraRenderer:
    """Offscreen RGB renderer with a fixed, explicitly configured camera.

    Owns its own mujoco.Renderer (its own GL context) reading directly from
    the env's current simulation state, independent of gymnasium's
    render_mode machinery.
    """

    def __init__(self, env, config: CameraConfig | None = None):
        import mujoco

        self.config = config or DEFAULT_CAMERA_CONFIG
        self._env = env
        unwrapped = env.unwrapped
        self.renderer = mujoco.Renderer(unwrapped.model, self.config.height, self.config.width)
        self.camera = mujoco.MjvCamera()
        self.camera.lookat[:] = np.asarray(self.config.lookat, dtype=float)
        self.camera.distance = float(self.config.distance)
        self.camera.azimuth = float(self.config.azimuth)
        self.camera.elevation = float(self.config.elevation)

    def render(self) -> np.ndarray:
        """Return (H, W, 3) uint8 RGB of the CURRENT sim state."""
        self.renderer.update_scene(self._env.unwrapped.data, camera=self.camera)
        return self.renderer.render()

    def close(self) -> None:
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None

    def meta(self) -> dict:
        return asdict(self.config)
