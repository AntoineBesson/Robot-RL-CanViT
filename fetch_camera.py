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
        # Resolve the goal-marker site ("target0" in Fetch models) so render()
        # can verify it and callers can read where the marker is actually drawn.
        # -1 (not found) for non-Fetch envs -> marker sync/readback is skipped.
        self._goal_site_id = mujoco.mj_name2id(
            unwrapped.model, mujoco.mjtObj.mjOBJ_SITE, "target0")

    def render(self, env=None) -> np.ndarray:
        """Return (H, W, 3) uint8 RGB of the CURRENT sim state.

        Applies the env's own pre-render visualization callback FIRST. In
        gymnasium-robotics the goal marker (site "target0") is moved to the
        episode's sampled goal only inside `_render_callback`, which the base
        env calls solely from its own `render()` (render_mode="human"). This
        offscreen path bypasses that machinery, so without invoking the callback
        the marker stays frozen at its default XML position instead of the real
        goal. Calling it here (not reimplementing the site math) keeps the
        rendered marker faithful. See README Step 2 goal-marker-sync fix.

        `env` overrides which env's MjData is drawn (defaults to the env this
        renderer was built on). Because the marker's drawn position lives in
        `data.site_xpos` (not the model), ONE renderer can faithfully draw ANY
        env sharing this model's structure -- letting several envs share a single
        GL context and sidestep Windows' multi-context "make current" failures.
        """
        target = env if env is not None else self._env
        self._sync_env_visuals(target)
        self.renderer.update_scene(target.unwrapped.data, camera=self.camera)
        return self.renderer.render()

    def _sync_env_visuals(self, env=None) -> None:
        """Run the env's `_render_callback` (goal-marker repositioning + a
        MuJoCo `mj_forward`) if present, so derived state matches what we draw."""
        target = env if env is not None else self._env
        callback = getattr(target.unwrapped, "_render_callback", None)
        if callable(callback):
            callback()

    def goal_marker_pos(self, env=None) -> np.ndarray | None:
        """World-frame xyz of the rendered goal marker (site "target0"), i.e.
        exactly where the red dot is drawn, or None if this env has no such
        marker. Reflects the last `render()`/`_sync_env_visuals()`; read it
        right after `render()` to compare against the episode's true goal."""
        if self._goal_site_id < 0:
            return None
        target = env if env is not None else self._env
        return target.unwrapped.data.site_xpos[self._goal_site_id].copy()

    def close(self) -> None:
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None

    def meta(self) -> dict:
        return asdict(self.config)
