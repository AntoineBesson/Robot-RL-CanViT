r"""CanViT-canvas observation pipeline for FetchReach PPO (Steps 5 + 6).

Replaces Step 1's privileged state-dict observation with a compact encoding of
CanViT's multi-glimpse content-aware canvas, so PPO's policy learns from VISION
(plus a privileged-state GLIMPSE heuristic) instead of the raw simulator state.

Per env step:
  1. render the RGB frame (Step 2 camera; goal marker synced -> visible),
  2. ask a `GlimpseSource` where to look (milestone a: project the privileged
     gripper position; milestone b later: a learned predictor),
  3. build Step 4b's content-aware viewpoints and accumulate them into one canvas
     via Step 4's `accumulate_canvas` (frozen CanViT, no gradients),
  4. reduce that canvas to the policy observation.

Reward/termination are UNCHANGED: they still come from the env's true
gripper/goal distance (the policy just no longer *observes* the state).

=== MILESTONE (a) vs (b) — the one seam ==========================================
Glimpse locations come from PRIVILEGED SIMULATOR STATE (gripper xyz), via
`PrivilegedGripperSource`. Milestone (b) — a LEARNED glimpse predictor — is the
NEXT step, NOT built here. Swapping (a)->(b) means passing a different
`GlimpseSource`; nothing else changes.
=================================================================================

=== Step 6 knobs (diagnostics: is the state->vision gap closeable?) =============
Configured via `CanvasObsConfig`, all CLI-exposed in train_vision.py:
  * proj_type  "random" -> fixed seeded Gaussian projection 1024->K in the env
               (compact [K,32,32] obs). "learned" -> NO projection here; the full
               [1024,32,32] canvas is the obs and a TRAINABLE 1x1 conv in the
               policy does 1024->K (CanViT still frozen). Exp 2.
  * proj_dim   K, the channel-reduction size. Exp 3 sweeps it.
  * obs_norm   "perobs" -> per-observation standardize in the env (Step 5 default).
               "vecnorm" -> raw canvas here, running-stats VecNormalize normalizes
               it (like Step 1's state obs). "none" -> raw, no normalization. Exp 4.

Batched encoding: the expensive part is the live 9-glimpse CanViT encode. A
`BatchedCanvasVecEnv` renders all n_envs and encodes them in ONE batched CanViT
forward (a real ~1.4-2x speedup on this GPU), which is why Step 6 runs use
n_envs=4. This is infra only -- it does not change the observation.
=================================================================================
"""

import os

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")  # Windows cache w/o Dev Mode

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import gymnasium as gym
import numpy as np
import torch

from fetch_camera import DEFAULT_CAMERA_CONFIG, CameraConfig, FixedCameraRenderer, make_recording_env
from load_canvit import CANVAS_GRID, frames_to_scene, load_frozen_canvit
from multiglimpse_canvit import accumulate_canvas
from content_aware_canvit import content_aware_viewpoints
from glimpse_salience import GripperProjector


@dataclass(frozen=True)
class CanvasObsConfig:
    """Everything that defines the canvas->observation bridge (all CLI-tunable)."""

    total: int = 9              # glimpses per frame (matches Step 4/4b)
    coverage: int = 4           # coarse coverage glimpses (perfect square)
    focus_scale: float = 0.18   # zoom of the gripper-focus glimpses
    proj_dim: int = 32          # K: channel-reduction size (random or learned)
    proj_type: str = "random"   # "random" (fixed, in-env) | "learned" (1x1 conv in policy)
    obs_norm: str = "perobs"    # "perobs" | "vecnorm" | "none"
    obs_clip: float = 10.0      # clip standardized obs to [-clip, clip]
    max_steps: int = 50         # RL TimeLimit (FetchReach-v4 default)
    seed: int = 0               # seeds the FIXED random projection
    camera: CameraConfig = DEFAULT_CAMERA_CONFIG

    @property
    def obs_channels(self) -> int:
        # "learned" keeps the full canvas as the obs (projection deferred to the
        # policy so its gradients can train it); "random" projects here.
        return 1024 if self.proj_type == "learned" else self.proj_dim


# --- The glimpse-location seam (milestone a -> b) -----------------------------
class GlimpseSource(Protocol):
    """Maps a step's true dict-obs to a glimpse center (row,col) in [-1,1].

    Milestone (a): PrivilegedGripperSource. Milestone (b): a learned predictor
    with the same signature -- nothing else changes."""

    def __call__(self, dict_obs: dict, env: gym.Env) -> np.ndarray: ...


class PrivilegedGripperSource:
    """Milestone (a): glimpse center = privileged gripper xyz projected into the
    frame (Step 4b heuristic, reused via GripperProjector)."""

    def __init__(self, projector: GripperProjector):
        self.projector = projector

    def __call__(self, dict_obs: dict, env: gym.Env) -> np.ndarray:
        return self.projector.project_norm(dict_obs["achieved_goal"])


# --- Frozen CanViT canvas -> compact observation ------------------------------
class CanvasEncoder:
    """Frozen CanViT -> observation tensor, shareable across envs. Owns ONE
    shared offscreen renderer (single GL context; multiple GL contexts hang on
    Windows/WGL -- see README Step 5)."""

    def __init__(self, device: torch.device, cfg: CanvasObsConfig):
        self.device = device
        self.cfg = cfg
        self.model = load_frozen_canvit(device)  # frozen, eval, no grad
        if cfg.proj_type == "random":
            # Fixed seeded Gaussian random projection 1024 -> K (Johnson-Lindenstrauss).
            gen = torch.Generator(device="cpu").manual_seed(cfg.seed)
            proj = torch.randn(self.model.canvas_dim, cfg.proj_dim, generator=gen)
            self.proj = (proj / (cfg.proj_dim ** 0.5)).to(device)
        elif cfg.proj_type == "learned":
            self.proj = None  # deferred to a trainable 1x1 conv in the policy
        else:
            raise ValueError(f"proj_type must be 'random' or 'learned', got {cfg.proj_type!r}")
        self._renderer = None

    @property
    def obs_shape(self) -> tuple[int, int, int]:
        return (self.cfg.obs_channels, CANVAS_GRID, CANVAS_GRID)

    def render(self, env: gym.Env) -> np.ndarray:
        """Render `env`'s state through the shared renderer (goal marker synced).
        Lazily built on the first env and reused for all -- one GL context."""
        if self._renderer is None:
            self._renderer = FixedCameraRenderer(env, self.cfg.camera)
        return self._renderer.render(env)

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    @torch.inference_mode()
    def encode_batch(self, frames: np.ndarray, centers: np.ndarray) -> np.ndarray:
        """(n,H,W,3) uint8 frames + (n,2) glimpse centers -> (n,C,32,32) float32.

        ONE batched CanViT forward over all n envs (the Step-6 speedup). C is K
        for random projection, or 1024 (the full canvas) for learned projection.
        """
        cfg = self.cfg
        frames = np.asarray(frames)
        centers = np.asarray(centers, dtype=np.float32)
        if frames.ndim == 3:
            frames, centers = frames[None], centers[None]
        n = frames.shape[0]
        vps, _, _ = content_aware_viewpoints(
            centers, self.device, total=cfg.total, coverage=cfg.coverage,
            focus_scale=cfg.focus_scale)
        scene = frames_to_scene(frames, self.device)                 # [n,3,512,512]
        final_state, _ = accumulate_canvas(self.model, scene, vps, start_state=None)
        spatial = self.model.get_spatial(final_state.canvas)         # [n,1024,1024]
        if self.proj is not None:                                    # random -> [n,1024,K]
            feat = spatial @ self.proj
        else:                                                        # learned -> full canvas
            feat = spatial
        C = feat.shape[-1]
        grid = feat.reshape(n, CANVAS_GRID, CANVAS_GRID, C).permute(0, 3, 1, 2)  # [n,C,32,32]
        if cfg.obs_norm == "perobs":
            m = grid.mean(dim=(1, 2, 3), keepdim=True)
            s = grid.std(dim=(1, 2, 3), keepdim=True)
            grid = ((grid - m) / (s + 1e-6)).clamp(-cfg.obs_clip, cfg.obs_clip)
        # "vecnorm"/"none" leave raw canvas values; VecNormalize (or nothing)
        # handles scaling downstream.
        return grid.detach().float().cpu().numpy()


# --- Per-env: render frame + pick glimpse center (cheap; NO CanViT here) ------
class FrameGlimpseWrapper(gym.Wrapper):
    """Turn FetchReach's dict obs into a {frame, center} dict: render the RGB
    frame (shared renderer, marker synced) and apply the GlimpseSource (the
    milestone a/b seam). The expensive CanViT encode is deferred to the batched
    VecEnv wrapper. Doing the render HERE (per env, before DummyVecEnv auto-
    resets) is what lets `terminal_observation` carry the terminal frame."""

    def __init__(self, env: gym.Env, encoder: CanvasEncoder, glimpse_source: GlimpseSource):
        super().__init__(env)
        self.encoder = encoder
        self.glimpse_source = glimpse_source
        self.observation_space = gym.spaces.Dict({
            "frame": gym.spaces.Box(0, 255, (encoder.cfg.camera.height,
                                             encoder.cfg.camera.width, 3), np.uint8),
            "center": gym.spaces.Box(-1.0, 1.0, (2,), np.float32),
        })

    def _obs(self, dict_obs: dict) -> dict:
        frame = self.encoder.render(self.env)                 # shared renderer; marker synced
        center = self.glimpse_source(dict_obs, self.env)      # <-- milestone (a)/(b) seam
        return {"frame": frame, "center": np.asarray(center, np.float32)}

    def reset(self, **kwargs):
        dict_obs, info = self.env.reset(**kwargs)
        return self._obs(dict_obs), info

    def step(self, action):
        dict_obs, reward, terminated, truncated, info = self.env.step(action)
        return self._obs(dict_obs), reward, terminated, truncated, info


# --- Batched vec-env: encode ALL sub-envs' frames in one CanViT forward --------
from stable_baselines3.common.vec_env import VecEnvWrapper  # noqa: E402


class BatchedCanvasVecEnv(VecEnvWrapper):
    """Encode every sub-env's {frame, center} obs into the CanViT canvas in a
    SINGLE batched forward (the Step-6 speedup). Also encodes the per-env
    `terminal_observation` frames so SB3's timeout value-bootstrap gets a real
    canvas, not the intermediate dict."""

    def __init__(self, venv, encoder: CanvasEncoder):
        super().__init__(venv)
        self.encoder = encoder
        bound = np.inf if encoder.cfg.obs_norm != "perobs" else encoder.cfg.obs_clip
        self.observation_space = gym.spaces.Box(
            low=-bound, high=bound, shape=encoder.obs_shape, dtype=np.float32)

    def reset(self):
        d = self.venv.reset()
        return self.encoder.encode_batch(d["frame"], d["center"])

    def step_wait(self):
        d, rewards, dones, infos = self.venv.step_wait()
        canvas = self.encoder.encode_batch(d["frame"], d["center"])
        # Re-encode terminal observations (each a {frame, center} dict) so the
        # bootstrap value is computed on the true terminal canvas.
        tf, tc, ti = [], [], []
        for i, (done, info) in enumerate(zip(dones, infos)):
            if done and "terminal_observation" in info:
                t = info["terminal_observation"]
                tf.append(t["frame"]); tc.append(t["center"]); ti.append(i)
        if ti:
            tcanvas = self.encoder.encode_batch(np.stack(tf), np.stack(tc))
            for j, i in enumerate(ti):
                infos[i]["terminal_observation"] = tcanvas[j]
        return canvas, rewards, dones, infos

    def close(self):
        self.encoder.close()
        return self.venv.close()


# --- Vec-env factory (SB3) ----------------------------------------------------
def build_vision_env(env_id: str, n_envs: int, seed: int, log_dir: Path,
                     encoder: CanvasEncoder, glimpse_source: GlimpseSource,
                     *, training: bool = True):
    """VecNormalize'd batched CanViT-observation FetchReach envs (Step 1's
    build_train_env() parallel). obs are standardized in-env unless
    obs_norm=='vecnorm', in which case VecNormalize normalizes them with running
    stats (like Step 1's state obs)."""
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    cfg = encoder.cfg
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    def make_one(rank: int):
        def _init():
            env = make_recording_env(env_id, max_steps=cfg.max_steps)
            env = FrameGlimpseWrapper(env, encoder, glimpse_source)
            env = Monitor(env, filename=str(log_dir / f"vision_{rank}"),
                          info_keywords=("is_success",))
            env.reset(seed=seed + rank)
            return env
        return _init

    raw = DummyVecEnv([make_one(i) for i in range(n_envs)])
    venv = BatchedCanvasVecEnv(raw, encoder)
    norm_obs = cfg.obs_norm == "vecnorm"
    return VecNormalize(venv, training=training, norm_obs=norm_obs,
                        norm_reward=training, clip_obs=cfg.obs_clip)


def make_encoder_and_source(cfg: CanvasObsConfig, device: torch.device | None = None,
                            *, source: str = "privileged", gaze_checkpoint: str | None = None
                            ) -> tuple[CanvasEncoder, GlimpseSource]:
    """Build the shared frozen encoder + a GlimpseSource.

    `source` IS the milestone (a)->(b) seam (the one selectable line):
      * "privileged" (default) -- milestone (a): PrivilegedGripperSource, glimpse
        center = the recorded gripper xyz projected into the frame (Step 4b).
      * "learned"              -- milestone (b): LearnedGazeSource (Step 7), glimpse
        center predicted from PIXELS by the trained gaze head at `gaze_checkpoint`,
        with NO privileged state at inference.

    The default reproduces milestone-(a) behavior byte-for-byte, so existing
    callers (train_vision.py) are unaffected; both sources stay available for
    head-to-head comparison.
    """
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = CanvasEncoder(device, cfg)
    if source == "privileged":
        projector = GripperProjector.from_camera(cfg.camera)  # milestone (a) only
        return encoder, PrivilegedGripperSource(projector)
    if source == "learned":
        if not gaze_checkpoint:
            raise ValueError("source='learned' needs gaze_checkpoint=<path to Step 7 gaze_head_best.pt>")
        from gaze_predictor import LearnedGazeSource  # lazy: no import cost/cycle on the default path
        return encoder, LearnedGazeSource(encoder, gaze_checkpoint, device)
    raise ValueError(f"unknown source {source!r} (expected 'privileged' or 'learned')")
