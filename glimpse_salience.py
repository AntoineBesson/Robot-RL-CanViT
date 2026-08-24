r"""Step 4b: cheap, non-learned salience for content-aware glimpse placement.

Standalone module (NO CanViT) so the heuristic is inspectable on its own.

Chosen heuristic: STATE-INFORMED gripper projection. Each recorded frame stores
the gripper's 3D world position (`achieved_goals`, verified identical to the
`robot0:grip` site), and the recording camera is a fixed MuJoCo free camera
(fetch_camera.py). Projecting the known gripper position into the 2D frame gives
an exact, cheap, per-frame salience point centered on the end-effector — the
small, structurally complex thing whose canvas detail the blind 3x3 grid diluted.

Why this over the alternatives (all considered):
  - Motion frame-diff highlights the WHOLE arm (shoulder/elbow move most under
    random actions), not the gripper specifically, and needs a prior frame (a
    first-frame edge case). State projection has no cross-frame dependency.
  - Edge/colour saliency over-weights the big white block (strong edges/contrast)
    — the exact failure we are trying to fix.
  - The rendered red goal marker is the wrong cue anyway: we want detail on the
    GRIPPER (small, structurally complex), not the goal. (Historical note: this
    heuristic was built when the recorder also failed to render the marker at the
    real goal at all -- a bug since fixed in Step 2, see the README goal-marker
    sync correction. It never affected this module, which uses the gripper.) The
    gripper matches its site exactly and projects onto the end-effector to within
    a few px when in-frame.

The projection frame is extracted live from MuJoCo (the exact GL camera the
recorder used), so it stays correct if fetch_camera's CameraConfig is retuned —
no hardcoded matrix to go silently stale.
"""

from dataclasses import dataclass

import numpy as np

from fetch_camera import DEFAULT_CAMERA_CONFIG, CameraConfig


@dataclass
class GripperProjector:
    """World-xyz -> frame-pixel / normalized-[-1,1] projector for the fixed camera.

    Build with `GripperProjector.from_camera(config)`. Pixel convention: u right,
    v down, origin top-left. Normalized convention matches CanViT viewpoints:
    (row, col) in [-1,1], (0,0) = frame center, (-1,-1) = top-left (row = v axis).
    """

    pos: np.ndarray       # camera position (world)
    right: np.ndarray     # camera right axis (world)
    up: np.ndarray        # camera up axis (world)
    fwd: np.ndarray       # camera viewing direction (world)
    tan_top: float        # tan(vertical_fov / 2)
    width: int
    height: int

    @classmethod
    def from_camera(cls, config: CameraConfig | None = None) -> "GripperProjector":
        """Extract the exact GL camera frame MuJoCo uses for `config` (spins up the
        env once, ~a few seconds; the camera pose is state-independent)."""
        import mujoco  # noqa: F401
        from fetch_camera import FixedCameraRenderer, make_recording_env

        config = config or DEFAULT_CAMERA_CONFIG
        env = make_recording_env("FetchReach-v4", max_steps=10)
        try:
            env.reset(seed=0)
            renderer = FixedCameraRenderer(env, config)
            renderer.renderer.update_scene(env.unwrapped.data, camera=renderer.camera)
            gl0, gl1 = renderer.renderer.scene.camera[0], renderer.renderer.scene.camera[1]
            pos = (np.array(gl0.pos) + np.array(gl1.pos)) / 2.0
            fwd = np.array(gl0.forward, dtype=float)
            up_in = np.array(gl0.up, dtype=float)
            tan_top = float(gl0.frustum_top / gl0.frustum_near)
            renderer.close()
        finally:
            env.close()

        right = np.cross(fwd, up_in); right /= np.linalg.norm(right)
        up = np.cross(right, fwd); up /= np.linalg.norm(up)
        return cls(pos=pos, right=right, up=up, fwd=fwd, tan_top=tan_top,
                   width=config.width, height=config.height)

    def project(self, xyz) -> np.ndarray:
        """World [x,y,z] -> pixel [u, v] (may fall outside [0,W]x[0,H] if off-frame)."""
        d = np.asarray(xyz, dtype=float) - self.pos
        xc, yc, zc = d @ self.right, d @ self.up, d @ self.fwd
        aspect = self.width / self.height
        u = ((xc / zc) / (self.tan_top * aspect) * 0.5 + 0.5) * self.width
        v = (0.5 - (yc / zc) / self.tan_top * 0.5) * self.height
        return np.array([u, v])

    def project_norm(self, xyz, *, clamp_margin: float = 0.98) -> np.ndarray:
        """World [x,y,z] -> CanViT (row, col) in [-1,1], clamped to the frame.

        Clamping keeps a glimpse centered here valid even when the gripper flails
        to / past the frame edge (random-action rollouts do this) — the glimpse
        then covers the visible edge portion of the gripper instead of empty space.
        """
        u, v = self.project(xyz)
        col = np.clip(u / self.width * 2.0 - 1.0, -clamp_margin, clamp_margin)
        row = np.clip(v / self.height * 2.0 - 1.0, -clamp_margin, clamp_margin)
        return np.array([row, col], dtype=np.float32)


def gripper_salient_centers(achieved_goal, projector: GripperProjector) -> tuple[np.ndarray, np.ndarray]:
    """Ranked/weighted candidate glimpse centers for one frame's recorded state.

    Returns (centers [k,2] in CanViT (row,col) space, weights [k]). Currently the
    single salient point is the projected gripper (weight 1.0); returning an array
    keeps the interface open to adding more salient points later without changing
    callers.
    """
    center = projector.project_norm(achieved_goal)
    return center[None, :], np.array([1.0], dtype=np.float32)


if __name__ == "__main__":
    # Standalone inspection: project the gripper for a few frames of one episode.
    import argparse

    parser = argparse.ArgumentParser(description="Inspect the gripper-projection salience heuristic.")
    parser.add_argument("--data-dir", default="data/fetchreach_v4_random")
    parser.add_argument("--episode-index", type=int, default=0)
    args = parser.parse_args()

    from pathlib import Path
    files = sorted(Path(args.data_dir).glob("ep*.npz"))
    d = np.load(files[args.episode_index])
    proj = GripperProjector.from_camera()
    print(f"camera pos={np.round(proj.pos,3)} fwd={np.round(proj.fwd,3)} "
          f"tan(fov/2)={proj.tan_top:.4f} frame={proj.width}x{proj.height}")
    ag = d["achieved_goals"]
    print(f"\n{'t':>3} {'gripper_xyz':>26} {'pixel(u,v)':>16} {'norm(row,col)':>18}")
    for t in range(0, len(ag), max(1, len(ag) // 8)):
        print(f"{t:>3} {str(np.round(ag[t],3)):>26} {str(np.round(proj.project(ag[t]),1)):>16} "
              f"{str(np.round(proj.project_norm(ag[t]),3)):>18}")
