r"""Step 2 regression test: the rendered goal marker must reflect the real goal.

Guards the bug fixed in the Step 2 "goal-marker sync" correction (see README):
the recorder's offscreen renderer used to bypass gymnasium-robotics'
`_render_callback`, so the red `target0` marker stayed frozen at its default XML
position instead of tracking each episode's sampled goal.

This test asserts, using MuJoCo's ground-truth site position (what actually gets
drawn), that after `FixedCameraRenderer.render()`:
  1. the marker sits at the episode's sampled goal (== obs["desired_goal"]), and
  2. the marker actually MOVES across episodes with different goals
     (catches a marker frozen at one default spot).

Standalone script (repo has no pytest); exits non-zero on failure.

Run:  python test_goal_marker.py
"""

import sys

import mujoco
import numpy as np

from fetch_camera import DEFAULT_CAMERA_CONFIG, FixedCameraRenderer, make_recording_env

# Marker sync is exact (site[0] == target0, world-anchored), so a tight
# tolerance still catches the ~0.5 m default-position freeze this test targets.
ATOL = 1e-4
SEEDS = [0, 1, 2, 3, 4]


def main() -> int:
    env = make_recording_env("FetchReach-v4", max_steps=50)
    renderer = FixedCameraRenderer(env, DEFAULT_CAMERA_CONFIG)
    u = env.unwrapped
    target_id = mujoco.mj_name2id(u.model, mujoco.mjtObj.mjOBJ_SITE, "target0")

    failures = []
    marker_positions = []
    for seed in SEEDS:
        obs, _ = env.reset(seed=seed)
        desired_goal = obs["desired_goal"].copy()
        renderer.render()  # must sync the marker to the sampled goal
        marker = u.data.site_xpos[target_id].copy()  # ground truth: what's drawn
        marker_positions.append(marker)
        delta = float(np.linalg.norm(marker - desired_goal))
        ok = np.allclose(marker, desired_goal, atol=ATOL)
        status = "ok" if ok else "MISMATCH"
        print(f"seed={seed}: marker={np.round(marker, 4)} "
              f"desired_goal={np.round(desired_goal, 4)} dist={delta:.2e} [{status}]")
        if not ok:
            failures.append((seed, marker, desired_goal, delta))

    # The marker must vary across episodes, not sit at one frozen default spot.
    spread = float(np.linalg.norm(np.std(np.stack(marker_positions), axis=0)))
    print(f"\nmarker spread across {len(SEEDS)} episodes (norm of std) = {spread:.4f}")
    frozen = spread < 1e-3

    renderer.close()
    env.close()

    if failures:
        print(f"\nFAIL: {len(failures)} episode(s) render the marker away from the "
              f"sampled goal -- the goal-marker sync bug has regressed.")
        return 1
    if frozen:
        print("\nFAIL: marker does not move across episodes (frozen at one spot).")
        return 1
    print("\nPASS: rendered goal marker tracks the sampled goal in every episode.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
