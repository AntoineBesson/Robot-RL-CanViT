r"""Step 2a smoke test: verify offscreen camera rendering looks sensible.

Steps FetchReach-v4 with random actions, saves start/mid/end frames as PNGs
to outputs/render_test/ so you can visually confirm the fixed camera view
(gripper + goal region in frame) before collecting data.

Run:  python test_render.py
"""

import argparse
from pathlib import Path

import imageio.v2 as imageio
import numpy as np

from fetch_camera import DEFAULT_CAMERA_CONFIG, FixedCameraRenderer, control_timestep, make_recording_env


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-id", default="FetchReach-v4")
    parser.add_argument("--steps", type=int, default=100,
                        help="Control steps to roll out (~4 s at 25 Hz).")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", default="outputs/render_test")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    env = make_recording_env(args.env_id, max_steps=args.steps)
    renderer = FixedCameraRenderer(env, DEFAULT_CAMERA_CONFIG)
    dt = control_timestep(env)
    print(f"env={args.env_id} control_dt={dt}s ({1 / dt:.0f} Hz) "
          f"camera={renderer.config.name} {renderer.config.width}x{renderer.config.height}")

    env.action_space.seed(args.seed)
    obs, info = env.reset(seed=args.seed)

    captures = {0: "start"}
    mid = args.steps // 2
    end = args.steps - 1
    if mid != 0:
        captures[mid] = "mid"
    captures[end] = "end"

    for t in range(args.steps):
        if t in captures:
            frame = renderer.render()
            path = out_dir / f"frame_{captures[t]}_t{t:03d}.png"
            imageio.imwrite(path, frame)
            print(f"saved {path} | shape={frame.shape} dtype={frame.dtype} "
                  f"| grip={np.round(obs['achieved_goal'], 3)} "
                  f"| goal={np.round(obs['desired_goal'], 3)}")
        obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
        if terminated or truncated:
            print(f"episode ended early at step {t}")
            break

    final = renderer.render()
    imageio.imwrite(out_dir / f"frame_final_t{t + 1:03d}.png", final)
    print(f"saved {out_dir / f'frame_final_t{t + 1:03d}.png'} (post-final-step state)")
    print(f"camera config: {renderer.meta()}")
    renderer.close()
    env.close()
    print("OK -- inspect the PNGs to confirm the framing is sensible.")


if __name__ == "__main__":
    main()
