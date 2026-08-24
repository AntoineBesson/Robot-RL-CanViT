r"""Step 2b: collect V-JEPA-2-AC-style trajectories from FetchReach-v4.

Rolls out episodes with RANDOM actions (no policy loaded) and records, at a
fixed low sample rate (default 4 fps, matching V-JEPA-2-AC), one tuple per
kept timestep:

    frames[T,H,W,3] uint8   -- RGB from the fixed recording camera
    states[T,10]   float32  -- Fetch's proprioceptive "observation" field
                               (gripper pos/vel/etc., as in step 1)
    actions[T,4]   float32  -- action executed AT that timestep
    achieved_goals / desired_goals / timestamps -- extras for later use

Timing semantics (important):
  MuJoCo physics steps at 500 Hz; the env's control loop runs at
  1/control_dt = 25 Hz (control_dt = physics_dt * n_substeps = 0.04 s here,
  read from the env at runtime). Recording subsamples this control loop to
  the target fps via a drift-free time accumulator: a timestep is kept when
  sim time crosses the next 1/fps boundary.

  Actions follow ZERO-ORDER HOLD at the recording rate: a fresh random
  action is sampled ONLY at kept timesteps and held by the env for every
  control step until the next kept frame. Each stored triplet is therefore
  an exact transition label (frame_t, state_t, action_t) -> frame_{t+1} at
  the recording rate -- no approximation about which of several actions
  moved the robot between recorded frames. This mirrors V-JEPA-2-AC, where
  commands were issued at the video rate while the controller ran faster.
  (If --fps exceeds the control rate, the effective rate silently caps at
  the control frequency.)

Storage: ONE compressed .npz per episode (all arrays above plus scalar
meta) + a manifest.json index. Chosen over HDF5 because it adds no new
dependency and loads trivially in a PyTorch Dataset via np.load; HDF5 would
only pay off at multi-million-frame scale. Frames compress well (static
background), keeping ~50 episodes in the tens-of-MB range.

This data is intended for a FUTURE world-model (action-conditioned latent
prediction) training phase -- nothing consumes it yet.

Examples:
    python collect_trajectories.py --episodes 3 --max-steps 100     # smoke
    python collect_trajectories.py                                  # default batch
"""

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from fetch_camera import DEFAULT_CAMERA_CONFIG, FixedCameraRenderer, control_timestep, make_recording_env

# Max allowed distance (m) between the rendered goal marker and the episode's
# true sampled goal. The sync is exact in practice (~0); this generous bound
# still trips loudly on the ~0.5 m default-position freeze the fix removed.
GOAL_MARKER_ATOL = 1e-3


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--episodes", type=int, default=50,
                   help="Number of episodes to collect.")
    p.add_argument("--max-steps", type=int, default=200,
                   help="Control steps per episode (~8 s at 25 Hz). Longer "
                        "than the RL TimeLimit on purpose: world-model data "
                        "wants longer temporal context per rollout.")
    p.add_argument("--fps", type=float, default=4.0,
                   help="Target recording fps (V-JEPA-2-AC used 4).")
    p.add_argument("--out-dir", default="data/fetchreach_v4_random")
    p.add_argument("--seed", type=int, default=0,
                   help="Base seed; episode i uses seed+i for env reset AND "
                        "its action stream -> fully reproducible runs.")
    p.add_argument("--env-id", default="FetchReach-v4")
    p.add_argument("--width", type=int, default=None,
                   help="Override camera width (default from camera config).")
    p.add_argument("--height", type=int, default=None,
                   help="Override camera height (default from camera config).")
    return p.parse_args()


def collect_episode(env, renderer, *, fps: float, max_steps: int, ep_seed: int) -> dict:
    """One random-action rollout; returns arrays + control-step count."""
    obs, _ = env.reset(seed=ep_seed)
    dt = control_timestep(env)
    period = 1.0 / fps
    env.action_space.seed(ep_seed)

    frames, states, actions, achieved, desired, stamps = [], [], [], [], [], []
    next_sample_t = 0.0
    action = None
    control_steps = 0

    for step in range(max_steps):
        t_now = step * dt
        if t_now >= next_sample_t - 1e-9:
            # Kept timestep: capture PRE-step observation + sample the held
            # action (see module docstring for the ZOH rationale).
            frame = renderer.render()
            desired_goal = obs["desired_goal"].astype(np.float32)
            # Sanity check: the RENDERED red marker must sit at this episode's
            # real sampled goal. render() syncs the marker via the env's
            # _render_callback; here we confirm it matches the proprioceptive
            # goal we're about to store. Fails loudly so the goal-marker-sync
            # bug (README Step 2) cannot silently return. Skipped only if the
            # env exposes no "target0" marker.
            marker_pos = renderer.goal_marker_pos()
            if marker_pos is not None:
                delta = float(np.linalg.norm(marker_pos - desired_goal))
                if delta > GOAL_MARKER_ATOL:
                    raise AssertionError(
                        f"rendered goal marker {marker_pos} does not match "
                        f"desired_goal {desired_goal} (dist={delta:.4f} m > "
                        f"{GOAL_MARKER_ATOL} m) at ep_seed={ep_seed} step={step}. "
                        "The recorded frames would show the goal at the wrong "
                        "place -- the goal-marker-sync bug has regressed "
                        "(see README Step 2 and fetch_camera.FixedCameraRenderer)."
                    )
            frames.append(frame)
            states.append(obs["observation"].astype(np.float32))
            achieved.append(obs["achieved_goal"].astype(np.float32))
            desired.append(desired_goal)
            stamps.append(t_now)
            action = env.action_space.sample().astype(np.float32)
            actions.append(action)
            next_sample_t += period
        obs, _, terminated, truncated, _ = env.step(action)
        control_steps += 1
        if terminated or truncated:
            break

    return {
        "frames": np.stack(frames),
        "states": np.stack(states),
        "actions": np.stack(actions),
        "achieved_goals": np.stack(achieved),
        "desired_goals": np.stack(desired),
        "timestamps": np.asarray(stamps, dtype=np.float64),
        "num_control_steps": control_steps,
    }


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    camera_cfg = DEFAULT_CAMERA_CONFIG
    if args.width or args.height:
        camera_cfg = replace(camera_cfg,
                             width=args.width or camera_cfg.width,
                             height=args.height or camera_cfg.height)

    env = make_recording_env(args.env_id, max_steps=args.max_steps)
    renderer = FixedCameraRenderer(env, camera_cfg)
    dt = control_timestep(env)

    print(f"env={args.env_id} control={1 / dt:.0f} Hz (dt={dt}s) target_fps={args.fps} "
          f"camera={camera_cfg.name} {camera_cfg.width}x{camera_cfg.height}")
    print(f"output dir: {out_dir.resolve()}")

    manifest = {
        "format_version": 1,
        "env_id": args.env_id,
        "fps": args.fps,
        "control_dt": dt,
        "width": camera_cfg.width,
        "height": camera_cfg.height,
        "camera": renderer.meta(),
        "seed_base": args.seed,
        "max_steps": args.max_steps,
        "episodes": [],
    }

    t_start = time.perf_counter()
    total_frames = 0

    for ep in range(args.episodes):
        ep_seed = args.seed + ep
        data = collect_episode(env, renderer, fps=args.fps, max_steps=args.max_steps,
                               ep_seed=ep_seed)
        n_frames = len(data["frames"])
        fname = f"ep{ep:04d}.npz"
        np.savez_compressed(
            out_dir / fname,
            frames=data["frames"],
            states=data["states"],
            actions=data["actions"],
            achieved_goals=data["achieved_goals"],
            desired_goals=data["desired_goals"],
            timestamps=data["timestamps"],
            fps=np.float64(args.fps),
            control_dt=np.float64(dt),
            env_id=np.array(args.env_id),
            seed=np.int64(ep_seed),
        )
        total_frames += n_frames
        entry = {"file": fname, "episode": ep, "seed": ep_seed,
                 "num_frames": int(n_frames),
                 "num_control_steps": int(data["num_control_steps"])}
        manifest["episodes"].append(entry)
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
        print(f"episode {ep + 1:>3}/{args.episodes}: {n_frames:3d} frames @ {args.fps:g} fps "
              f"({data['num_control_steps']} control steps, {data['timestamps'][-1]:.2f} s)")

    renderer.close()
    env.close()

    elapsed = time.perf_counter() - t_start
    sizes = [(out_dir / e["file"]).stat().st_size for e in manifest["episodes"]]
    total_bytes = sum(sizes) + (out_dir / "manifest.json").stat().st_size
    recorded_s = sum(e["num_control_steps"] for e in manifest["episodes"]) * dt

    print("=" * 62)
    print(f"episodes               : {len(manifest['episodes'])}")
    print(f"total timesteps kept   : {total_frames}")
    print(f"avg episode length     : {total_frames / len(sizes):.1f} frames "
          f"({recorded_s / len(sizes):.2f} s)")
    print(f"effective sampling rate: {total_frames / recorded_s:.2f} fps "
          f"(target {args.fps:g})")
    print(f"disk usage             : {total_bytes / 1e6:.1f} MB")
    print(f"wall time              : {elapsed:.1f} s ({total_frames / elapsed:.0f} frames/s)")
    print(f"manifest               : {out_dir / 'manifest.json'}")
    print("=" * 62)


if __name__ == "__main__":
    main()
