"""Evaluate a trained PPO checkpoint on FetchReach: success rate + rollout videos.

Loads a saved model (and its VecNormalize stats), runs N episodes, prints
success rate / mean reward, and saves one video per episode to outputs/.

Examples:
    python evaluate.py --model checkpoints/ppo_fetchreach_final.zip
    python evaluate.py --model checkpoints/best_model.zip --episodes 20
    python evaluate.py --live   # watch in a MuJoCo window instead of saving videos
"""

import argparse
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics  # noqa: F401 -- registers the Fetch envs
import imageio.v2 as imageio
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="checkpoints/ppo_fetchreach_final.zip")
    p.add_argument("--vecnormalize", default=None,
                   help="Path to VecNormalize .pkl. Default: vecnormalize_final.pkl "
                        "next to --model, else checkpoints/vecnormalize_final.pkl. "
                        "Must match the stats used in training.")
    p.add_argument("--env-id", default="FetchReach-v4",
                   help="Must match the env used for training.")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--video-dir", default="outputs")
    p.add_argument("--fps", type=int, default=25)
    p.add_argument("--stochastic", action="store_true",
                   help="Sample actions from the policy instead of argmax.")
    p.add_argument("--live", action="store_true",
                   help="Render episodes in an interactive window instead of "
                        "recording videos.")
    return p.parse_args()


def save_video(frames: list[np.ndarray], path: Path, fps: int) -> None:
    try:
        imageio.mimsave(path, frames, fps=fps, codec="libx264",
                        pixelformat="yuv420p", macro_block_size=1)
    except Exception as exc:  # ffmpeg missing/broken -> fall back to gif
        print(f"      mp4 failed ({exc}); writing gif instead")
        imageio.mimsave(path.with_suffix(".gif"), frames, fps=fps)


def main() -> None:
    args = parse_args()
    model_path = Path(args.model)
    video_dir = Path(args.video_dir)
    video_dir.mkdir(parents=True, exist_ok=True)

    model = PPO.load(model_path)
    print(f"Loaded model: {model_path}")

    render_mode = "human" if args.live else "rgb_array"
    venv = make_vec_env(
        args.env_id, n_envs=1, seed=args.seed,
        env_kwargs={"render_mode": render_mode},
    )
    venv = VecNormalize(venv, training=False, norm_reward=False, clip_obs=10.0)

    if args.vecnormalize is not None:
        vecnorm_path = Path(args.vecnormalize)
    elif (model_path.parent / "vecnormalize_final.pkl").exists():
        vecnorm_path = model_path.parent / "vecnormalize_final.pkl"
    elif Path("checkpoints/vecnormalize_final.pkl").exists():
        vecnorm_path = Path("checkpoints/vecnormalize_final.pkl")
    else:
        vecnorm_path = None

    if vecnorm_path is not None and vecnorm_path.exists():
        venv = VecNormalize.load(str(vecnorm_path), venv)
        venv.training = False
        venv.norm_reward = False
        print(f"Loaded obs-normalization stats: {vecnorm_path}")
    else:
        print("WARNING: no VecNormalize stats found; observations will be "
              "unnormalized and performance may look broken.")

    ep_rewards, ep_lengths, successes = [], [], []
    for ep in range(args.episodes):
        obs = venv.reset()
        done, ep_ret, ep_len, success = False, 0.0, 0, False
        frames: list[np.ndarray] = []

        while not done:
            action, _ = model.predict(obs, deterministic=not args.stochastic)
            obs, rewards, dones, infos = venv.step(action)
            ep_ret += float(rewards[0])
            ep_len += 1
            success = success or bool(infos[0].get("is_success", False))
            rendered = venv.env_method("render")[0]
            if not args.live:
                frames.append(rendered)
            done = bool(dones[0])

        ep_rewards.append(ep_ret)
        ep_lengths.append(ep_len)
        successes.append(success)
        tag = "SUCCESS" if success else "FAIL"
        print(f"episode {ep + 1:>2}/{args.episodes}: return={ep_ret:8.2f} "
              f"length={ep_len:3d} {tag}")
        if not args.live:
            name = f"{model_path.stem}_ep{ep + 1:02d}_{tag.lower()}.mp4"
            save_video(frames, video_dir / name, args.fps)

    n = len(ep_rewards)
    print("=" * 60)
    print(f"episodes          : {n}")
    print(f"success rate      : {np.mean(successes):.1%} ({sum(successes)}/{n})")
    print(f"mean episode reward (last-0 convention): {np.mean(ep_rewards):.2f} "
          f"+/- {np.std(ep_rewards):.2f}")
    print(f"mean episode len  : {np.mean(ep_lengths):.1f}")
    if not args.live:
        print(f"videos saved to   : {video_dir.resolve()}")
    print("=" * 60)
    venv.close()


if __name__ == "__main__":
    main()
