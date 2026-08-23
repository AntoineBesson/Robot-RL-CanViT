r"""Smoke test: verify the full RL stack installs and runs on this machine.

Imports every core dependency, creates a FetchReach env, resets it, takes
random actions, and builds a PPO model on the Dict observation space.

Run:  .venv\Scripts\python.exe verify_install.py
"""

import argparse
import sys


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-id", default="FetchReach-v4")
    args = parser.parse_args()

    print("=" * 60)
    print("Robot-RL-CanViT :: install verification")
    print("=" * 60)

    print(f"[1/6] Python {sys.version.split()[0]}")

    import numpy as np
    import torch

    print(f"[2/6] numpy {np.__version__}, torch {torch.__version__}")
    print(f"      CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"      GPU: {torch.cuda.get_device_name(0)}")

    import gymnasium as gym
    import gymnasium_robotics  # noqa: F401 -- registers Fetch envs
    import mujoco
    import stable_baselines3 as sb3
    from stable_baselines3 import PPO

    print(
        f"[3/6] gymnasium {gym.__version__}, gymnasium-robotics "
        f"{gymnasium_robotics.__version__}, mujoco {mujoco.__version__}, "
        f"stable-baselines3 {sb3.__version__}"
    )

    print(f"[4/6] Creating env: {args.env_id}")
    env = gym.make(args.env_id)
    obs, info = env.reset(seed=0)

    print(f"      Observation space: {env.observation_space}")
    print(f"      Action space:      {env.action_space}")
    print(f"      Obs keys/shapes:   { {k: v.shape for k, v in obs.items()} }")

    print("[5/6] Stepping 5 random actions...")
    ep_ret = 0.0
    for t in range(5):
        obs, reward, terminated, truncated, info = env.step(
            env.action_space.sample()
        )
        ep_ret += reward
        print(
            f"      step {t}: reward={reward:.2f} "
            f"is_success={info.get('is_success')} "
            f"term={terminated} trunc={truncated}"
        )
    print(f"      episode return so far: {ep_ret:.2f}")
    env.close()

    print("[6/6] Building PPO(MultiInputPolicy) on the Dict obs space...")
    model = PPO("MultiInputPolicy", gym.make(args.env_id), seed=0, verbose=0)
    action, _ = model.predict(obs, deterministic=True)
    print(f"      policy produced action: {action}")

    print("=" * 60)
    print("ALL CHECKS PASSED")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
