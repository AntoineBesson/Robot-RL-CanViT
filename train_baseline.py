r"""Step 1 baseline: PPO (Stable-Baselines3) on FetchReach, state-based Dict obs.

Trains on the default Fetch observation space:
    {"observation": (10,), "achieved_goal": (3,), "desired_goal": (3,)}
via SB3's MultiInputPolicy. No vision involved yet -- that is step 2+.

Examples:
    # quick loop test (~1-2 min)
    .venv\Scripts\python.exe train_baseline.py --timesteps 4096

    # real first run
    .venv\Scripts\python.exe train_baseline.py --timesteps 100000
"""

import argparse
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics  # noqa: F401 -- registers the Fetch envs
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize, sync_envs_normalization


class SyncedEvalCallback(EvalCallback):
    """EvalCallback that syncs running obs-normalization stats before each eval.

    Without this, the eval env would normalize observations with stale stats
    and report a pessimistic success rate.
    """

    def _on_step(self) -> bool:
        sync_envs_normalization(self.training_env, self.eval_env)
        return super()._on_step()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--env-id", default="FetchReach-v4",
                   help="Gym id. FetchReach-v4 replaces the deprecated -v3 in "
                        "gymnasium-robotics>=1.4. Use *-Dense variants for shaped reward.")
    p.add_argument("--timesteps", type=int, default=50_000,
                   help="Total training timesteps (across all envs).")
    p.add_argument("--n-envs", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto", help="'auto', 'cpu', or 'cuda'.")

    g = p.add_argument_group("PPO hyperparameters (Fetch-typical defaults)")
    g.add_argument("--lr", type=float, default=3e-4)
    g.add_argument("--n-steps", type=int, default=1024,
                   help="Rollout length per env per update.")
    g.add_argument("--batch-size", type=int, default=256)
    g.add_argument("--n-epochs", type=int, default=10,
                   help="Optimization epochs per PPO update.")
    g.add_argument("--gamma", type=float, default=0.9,
                   help="Short-horizon discount; Fetch tasks are ~50-step episodes.")
    g.add_argument("--gae-lambda", type=float, default=0.95)
    g.add_argument("--ent-coef", type=float, default=0.0)

    g = p.add_argument_group("Logging / checkpoints")
    g.add_argument("--log-dir", default="logs")
    g.add_argument("--save-dir", default="checkpoints")
    g.add_argument("--checkpoint-freq", type=int, default=10_000,
                   help="Save a model checkpoint roughly every N total steps.")
    g.add_argument("--eval-freq", type=int, default=5_000,
                   help="Run deterministic evaluation roughly every N total steps.")
    g.add_argument("--n-eval-episodes", type=int, default=5)
    g.add_argument("--no-tensorboard", action="store_true")
    return p.parse_args()


def build_train_env(env_id: str, n_envs: int, seed: int, log_dir: Path):
    venv = make_vec_env(
        env_id,
        n_envs=n_envs,
        seed=seed,
        monitor_dir=str(log_dir),
    )
    return VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0)


def build_model(args: argparse.Namespace, env, tb_log: str | None) -> PPO:
    return PPO(
        "MultiInputPolicy",
        env,
        learning_rate=args.lr,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        n_epochs=args.n_epochs,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        ent_coef=args.ent_coef,
        vf_coef=0.5,
        max_grad_norm=0.5,
        tensorboard_log=tb_log,
        seed=args.seed,
        verbose=1,
        device=args.device,
    )


def main() -> None:
    args = parse_args()
    log_dir = Path(args.log_dir)
    save_dir = Path(args.save_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    save_dir.mkdir(parents=True, exist_ok=True)

    print(f"torch {torch.__version__} | CUDA: {torch.cuda.is_available()} | "
          f"device={args.device}")
    print(f"env={args.env_id} | timesteps={args.timesteps} | n_envs={args.n_envs}")

    train_env = build_train_env(args.env_id, args.n_envs, args.seed, log_dir)

    eval_venv = make_vec_env(args.env_id, n_envs=1, seed=args.seed + 1000)
    eval_env = VecNormalize(eval_venv, training=False, norm_reward=False, clip_obs=10.0)

    callbacks = [
        SyncedEvalCallback(
            eval_env,
            best_model_save_path=str(save_dir),
            log_path=str(log_dir / "eval"),
            eval_freq=max(1, args.eval_freq // args.n_envs),
            n_eval_episodes=args.n_eval_episodes,
            deterministic=True,
        ),
        CheckpointCallback(
            save_freq=max(1, args.checkpoint_freq // args.n_envs),
            save_path=str(save_dir),
            name_prefix="ppo_fetchreach",
            save_vecnormalize=True,
        ),
    ]

    model = build_model(args, train_env, None if args.no_tensorboard else str(log_dir))
    model.learn(
        total_timesteps=args.timesteps,
        callback=callbacks,
        tb_log_name=f"PPO_{args.env_id}",
        progress_bar=False,
    )

    final_model_path = save_dir / "ppo_fetchreach_final.zip"
    final_vecnorm_path = save_dir / "vecnormalize_final.pkl"
    model.save(final_model_path.with_suffix(""))
    train_env.save(final_vecnorm_path)
    eval_env.close()
    train_env.close()

    print("=" * 60)
    print(f"Training done. Model:      {final_model_path}")
    print(f"                  Obs norm: {final_vecnorm_path}")
    print(f"Evaluate with: python evaluate.py --model {final_model_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
