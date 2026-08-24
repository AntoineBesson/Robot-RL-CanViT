r"""Step 5 (milestone a): train PPO on CanViT's canvas latent instead of state.

The vision counterpart of Step 1's train_baseline.py. Same PPO, same Fetch task,
same reward -- only the OBSERVATION changes: the policy now sees a compact
encoding of CanViT's multi-glimpse content-aware canvas (vision_env.py) rather
than the privileged state dict. Glimpse locations come from PRIVILEGED gripper
state (milestone a); a learned glimpse predictor is milestone (b), not built yet.

The canvas [K,32,32] observation is consumed by a small TRAINABLE CNN head
(CanvasCNN) feeding the usual PPO actor/critic MLPs. CanViT itself is frozen.

Cost: the live CanViT encode dominates at ~190 ms/env-step on this RTX 2060
(~5 steps/s), vs Step 1's ~350 fps. Budget accordingly -- see --help and README:
  2k steps ~6 min (end-to-end sanity), 10-20k ~0.5-1 h (a real comparison run),
  80k (Step 1's convergence point) ~4 h. Use FetchReachDense-v4 for shaped reward
  so a feasible budget actually shows learning.

Examples:
    # end-to-end sanity (~6 min): does the pipeline run + log?
    python train_vision.py --timesteps 2048 --eval-freq 100000

    # short comparison run on shaped reward (~1 h)
    python train_vision.py --env-id FetchReachDense-v4 --timesteps 15000
"""

import argparse
from pathlib import Path

import torch
import torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.vec_env import sync_envs_normalization

from vision_env import CanvasObsConfig, build_vision_env, make_encoder_and_source


class CanvasCNN(BaseFeaturesExtractor):
    """Small trainable CNN over the [K,32,32] channel-reduced CanViT canvas.

    This is the only vision-specific trainable module; the CanViT backbone that
    produced the canvas is frozen upstream in the env wrapper. Kept deliberately
    small (few 100k params) -- the heavy representational work already happened in
    CanViT; this head just reads gripper/goal layout off the spatiotopic grid.
    """

    def __init__(self, observation_space, features_dim: int = 256,
                 learned_proj_dim: int = 0):
        super().__init__(observation_space, features_dim)
        c, h, w = observation_space.shape  # (C, 32, 32); C=K (random) or 1024 (learned)
        pre = []
        if learned_proj_dim > 0:
            # Exp 2: TRAINABLE 1x1 conv doing the 1024->K channel projection that
            # the fixed random projection did in the env. CanViT stays frozen
            # upstream; only this + the CNN + PPO heads train.
            pre = [nn.Conv2d(c, learned_proj_dim, 1), nn.ReLU()]
            c = learned_proj_dim
        self.pre = nn.Sequential(*pre)
        self.cnn = nn.Sequential(
            nn.Conv2d(c, 32, 3, stride=1, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),   # 32 -> 16
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.ReLU(),   # 16 -> 8
            nn.Flatten(),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, *observation_space.shape)
            n_flat = self.cnn(self.pre(dummy)).shape[1]
        self.linear = nn.Sequential(nn.Linear(n_flat, features_dim), nn.ReLU())

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.linear(self.cnn(self.pre(obs)))


class SyncedEvalCallback(EvalCallback):
    """EvalCallback that syncs VecNormalize stats before each eval (as in Step 1)."""

    def _on_step(self) -> bool:
        sync_envs_normalization(self.training_env, self.eval_env)
        return super()._on_step()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--env-id", default="FetchReach-v4",
                   help="FetchReach-v4 (sparse) or FetchReachDense-v4 (shaped, "
                        "learns faster -- recommended for a feasible vision budget).")
    p.add_argument("--timesteps", type=int, default=15_000)
    p.add_argument("--n-envs", type=int, default=4,
                   help="Step 6 default: 4 envs encoded in ONE batched CanViT "
                        "forward (BatchedCanvasVecEnv) -> ~1.4-2x faster.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto", help="'auto', 'cpu', or 'cuda'.")

    g = p.add_argument_group("PPO hyperparameters (matched to Step 1 for fairness)")
    g.add_argument("--lr", type=float, default=3e-4)
    g.add_argument("--n-steps", type=int, default=256,
                   help="Per-env rollout. Default 256 x 4 envs = 1024 samples/"
                        "update, matching Step 5's 1x1024 update cadence.")
    g.add_argument("--batch-size", type=int, default=256)
    g.add_argument("--n-epochs", type=int, default=10)
    g.add_argument("--gamma", type=float, default=0.9)
    g.add_argument("--gae-lambda", type=float, default=0.95)
    g.add_argument("--ent-coef", type=float, default=0.0)

    g = p.add_argument_group("CanViT observation bridge (vision_env.CanvasObsConfig)")
    g.add_argument("--proj-dim", type=int, default=32,
                   help="K: channel-reduction size (Exp 3 sweeps this).")
    g.add_argument("--proj-type", choices=["random", "learned"], default="random",
                   help="'random' fixed projection in-env; 'learned' trainable 1x1 "
                        "conv in the policy on the full canvas (Exp 2).")
    g.add_argument("--obs-norm", choices=["perobs", "vecnorm", "none"], default="perobs",
                   help="'perobs' per-obs standardize in-env (Step 5); 'vecnorm' "
                        "running-stats VecNormalize like Step 1's state obs (Exp 4); "
                        "'none' raw canvas.")
    g.add_argument("--total", type=int, default=9, help="Glimpses/frame (Step 4b).")
    g.add_argument("--coverage", type=int, default=4, help="Coarse coverage glimpses (perfect square).")
    g.add_argument("--focus-scale", type=float, default=0.18, help="Zoom of gripper-focus glimpses.")
    g.add_argument("--features-dim", type=int, default=256, help="CanvasCNN output width.")

    g = p.add_argument_group("Logging / checkpoints")
    g.add_argument("--log-dir", default="logs")
    g.add_argument("--save-dir", default="checkpoints")
    g.add_argument("--checkpoint-freq", type=int, default=5_000)
    g.add_argument("--eval-freq", type=int, default=2_500,
                   help="Eval every N steps. Each eval is slow (~1 s/step); raise "
                        "it for quick sanity runs.")
    g.add_argument("--n-eval-episodes", type=int, default=5)
    g.add_argument("--no-tensorboard", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    log_dir, save_dir = Path(args.log_dir), Path(args.save_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    save_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if (args.device in ("auto", "cuda") and torch.cuda.is_available())
                          else "cpu")
    print(f"torch {torch.__version__} | CUDA: {torch.cuda.is_available()} | device={device}")
    print(f"MILESTONE (a): privileged-state glimpsing. Milestone (b) = learned "
          f"glimpse predictor is the NEXT step, not built here.")
    cfg = CanvasObsConfig(total=args.total, coverage=args.coverage,
                          focus_scale=args.focus_scale, proj_dim=args.proj_dim,
                          proj_type=args.proj_type, obs_norm=args.obs_norm,
                          seed=args.seed)
    print(f"env={args.env_id} | timesteps={args.timesteps} | n_envs={args.n_envs} | "
          f"obs=CanViT canvas [{cfg.obs_channels},32,32] | proj={args.proj_type} "
          f"K={args.proj_dim} | norm={args.obs_norm}")
    # ONE frozen encoder + the milestone-(a) privileged glimpse source, shared by
    # train and eval envs. Swap the source in milestone (b); nothing else changes.
    encoder, glimpse_source = make_encoder_and_source(cfg, device)

    train_env = build_vision_env(args.env_id, args.n_envs, args.seed, log_dir,
                                 encoder, glimpse_source, training=True)
    # Eval env shares the frozen encoder (one GL context) and also batches, so
    # periodic eval isn't the bottleneck.
    eval_env = build_vision_env(args.env_id, args.n_envs, args.seed + 1000,
                                log_dir / "eval", encoder, glimpse_source, training=False)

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
            name_prefix="ppo_fetchreach_vision",
            save_vecnormalize=True,
        ),
    ]

    model = PPO(
        "MlpPolicy",
        train_env,
        learning_rate=args.lr,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        n_epochs=args.n_epochs,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        ent_coef=args.ent_coef,
        vf_coef=0.5,
        max_grad_norm=0.5,
        policy_kwargs=dict(
            features_extractor_class=CanvasCNN,
            features_extractor_kwargs=dict(
                features_dim=args.features_dim,
                # Exp 2: trainable 1x1 conv projection only when proj_type=learned.
                learned_proj_dim=args.proj_dim if args.proj_type == "learned" else 0,
            ),
            net_arch=[128, 128],
        ),
        tensorboard_log=None if args.no_tensorboard else str(log_dir),
        seed=args.seed,
        verbose=1,
        device=device,
    )
    n_train = sum(p.numel() for p in model.policy.parameters() if p.requires_grad)
    print(f"trainable policy params (CanvasCNN + MLP heads): {n_train/1e6:.2f}M "
          f"(CanViT backbone frozen, not counted)")

    model.learn(
        total_timesteps=args.timesteps,
        callback=callbacks,
        tb_log_name=f"PPO_vision_{args.env_id}",
        progress_bar=False,
    )

    final_model = save_dir / "ppo_fetchreach_vision_final.zip"
    final_vecnorm = save_dir / "vecnormalize_vision_final.pkl"
    model.save(final_model.with_suffix(""))
    train_env.save(final_vecnorm)
    eval_env.close()
    train_env.close()

    print("=" * 60)
    print(f"Vision training done. Model:  {final_model}")
    print(f"                    Obs norm: {final_vecnorm}")
    print("=" * 60)


if __name__ == "__main__":
    main()
