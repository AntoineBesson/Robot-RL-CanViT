# Robot-RL-CanViT — Step 1: PPO Baseline on FetchReach

Step 1 of the CanViT + RL project: a working PPO baseline on Gymnasium-Robotics'
FetchReach task with standard state-based observations. No vision yet — camera
RGB rendering, frozen CanViT latents, and glimpse cropping arrive in steps 2–5.

```
FetchReach env (MuJoCo)          PPO (Stable-Baselines3)
Dict obs:                        MultiInputPolicy
  observation   (10,)   ──────►  concatenated MLP ──► 4D action
  achieved_goal (3,)                             (dx, dy, dz, gripper)
  desired_goal  (3,)
```

## Repository layout

| Path | Purpose |
|---|---|
| `verify_install.py` | Smoke test: imports everything, resets env, random steps, builds PPO |
| `train_baseline.py` | PPO training with TensorBoard logs, periodic checkpoints, best-model tracking |
| `evaluate.py` | Load checkpoint, run N episodes, print success rate, save mp4/gif videos |
| `requirements.txt` | Pinned, mutually-compatible versions with rationale comments |
| `checkpoints/` | Model `.zip` checkpoints + `vecnormalize_final.pkl` obs-norm stats |
| `logs/` | TensorBoard event files, Monitor episode CSVs, eval results |
| `outputs/` | Evaluation videos |

## Setup (Windows-native)

Requires Python 3.11+ (developed on 3.14). From the repo root:

```powershell
python -m venv .venv
.\.venv\Scripts\activate        # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

Install torch **first** so pip picks the CUDA build (any NVIDIA driver ≥ 528,
i.e. CUDA-12-capable, works with the cu126 wheel via minor-version compat):

```powershell
pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

No NVIDIA GPU? Skip the first command entirely — pip installs the CPU wheel;
this MLP-scale task trains fine on CPU (~same speed, physics is the bottleneck).

### Windows notes (known gotchas, pre-flagged)

- **PowerShell blocks venv activation scripts** by default →
  `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, or use
  `.venv\Scripts\Activate.bat` in cmd.
- **mp4 encoding**: `imageio-ffmpeg` ships a *static* ffmpeg.exe inside the
  wheel — no system-wide ffmpeg install or PATH editing needed. If it ever
  fails, `evaluate.py` automatically falls back to writing GIFs.
- **MuJoCo**: official Windows wheels include GLFW; no compiler, no
  `mujoco-py`, no WSL2 needed. Interactive windows need a real display
  (can fail over RDP).
- **Env version**: gymnasium-robotics ≥ 1.4 renamed the env to
  `FetchReach-v4`; older tutorials reference `-v3` (deprecated here).

## Smoke test

```powershell
python verify_install.py
```

Expect: versions printed, obs space `Dict(achieved_goal(3), desired_goal(3),
observation(10))`, action space `Box(-1, 1, (4,))`, 5 random steps, and
`ALL CHECKS PASSED`.

## Training

Quick end-to-end loop test (~2 min, will NOT solve the task):

```powershell
python train_baseline.py --timesteps 4096
```

Real run — measured on this machine (RTX 2060, defaults): eval success rate
climbs 0% → ~20% around 15k–65k steps and hits a stable **100% by ~80k steps**
(~4 min). A comfortable margin for the baseline:

```powershell
python train_baseline.py --timesteps 400000     # ~20 min at ~350 fps
```

Faster-learning alternative (shaped reward, same everything else):

```powershell
python train_baseline.py --env-id FetchReachDense-v4 --timesteps 100000
```

Monitor live: `tensorboard --logdir logs` → http://localhost:6006
Key curves: `rollout/ep_rew_mean`, `eval/mean_reward`, `eval/success_rate`.

Artifacts:
- `checkpoints/ppo_fetchreach_final.zip` + `checkpoints/vecnormalize_final.pkl`
- `checkpoints/best_model.zip` — best deterministic-eval reward seen during training
- Periodic snapshots every `--checkpoint-freq` steps (each with matching obs-norm stats)

Defaults are Fetch-typical PPO hyperparameters (`lr=3e-4, n_steps=1024/env,
batch=256, n_epochs=10, gamma=0.9`); all tunable via CLI args — see
`python train_baseline.py --help`.

> Note: observations and rewards are normalized online with `VecNormalize`.
> The saved stats file must be loaded at eval time — `evaluate.py` does this
> automatically (that's what `vecnormalize_*.pkl` is).

## Evaluation / visualization

```powershell
python evaluate.py                                        # final model, 10 episodes, saves videos
python evaluate.py --model checkpoints/best_model.zip     # best checkpoint instead
python evaluate.py --episodes 20 --stochastic             # sample actions instead of argmax
python evaluate.py --live                                 # interactive MuJoCo window, no video
```

Prints per-episode return/length/success plus summary stats; writes one
`outputs/<model>_epNN_<success|fail>.mp4` per episode. Videos are rendered
from the default side camera view.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `Activate.ps1 ... cannot be loaded` | Execution policy (see Setup) |
| Eval success rate ~0% but videos show arm moving toward goal | Normal mid-training; train longer |
| Eval looks random/wild | You skipped VecNormalize stats — keep them next to the model |
| `DeprecatedEnv: FetchReach-v3` | Use `FetchReach-v4` (default everywhere here) |
| Slow training (~350 fps ceiling) | Physics-stepping bound; normal. More envs won't help with `DummyVecEnv` |

## Roadmap

1. ✅ **State-based PPO baseline** (this step)
2. Camera rendering → RGB frames per step (`render_mode="rgb_array"` already proven)
3. Frozen CanViT backbone on single frames (HuggingFace, PyTorch)
4. Glimpse extractor → canvas latents replace state obs
5. PPO on CanViT latents with scripted glance pattern
6. Full-frame CNN front-end ablation vs. CanViT latents
7. *(Stretch)* learned gaze

Design note: `build_train_env()` / `build_model()` in `train_baseline.py`
are the seams where visual observation spaces get swapped in later.
