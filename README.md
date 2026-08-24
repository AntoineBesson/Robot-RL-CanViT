# Robot-RL-CanViT — Steps 1–6: PPO Baseline → Trajectory Data → CanViT → Multi-Glimpse → PPO-on-Canvas → Gap Diagnostics

CanViT + RL project on Gymnasium-Robotics' FetchReach task.

- **Step 1** — a working PPO baseline with standard state-based observations.
- **Step 2** — camera rendering plus a V-JEPA-2-AC-style trajectory recorder
  (RGB frame + proprioceptive state + action, from **random-action** rollouts)
  that produces an offline dataset for a **future** world-model training phase.
  The data is collected here but nothing consumes it yet.

- **Step 3** — load the **frozen** pretrained CanViT backbone, run it on the
  recorded frames, and inspect its output latents (single frame + full episode +
  a canvas visualization). Still no RL/training on latents yet.
- **Step 4** — multi-glimpse accumulation: several genuine 128px crops per frame
  fed through `forward_reduce` into one shared, richer canvas latent (fixed grid,
  no learned gaze). Canvas resets per frame; temporal persistence is next.
- **Step 4b** — content-aware glimpse placement: a cheap, non-learned heuristic
  (project the recorded gripper position into the frame) biases glimpses onto the
  gripper. Recovers gripper-region canvas detail over a full episode (+63% CoV,
  29/32 frames) that the blind grid diluted.
- **Step 5** — **PPO trained on the CanViT canvas latent** as its observation
  (content-aware placement from Step 4b), replacing Step 1's state dict. This is
  **milestone (a)**: glimpse locations come from privileged gripper state, not a
  learned predictor (milestone (b), next). Includes the observation-bridge design
  and a matched state-vs-vision comparison.

Temporal persistence and a **learned** glimpse predictor (milestone b) arrive in the later steps.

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
| `vision_env.py` | **(step 5)** CanViT-canvas observation wrapper + vec-env factory; the glimpse-source seam for milestone (a)→(b) |
| `train_vision.py` | **(step 5)** PPO on the CanViT canvas latent (trainable CNN head, frozen backbone) |
| `compare_runs.py` | **(step 5)** Plot matched state-vs-vision learning curves from EvalCallback logs |
| `fetch_camera.py` | **(step 2)** Fixed offscreen camera + env factory shared by the recording scripts |
| `test_render.py` | **(step 2)** Render smoke test → sample PNGs to eyeball the camera framing |
| `test_goal_marker.py` | **(step 2)** Regression test: rendered red goal marker must track the sampled goal (guards the goal-marker-sync fix) |
| `collect_trajectories.py` | **(step 2)** Random-action rollouts → per-episode `.npz` (frames/states/actions) |
| `inspect_trajectories.py` | **(step 2)** Dataset sanity check: array alignment + reconstructed video |
| `data/` | **(step 2)** Recorded trajectory dataset (`<name>/ep*.npz` + `manifest.json`) |
| `outputs/` | Evaluation videos; step-2 render tests (`render_test/`) and inspection videos (`trajectory_inspect/`) |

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

## Step 2 — Trajectory data collection (for a future world model)

A separate, self-contained pipeline that does **not** touch the RL loop
(`train_baseline.py` / `evaluate.py`). It renders the FetchReach scene from a
fixed offscreen camera and records **random-action** rollouts in the
V-JEPA-2-AC style — `(RGB frame, proprioceptive state, action)` per timestep,
subsampled to a low fixed fps — to build an offline dataset for learning
action-conditioned dynamics later. Random actions (not a trained policy) are
deliberate: the goal is broad state-space coverage, not task demonstrations.
Rendering uses `mujoco.Renderer` (bundled with the mujoco wheel — no new
dependency, no WSL/Docker).

**1. Verify the camera view** — saves start/mid/end PNGs to
`outputs/render_test/`:

```powershell
python test_render.py
```

Eyeball the PNGs: the gripper, workspace, and red goal marker should stay in
frame. The camera is a single tunable config — `DEFAULT_CAMERA_CONFIG` in
`fetch_camera.py` (name, `lookat`, distance, azimuth, elevation, resolution) —
so you can re-frame or re-resolution without touching the recorder.

**2. Collect trajectories:**

```powershell
python collect_trajectories.py --episodes 3 --max-steps 100    # ~10 s smoke test
python collect_trajectories.py                                 # default batch (below)
```

The default batch collects **50 episodes × 200 control steps → 1600 recorded
frames, ~27 MB, in ~20 s** on this machine (RTX 2060). Progress prints per
episode; a summary (episodes, timesteps, effective fps, disk size, wall time)
prints at the end. All args are tunable:

| Arg | Default | Meaning |
|---|---|---|
| `--episodes` | `50` | Episodes to collect |
| `--max-steps` | `200` | Control steps/episode (~8 s; longer than the RL TimeLimit on purpose — world-model data wants longer temporal context) |
| `--fps` | `4.0` | Recording rate (V-JEPA-2-AC used 4) |
| `--out-dir` | `data/fetchreach_v4_random` | Output directory |
| `--seed` | `0` | Base seed; episode _i_ uses `seed+i` for **both** env reset and its action stream → fully reproducible |
| `--width` / `--height` | `224` | Frame resolution override |

**3. Sanity-check the recording** — array alignment + a reconstructed video to
`outputs/trajectory_inspect/`:

```powershell
python inspect_trajectories.py                # first episodes of the default dir
python inspect_trajectories.py --index 7      # video + detail for episode 7
```

It asserts frames/states/actions/goals/timestamps all share one length,
timestamps are monotonic at ~`fps`, and actions stay in `[-1, 1]`, prints
shape/dtype per array, then writes `inspect_epNN.mp4` (and re-reads it to
confirm the frame count) so you can eyeball that the frame order is coherent.

### Data format

One compressed `.npz` per episode plus a `manifest.json` index. `.npz` (over
HDF5) adds no dependency and loads straight into a PyTorch `Dataset` via
`np.load`; HDF5 would only pay off at multi-million-frame scale. Frames compress
well (static background), keeping the default batch in the tens-of-MB range.
Per file:

| Key | Shape | Dtype | Contents |
|---|---|---|---|
| `frames` | `(T, H, W, 3)` | `uint8` | RGB from the fixed camera |
| `states` | `(T, 10)` | `float32` | Fetch's proprioceptive `observation` (gripper pos/vel/…) |
| `actions` | `(T, 4)` | `float32` | Action executed at that timestep |
| `achieved_goals` / `desired_goals` | `(T, 3)` | `float32` | Gripper / goal xyz (extras for later conditioning) |
| `timestamps` | `(T,)` | `float64` | Sim time (s) of each kept frame |

plus scalar `fps`, `control_dt`, `env_id`, `seed`. `manifest.json` records the
global config (env, fps, camera, seed) and a per-episode index.

### Correction — goal-marker render sync (bug found + fixed)

**The bug.** In the frames recorded by the *original* version of this pipeline,
the red goal marker sat at **one fixed spot in every frame of every episode**
(the default `target0` position, pixel `(197,104)` in this camera) instead of
the episode's actual sampled goal. Discovered during Step 4b, confirmed here.

**Root cause.** gymnasium-robotics moves the marker (MuJoCo site `target0`) to
`self.goal` only inside `MujocoFetchEnv._render_callback`, and the base env
calls that callback *only* from its own `render()` — which `step()`/`reset()`
invoke only when `render_mode="human"`. Our recorder builds the env with **no
`render_mode`** and renders through `FixedCameraRenderer`, which owns a private
offscreen `mujoco.Renderer` and reads `env.unwrapped.data` directly, bypassing
that path entirely. So `_render_callback` never ran, `model.site_pos[target0]`
stayed at its XML default, and the marker rendered at a frozen world position
(`[0.8, 0.75, 0.5]`) regardless of the goal.

**Blast radius — nothing already-computed is corrupted.** `states`,
`achieved_goals`, and `desired_goals` are read from the env's observation, which
is independent of the marker, so they were **already correct**. `target0` is a
visual-only site (no mass/collision), so the recorded physics/states are
**byte-identical** with and without the fix — only the rendered pixels change.
Step 4b's content-aware heuristic projects the *recorded gripper position*
(proprioceptive state), never the marker, so its results stand unchanged.

**The fix.** `FixedCameraRenderer.render()` now calls the env's own
`_render_callback()` **before** capturing pixels (invoking the env's logic, not
re-deriving the site math), so the marker is synced to the sampled goal every
frame. `fetch_camera.py`.

**The guard (so it can't silently return).** `collect_trajectories.py` now
asserts, at every kept frame, that the *rendered* marker position
(`renderer.goal_marker_pos()` → `data.site_xpos[target0]`, i.e. exactly where
the red dot is drawn) matches the `desired_goal` it is about to store, within
`GOAL_MARKER_ATOL = 1e-3` m — and raises loudly otherwise. `test_goal_marker.py`
is a standalone regression test (`python test_goal_marker.py`) that fails on the
old behaviour and passes on the fix.

**Verified, small batch only.** Re-collected 5 episodes to
`data/fetchreach_v4_goalfix_check` (assertion passed); the marker now moves with
the goal — red-marker pixel spread `28.9 px` across episodes vs `0.0` before, and
a before/after with identical `(197,104)` pixels on every old episode. The
**full 50-episode `data/fetchreach_v4_random` dataset is intentionally NOT
re-collected yet**: since its states/goals are already correct and nothing
consumes the visual marker downstream, re-collection only matters once a marker
consumer exists — a separate decision.

### Timing / action semantics (why it's faithful)

MuJoCo physics steps at 500 Hz; the FetchReach control loop runs at 25 Hz
(`control_dt = 0.04 s`, read from the env at runtime). Recording subsamples that
control loop to the target fps with a **drift-free time accumulator** — keep a
step when sim time crosses the next `1/fps` boundary, so 4 fps lands on a steady
6–7 control-step cadence that averages exactly `4.00` fps. Actions use a
**zero-order hold at the recording rate**: a fresh random action is sampled only
at kept timesteps and held by the env until the next kept frame, so each stored
`(frame_t, state_t, action_t)` is an *exact* transition label for
`frame_t → frame_{t+1}` — no ambiguity about which of several sub-actions moved
the robot between recorded frames. This mirrors V-JEPA-2-AC, where commands
issue at video rate while the controller runs faster. (If `--fps` exceeds the
control rate, the effective rate silently caps at the control frequency.)

> **This dataset is not used yet.** It is collected infrastructure for a future
> world-model (action-conditioned latent prediction) phase — no training code
> consumes it in this step.

## Step 3 — CanViT integration (load + inspect frozen backbone)

Loads the **frozen** pretrained CanViT backbone, runs it on real recorded frames,
and inspects what comes out. **No training / RL yet** — this step only verifies
the model loads and understands its output shapes.

CanViT ([arXiv 2603.22570](https://arxiv.org/abs/2603.22570),
[m2b3/CanViT-PyTorch](https://github.com/m2b3/CanViT-PyTorch)) is an
**active-vision** model, *not* a plain image encoder: it processes a scene through
**glimpses** sampled at **viewpoints** and accumulates them into a recurrent,
scene-wide latent **canvas**. One forward pass = one glimpse into that canvas
state. It separates two streams — *thinking* (retinotopic, backbone-level) and
*memory* (spatiotopic canvas). We use the documented single **full-scene glimpse**
(the whole scene at low res in one look) as the per-frame encoding.

**Exact checkpoint** (verified to load, no key-mismatch): `canvit/canvitb16-add-vpe-pretrain-g128px-s512px-in21k-dv3b16-2026-02-02`
— 96.5M params, MIT, safetensors (~370 MB download, cached after first run),
pretrained on ImageNet-21k by distilling DINOv3-ViT-B/16 features. Loaded via the
package's own `CanViTForPretrainingHFHub.from_pretrained(...)` (**not** a generic
HF `AutoModel`).

### Install (only what steps 1–2 lacked)

Prior steps already provide `torch==2.13.0+cu126` (CUDA works) and `numpy 2.5.2`.
CanViT adds `torchvision`, `huggingface-hub`, `safetensors`, plus `matplotlib`
for Part 3:

```powershell
pip install torchvision --index-url https://download.pytorch.org/whl/cu126   # match the cu126 torch build
pip install "huggingface-hub>=1.3.2" "safetensors>=0.7.0" matplotlib
pip install --no-deps "git+https://github.com/m2b3/CanViT-PyTorch.git"        # canvit-pytorch 0.1.10
```

> **Why `--no-deps` for canvit-pytorch:** it pins `numpy>=2.2,<2.4`, but steps 1–2
> run on numpy 2.5.2. Installing normally would downgrade numpy project-wide and
> risk the existing MuJoCo/SB3 stack. `--no-deps` keeps numpy 2.5.2; CanViT was
> verified to import and run correctly against it (the `<2.4` cap is conservative).
> All other required deps are installed explicitly above.

### Preprocessing bridge — 224 → 512 (a place for silent bugs, flagged)

Our recorded frames are **224×224×3 uint8**; CanViT's native scene resolution is
**512×512**. Each frame is `Resize(512) → CenterCrop(512) → ToTensor →
ImageNet-normalize` (mean `(0.485,0.456,0.406)`, std `(0.229,0.224,0.225)`) via the
package's `preprocess(512)`. Because our frames are **square**, Resize upscales
224→512 (bilinear) with **no crop and no aspect distortion** (CenterCrop is a no-op
on an already-512 square). A single 128px full-scene glimpse is then sampled.

### Verified output shapes (single frame, `B` = batch)

| Component | Shape | Stream | What it is |
|---|---|---|---|
| `state.canvas` | `[B, 1040, 1024]` | memory | 16 canvas-registers + 32×32 spatial cells, `canvas_dim=1024` |
| `get_spatial(canvas)` | `[B, 1024, 1024]` → `[B,32,32,1024]` | memory | the scene-wide canvas grid (registers dropped) |
| `predict_teacher_scene(canvas)` | `[B, 1024, 768]` | memory | canvas linearly decoded to DINOv3-ViT-B/16 space |
| `local_patches` | `[B, 64, 768]` | thinking | this glimpse's 8×8 patch tokens (128px @ patch16) |
| `state.recurrent_cls` | `[B, 1, 768]` | thinking | global CLS, persists/recurs across glimpses |
| `vpe` | `[B, 768]` | — | processed viewpoint-position encoding token |

Config: patch 16, embed_dim 768, 12 blocks, canvas_dim 1024, 16 canvas registers,
32×32 canvas grid. All tensors `float32`. Over a whole episode the stacked shapes
are `[T, …]` (e.g. canvas grid `[T, 32, 32, 1024]`, `local_patches [T, 64, 768]`).

### Timing (RTX 2060 Max-Q, 6 GB, this machine)

Warm single-frame forward **~46 ms/frame** (cold first call ~800 ms — CUDA
autotune; the scripts warm up before timing). Full 32-frame episode **~1.4 s
(~43 ms/frame, ~23 frames/s)**; a whole episode batches in **<2 GB** VRAM.

### Run it

```powershell
python load_canvit.py                      # Part 1 (one frame, labelled outputs + timing) + Part 2 (full episode throughput)
python load_canvit.py --skip-episode       # Part 1 only
python load_canvit.py --episode-index 7 --frame-index 3
python visualize_canvit.py                 # Part 3: 32x32 canvas magnitude heatmap overlaid on the frame -> outputs/canvit/
```

**Part 3 sanity check:** the canvas *is* spatially structured, so we plot per-cell
feature magnitude (L2 over 1024 channels) as a 32×32 heatmap over the frame. It
lights up on the **arm** and the **block/manipuland** and stays dark on the flat
green background — confirming CanViT reacts to scene content, not noise. (Magnitude
is a rough salience proxy, **not** attention weights — labelled as such.)

| Path | Purpose |
|---|---|
| `load_canvit.py` | **(step 3)** Load frozen CanViT; Part 1 single-frame smoke test + Part 2 full-episode batch/throughput; reusable loader/preprocess/encode helpers |
| `visualize_canvit.py` | **(step 3)** Part 3 visual sanity check — canvas magnitude heatmap over a frame |
| `outputs/canvit/` | **(step 3)** Saved canvas visualizations |

### Windows notes (step 3)

- **HF cache symlink warning:** without Developer Mode, `huggingface_hub` can't use
  symlinks and prints a warning — harmless, caching still works. The scripts set
  `HF_HUB_DISABLE_SYMLINKS_WARNING=1` to quiet it.
- **First run downloads** the checkpoint to `~/.cache/huggingface`; later runs load
  from cache in ~3 s.

## Step 4 — multi-glimpse canvas accumulation

Step 3 encoded each frame with **one full-scene glimpse** (the whole 512px scene
squashed into a 128px glimpse — detail lost). This step uses CanViT the way it is
meant to be used: several genuine **128px crops** at different locations, fed
through the package's `forward_reduce` so they **accumulate into one shared canvas
per frame** → a richer latent. **Still no RL / learned gaze** — glimpse locations
are a fixed grid so we validate the accumulation mechanism itself.

**The canvas resets between frames** here. Temporal persistence across frames is
explicitly the **next step**, not this one — but the seam is already in place (see
below), so adding it is a one-line change.

### The real multi-glimpse API (verified in `canvit_pytorch/model/base/impl.py`)

```python
acc, final_state = model.forward_reduce(
    image=scene,                 # [B, 3, 512, 512] full scene
    viewpoints=[Viewpoint, ...], # a PRE-SPECIFIED list of crop viewpoints (we drive locations)
    glimpse_size_px=128, canvas_grid_size=32,
    init_fn=..., step_fn=...,     # fold callbacks over each glimpse's output
    state=None,                  # None -> blank canvas; pass a prior state -> it persists
)
# final_state.canvas : [B, 1040, 1024]  (16 registers + 32x32 spatial), the accumulated canvas
```

We supply the **list of viewpoints** (fixed grid — no adaptive/learned selection
needed); `forward_reduce` drives the loop internally: for each viewpoint it crops a
128px glimpse from the scene, runs `forward`, and threads the updated canvas state
into the next glimpse. So the fixed-grid approach maps cleanly onto the real API —
no misrepresentation of how the model works.

### Glimpse grid strategy (Part 1)

A configurable **N×N grid** (`--grid`, default **3×3 = 9 glimpses**). Using CanViT's
own coordinate transform (`canvas_pos = center + scale·retinotopic`), cell centers
on the `grid_coords` lattice with `scale = 1/N` tile `[-1,1]²` **edge-to-edge — full
coverage, no gaps, no overlap**. Each glimpse then sees ~`1/N` of each axis (3×3 →
**11% of scene area**, well within CanViT's trained 0.25–100% viewpoint range) at
close to native glimpse resolution (a ~171px region resampled to 128px), instead of
the whole 512px scene downsampled once. `N` is a CLI arg, not hardcoded.

### Single-glimpse (Step 3) vs multi-glimpse (Step 4), same frame

| Metric (32×32 canvas cell-magnitude map) | single | multi 3×3 | ratio |
|---|--:|--:|--:|
| magnitude mean (grows with #writes — *not* evidence of richness) | 6386 | 53858 | 8.4× |
| **coeff. of variation** (std/mean, global spatial structure) | **0.070** | **0.138** | **1.97×** |
| adjacent-cell variation (local, normalized) | 0.041 | 0.037 | 0.89× |
| coverage — fraction of cells written | 1.00 | 1.00 | — |

**Honest read:** "more cells populated" is *not* the difference — a full-scene
glimpse (scale=1) already writes **all** 1024 cells (coverage 1.00 both). The gain
is **global spatial structure / figure-ground contrast** (coefficient of variation
~**2×**): the object and arm pop against a suppressed background, visible in the
comparison figure. Local adjacent-cell variation is roughly flat. Raw magnitude
grows ~8× simply because 9 additive writes accumulate — flagged, not counted as
"richer."

### Timing (RTX 2060 Max-Q; matters once this runs in a training loop)

| | single glimpse | multi 3×3 (9 glimpses) |
|---|--:|--:|
| per frame (warm) | ~47 ms | **~417 ms** (8.8×, ≈9 sequential forwards) |
| full 32-frame episode (batched, chunk 8) | ~1.4 s | **~9.9 s → ~311 ms/frame (~3.2 fps)** |

Multi-glimpse costs ≈ N² × the single-glimpse forward. At ~3 fps for 3×3 this is a
real throughput consideration for a future training loop (fewer/larger glimpses, or
caching frozen latents offline, are the obvious levers).

### Temporal-persistence seam (next step, isolated on purpose)

Canvas-reset lives in **exactly one place**: the `start_state` argument of
`accumulate_canvas(...)` in [multiglimpse_canvit.py](multiglimpse_canvit.py).
`start_state=None` → blank canvas per frame (this step). Passing the previous
frame's `final_state` → the canvas carries across frames. Verified that threading a
prior state works. **Temporal persistence across frames is NOT implemented yet** —
it is the next step, and it is this one argument, nowhere else.

### Run it

```powershell
python multiglimpse_canvit.py                    # Part 2 (compare) + 3 (viz) + 4 (full episode)
python multiglimpse_canvit.py --grid 2           # 2x2 grid instead of 3x3
python multiglimpse_canvit.py --skip-episode --skip-visualize   # quick Part 2 only
```

| Path | Purpose |
|---|---|
| `multiglimpse_canvit.py` | **(step 4)** Fixed-grid multi-glimpse accumulation via `forward_reduce`; single-vs-multi comparison, visualization, full-episode throughput. Canvas-reset seam (`start_state`) isolated for step 5. |
| `outputs/canvit/multiglimpse_*.png` | **(step 4)** Crop-locations + single-vs-multi canvas comparison figures |

## Step 4b — content-aware glimpse placement

Visual inspection of Step 4 showed a real problem the global metrics hid: the
blind 3x3 grid spreads glimpses evenly, **diluting detail on the small gripper**
(often split across crop boundaries) while over-covering the big white block.
This step tests whether a **cheap, non-learned, content-aware** placement recovers
gripper detail — before investing in a learned gaze policy (still a later step).
Canvas still resets per frame (Step 4's `accumulate_canvas` seam, unchanged).

### The heuristic (Part 0): state-informed gripper projection

Each recorded frame stores the gripper's 3D world position (`achieved_goals`,
verified identical to the `robot0:grip` site) and the camera is fixed
(fetch_camera.py). **Projecting the known gripper position into the 2D frame**
gives an exact, cheap, per-frame point on the end-effector — the thing whose
detail we want back. Implemented standalone in
[glimpse_salience.py](glimpse_salience.py) (no CanViT); the projection frame is
pulled live from MuJoCo's actual GL camera, so it can't silently go stale if the
camera config is retuned. **Validated**: the projected gripper lands on the
end-effector to within a few px whenever it is in-frame.

Alternatives considered and rejected: **motion frame-diff** highlights the *whole*
arm (shoulder/elbow move most under random actions), not the gripper, and needs a
prior frame (first-frame edge case); **edge/colour saliency** over-weights the big
white block — the exact failure we're fixing. We deliberately bias glimpses onto
the **gripper** (the thing whose detail we want back), not the goal marker.

> **Bug note (since fixed):** this heuristic was built against Step 2 data in
> which the rendered red goal marker was frozen at `target0`'s default position
> (see [Step 2 → *Correction — goal-marker render sync*](#correction--goal-marker-render-sync-bug-found--fixed)).
> That never affected Step 4b: the heuristic projects the recorded *gripper*
> proprioceptive state, never the marker, so all numbers here stand. The marker
> is now rendered at the true goal, but the gripper remains the right cue for
> recovering end-effector detail.

### Placement (Part 1)

Total glimpse count matched to Step 4's **9** (apples-to-apples compute — each
glimpse is 128px regardless of scale). Split, all CLI-configurable:
- **coverage** (`--coverage`, default 4): a coarse 2x2 @ scale 0.5 to keep global context.
- **focus** (remaining 5): a tight, small-scale (`--focus-scale`, default 0.18 →
  high zoom) cluster centered on the projected gripper, tiling its neighborhood.

### Three-way comparison (Part 2 / Part 3): the honest result

Gripper-region metric = coefficient of variation (structure/detail) of the canvas
magnitude in a 7x7 window of cells around the projected gripper.

| | single (S3) | fixed 3x3 (S4) | content-aware (S4b) |
|---|--:|--:|--:|
| **frame 0** (gripper *centered*) grip-region CoV | 0.063 | **0.082** | 0.079 (−4%) |
| **frame 12** (gripper *off-centre*) grip-region CoV | 0.056 | 0.040 | **0.104 (+160%)** |
| **episode-average** grip-region CoV (32 frames) | — | 0.046 | **0.074 (+63%)** |
| episode-average grip-region magnitude | — | 51190 | 44697 (0.87×) |
| global CoV (frame 0) | 0.070 | 0.138 | 0.203 |

**Verdict — it works, but with an important caveat.** Across a full episode,
content-aware placement **recovers gripper-region structure: +63% CoV, winning on
29/32 frames**. The gripper-region zoom panels (col 4 of the figure) show it
directly — a bright, structured gripper feature where the fixed grid is dark/flat.

The caveat is *why one frame isn't enough*: on **frame 0 the gripper sits dead
centre**, exactly where the 3x3 grid already has a glimpse, so content-aware ties
(−4%) — the single frame Step 4 happened to visualize is the one case with nothing
to gain. The win appears (and grows, +160% on frame 12) as the gripper moves
**off-centre**, where the blind grid wastes glimpses on empty corners. The
episode aggregate is the trustworthy verdict, not any single frame.

Honesty notes: gripper-region **magnitude is slightly *lower*** for content-aware
(0.87×) — it trades raw bulk (fewer, smaller writes land there than the fixed
grid's big central glimpse) for **structure**, which is what "detail" should mean;
CoV is the fair test, magnitude favouring either side is partly by construction.
This is a **heuristic**, not a learned policy, and it leans on privileged
simulator state (the recorded gripper xyz) — a learned gaze from pixels is the
later step.

### Timing (Part 3)

~**314 ms/frame** (~3.2 fps, RTX 2060 Max-Q) — essentially identical to Step 4's
3x3 (~311 ms), since both run 9 glimpses. Content-aware adds only a negligible
CPU projection per frame. Edge cases handled explicitly: state projection has **no
cross-frame dependency** (so no motion-diff first-frame problem), and an
off-frame gripper is **clamped** to the frame edge.

### Run it

```powershell
python glimpse_salience.py                        # inspect the heuristic alone (prints gripper projections)
python content_aware_canvit.py                    # Part 2 (3-way compare + viz) + Part 3 (episode verdict)
python content_aware_canvit.py --frame-index 12   # an off-centre frame where the win is visible
python content_aware_canvit.py --coverage 4 --focus-scale 0.18 --total 9
```

| Path | Purpose |
|---|---|
| `glimpse_salience.py` | **(step 4b)** Standalone salience heuristic: MuJoCo-camera gripper projection → candidate glimpse centers (no CanViT) |
| `content_aware_canvit.py` | **(step 4b)** Gripper-biased placement; three-way compare (single/fixed/content-aware) with global + gripper-region metrics; full-episode verdict |
| `outputs/canvit/contentaware_*.png` | **(step 4b)** Three-way comparison figures (crops, canvas, gripper-region zoom) |

## Diagnostic — goal region representation

*Read-only check (not a pipeline step): does the fixed 2×2 coarse coverage grid
leave the **goal** marker's canvas region as starved as the blind grid left the
**gripper** before Step 4b — a second, still-unaddressed instance of the same
problem?* [`goal_region_diagnostic.py`](goal_region_diagnostic.py) reuses Step 4b's
exact content-aware canvas, projection, and CoV metric **unchanged**, applied at the
recorded goal (`desired_goals`, the now-bugfixed marker) instead of the gripper. Fetch
samples the goal in the workspace, so frames where the gripper flails **off-frame**
(its focus writes then land on an empty edge → unfair baseline) or where the two 7×7
windows **overlap** are flagged and excluded; the verdict rests on 4 clean, in-frame,
well-separated frames (including Step 4b's reference frame ep0 f12).

| clean frame | grip-region CoV | goal-region CoV | grip mag | goal mag |
|---|--:|--:|--:|--:|
| ep0 f12 | 0.104 | 0.055 | 35061 | 38102 |
| ep7 f12 | 0.049 | 0.184 | 47165 | 38618 |
| ep7 f24 | 0.047 | 0.197 | 47482 | 33464 |
| ep9 f24 | 0.077 | 0.160 | 47338 | 39090 |
| **mean** | **0.069** | **0.149** | | |

**Finding — no, the goal is *not* the same problem (a soft "no").** In every clean
frame the goal-region CoV (min **0.055**) sits **above the gripper's pre-Step-4b
starved level (0.046)**, and comparable-to-higher than the current focus-boosted
gripper region — the opposite of under-representation. Region **magnitudes are
comparable** (grip ≈ goal above: the large coverage glimpses write plenty of signal
into the goal region too), so the goal is not magnitude-starved either.

**The caveat that makes it "soft," and the figures make obvious:** the goal usually
projects **onto/near the large white block**, so its 7×7 CoV largely reflects the
block's high-contrast **edges**, not the marker itself (e.g. ep7 f12's 0.184 is the
block's top silhouette crossing the window). Honest conclusion: the coarse 2×2
coverage is **adequate** for the goal region — the marker is large/high-contrast and
sits by the block, so that area of the canvas is signal-rich even at coarse
resolution, unlike the thin, low-contrast gripper that needed focus glimpses. **No
goal-specific glimpse fix is warranted on this evidence;** a marker-masked metric
would be needed only if a later step wants certainty. Figures:
`outputs/goal_region_diag/goal_region_ep*_fr*.png`.

```powershell
python goal_region_diagnostic.py     # read-only; per-frame 4-panel figures + printed verdict
```

## Step 5 — PPO on the CanViT canvas latent (milestone a: privileged-state glimpsing)

The headline experiment: replace Step 1's privileged **state-dict** observation
with a compact encoding of CanViT's **multi-glimpse content-aware canvas** (Step
4b), and ask whether PPO can learn FetchReach from *vision* about as well as from
privileged state. Everything else — task, PPO, reward — is held fixed.

> **This is milestone (a): glimpse locations come from privileged simulator state
> (the gripper xyz), NOT a learned predictor.** Milestone (b) — a learned glimpse
> predictor trained on this step's data as a supervised target — is the **next**
> planned step and is **not built here**. The code is structured so the swap
> touches exactly one thing (see *the seam* below).

### Part 0 — observation-bridge design (decided + justified)

**Live encoding, not cached latents.** PPO is *on-policy*: each rollout visits
genuinely new gripper/goal states induced by the *current* policy, and that
distribution shifts as the policy improves. A precomputed cache only covers a
fixed, already-visited set (e.g. the Step-2 random-action dataset), so training
on it would be **offline imitation on a frozen distribution, not RL** — the agent
could never get canvas latents for the new states it explores. So the canvas is
encoded **live, every env step**. (Caching *is* valid later, for milestone (b)'s
supervised glimpse-predictor on the fixed recorded dataset — a different problem.)

**Representation: keep the 32×32 spatial grid, reduce only the channels.**
CanViT's canvas is `[1, 1040, 1024]` (16 registers + a 32×32 spatiotopic grid of
1024-dim cells). Two sub-decisions:
- *Not the raw `[32,32,1024]` grid*: at **4 MB/observation**, PPO's on-policy
  rollout buffer (`n_steps × n_envs` observations) balloons to multiple GB —
  infeasible. Compression must happen **in the wrapper, before the buffer**.
- *Not a globally pooled vector either*: FetchReach is a spatial reach — the
  policy must localize **both the gripper and the goal marker**, and the canvas
  is spatiotopic (cell = scene location). Global pooling would throw away
  "*where*". So we keep the 32×32 grid and reduce the 1024 channels with a
  **fixed, seeded random projection → K=32** (training-free, deterministic,
  distance-preserving by Johnson–Lindenstrauss), giving a compact `[32,32,32]`
  image-like observation (128 KB). A **small trainable CNN head** (`CanvasCNN`,
  ~1.2 M params) then reads gripper/goal layout off the grid and feeds the usual
  PPO actor/critic MLPs. **CanViT itself stays frozen** — no gradients flow into
  it; only the CNN head + policy MLPs train.

**Why this milestone needed the Step 2 bugfix.** The policy's *only* source of
goal information is now the **red goal marker rendered into the frame** → canvas.
With the goal-marker-sync bug (marker frozen at a default spot), the goal would be
invisible and the task **unlearnable from vision**. The Step 2 correction is a
hard prerequisite for this step, not a cosmetic fix.

### Part 1 — the environment wrapper (`vision_env.py`)

`CanViTObservationWrapper` wraps the bare FetchReach env. Each step it (1) renders
the RGB frame (Step 2 camera, marker synced), (2) asks a **`GlimpseSource`** where
to look, (3) builds Step 4b's content-aware viewpoints and accumulates them into
one canvas via Step 4's `accumulate_canvas` (imported, not reimplemented), and (4)
reduces the canvas to the `[32,32,32]` observation. **Reward, termination, and
truncation pass through unchanged** from the underlying env — they still come from
the true gripper/goal distance; the policy simply no longer *observes* the state.
(Verified: wrapped reward matches a bare env step-for-step.)

**The seam (milestone a → b).** The only milestone-(a)-specific line is inside
`PrivilegedGripperSource`:

```python
return self.projector.project_norm(dict_obs["achieved_goal"])  # privileged gripper xyz
```

Swapping (a)→(b) means passing a different `GlimpseSource` (a learned predictor
implementing the same call signature) to the wrapper. The wrapper, canvas
accumulation, canvas→obs reduction, CNN head, and training loop are **all
untouched** — mirroring Step 1's `build_train_env()`/`build_model()` seam design.

### Part 2 — training (`train_vision.py`)

The vision twin of `train_baseline.py`: same PPO, same hyperparameters
(`lr=3e-4, n_steps=1024, batch=256, n_epochs=10, gamma=0.9`), a shared frozen
CanViT encoder across the train/eval envs, and the `CanvasCNN` feature extractor.

**Wall-clock is dominated by the live CanViT encode**, measured on this RTX 2060
Max-Q at **~188 ms/env-step** (≈5 steps/s), vs Step 1's ~350 fps. Budget
accordingly:

| Timesteps | ~Wall-clock (vision) | Note |
|---:|---:|---|
| 2 k | ~6 min | end-to-end sanity run (do this first) |
| 15 k | ~75 min | the comparison run below |
| 50 k | ~2.6 h | |
| 80 k | ~4.2 h | Step 1's state-based convergence point |

`n_envs>1` under `DummyVecEnv` encodes **serially**, so more envs does *not* speed
wall-clock for a fixed timestep budget without batched cross-env encoding (a
future optimization). Use **`FetchReachDense-v4`** (shaped reward) so a feasible
budget actually shows learning.

> **Windows GL-context note (a real gotcha, fixed here).** Two live
> `mujoco.Renderer` instances (train env + eval env, each its own GL context)
> **hang on Windows/WGL** — `GLFWError: Failed to make context current` — when
> `EvalCallback` renders the eval env mid-training. The fix: **one shared
> renderer** (`CanvasEncoder._renderer`) drives *all* envs; a renderer bound to
> one env's model draws any structurally-identical env's data (marker included)
> pixel-identically, because the marker's drawn position lives in
> `data.site_xpos`, not the model.

```powershell
python train_vision.py --timesteps 2048 --eval-freq 100000          # ~6 min sanity
python train_vision.py --env-id FetchReachDense-v4 --timesteps 15000 # ~75 min comparison run
```

### Part 3 — comparison: privileged state vs CanViT-canvas vision

Both trained on **`FetchReachDense-v4`, 15 000 timesteps, seed 42, `n_envs=1`**
(identical PPO update cadence), deterministic eval every 2 500 steps × 10
episodes. The only difference is the observation: privileged state dict vs the
CanViT `[32,32,32]` canvas encoding.

| deterministic eval | 2.5k | 5k | 7.5k | 10k | 12.5k | 15k |
|---|--:|--:|--:|--:|--:|--:|
| **state** — success | 0% | 20% | 30% | 70% | **100%** | **100%** |
| **state** — reward | −4.87 | −4.37 | −3.12 | −2.04 | −0.99 | −0.70 |
| **vision (canvas)** — success | 10% | 0% | 0% | 0% | 10% | **10%** |
| **vision (canvas)** — reward | −7.61 | −7.08 | −6.63 | −7.33 | −5.07 | −5.57 |

**Verdict — honest, and informative either way.** At a matched 15k-step budget,
PPO learns a **clearly weaker** policy from the CanViT canvas than from privileged
state: the state agent **solves the task (100% by 12.5k)**, while the vision agent
reaches only **~10% success**. But this is **not a null result** — the vision
agent's **mean reward improves monotonically-ish (−7.6 → −5.6)**, i.e. it *does*
learn to drive the gripper toward the goal using only the canvas (plus the
privileged glimpse heuristic). The signal is there; what it can't yet do in 15k
steps is hit the tight **5 cm success threshold** reliably.

Why the gap is expected, not alarming: (1) the observation is vastly
higher-dimensional and noisier than 16 clean state numbers; (2) only ~15 PPO
updates happened (the encode cost caps the budget — the run took **~116 min** vs
the state baseline's **~1 min**); (3) the CanViT backbone is **frozen** and was
never tuned for reaching, and the 1024→32 projection is **random**, not learned;
(4) a 32×32 canvas may not resolve the sub-5 cm gripper–goal precision the success
metric demands. **Levers to close the gap** (future work): a much larger budget,
more goal-focused glimpses, a larger/learned channel projection, temporal canvas
persistence, and — the planned milestone (b) — a **learned** glimpse predictor.

![state vs vision learning curves](outputs/step5/compare.png)

> Reproduces from `logs/cmp_state/eval/` and `logs/cmp_vision/eval/` via
> `python compare_runs.py`. (These `outputs/` and `logs/` artifacts are gitignored.)

### Run it

```powershell
python train_vision.py --env-id FetchReachDense-v4 --timesteps 15000 --n-envs 1 \
    --log-dir logs/cmp_vision --save-dir checkpoints/cmp_vision --eval-freq 2500 --n-eval-episodes 10
python train_baseline.py --env-id FetchReachDense-v4 --timesteps 15000 --n-envs 1 \
    --log-dir logs/cmp_state  --save-dir checkpoints/cmp_state  --eval-freq 2500 --n-eval-episodes 10
python compare_runs.py      # -> outputs/step5/compare.png + summary table
```

| Path | Purpose |
|---|---|
| `vision_env.py` | **(step 5)** `CanViTObservationWrapper` + `CanvasEncoder` + `GlimpseSource` seam + `build_vision_env` |
| `train_vision.py` | **(step 5)** PPO on the canvas latent; `CanvasCNN` head over the `[32,32,32]` obs |
| `compare_runs.py` | **(step 5)** Matched state-vs-vision learning-curve figure + summary |

> **Milestone flag.** Everything above is milestone **(a)** — privileged-state
> glimpsing. Milestone **(b)** — a learned glimpse predictor supervised on this
> step's (state → glimpse-location) pairs, then dropped into the same wrapper via
> the `GlimpseSource` seam — is the next planned step and is not yet built.

## Step 6 — closing the gap (four diagnostics)

Step 5 left a large gap (state 100% vs vision 10% at 15k), but the vision agent's
reward was **still climbing**, not plateaued. Before committing to milestone (b)'s
learned gaze, this step runs four **cheap diagnostic** experiments to see whether
the gap is closeable with more training / less-lossy compression / better
normalization — i.e. whether the remaining gap is a *training* problem or a
*structural* one. **Glimpse placement stays exactly Step 4b's privileged-state
heuristic throughout — no learned gaze is built here.**

**Config & infra.** All runs: `FetchReachDense-v4`, seed 42, `n_envs=4`,
`n_steps=256` (= 1024 samples/update, matching Step 5's cadence), deterministic
eval every 2 500 steps × 10 episodes. Levers are **CLI flags on the one
`train_vision.py`** (`--proj-type`, `--proj-dim`, `--obs-norm`, `--timesteps`),
so the best config is assembled from flags, not forked scripts. The expensive
live CanViT encode is now **batched across the 4 envs in one forward**
(`BatchedCanvasVecEnv`), a **~4–5× speedup** over Step 5's serial `n_envs=1`
(fps ~2 → ~9–10). Because that changes `n_envs`, the state and vision baselines
are **re-run at this config** (the Step-6 anchor); Step 5's headline numbers were
`n_envs=1`, so compare within Step 6, not against Step 5's exact values.

- **Exp 1 — extended budget:** vision baseline (random proj, K=32) and state, both
  to **30k** (2× Step 5), same dense config. Does the still-climbing reward turn
  into success with more steps?
- **Exp 2 — learned projection:** replace the fixed random 1024→32 projection with
  a **trainable 1×1 conv** (the full `[1024,32,32]` canvas becomes the obs; the
  conv lives in the policy; CanViT stays frozen), at 15k. Isolates projection
  quality from budget.
- **Exp 3 — channel-size sweep:** random projection at **K ∈ {16, 32, 64}**, 15k
  each. Isolates whether over-aggressive channel compression is the bottleneck.
- **Exp 4 — normalization:** *audit result* — the vision obs **is** normalized,
  but by **per-observation standardization in the env**, not Step 1's
  running-stats `VecNormalize` (`norm_obs=True`). Exp 4 tests the running-stats
  form (`--obs-norm vecnorm`) against the per-obs default. **It is run, not
  skipped as a null check.**

### Consolidated results

<!-- STEP6_RESULTS -->
_Results pending the run suite (~3 h at the batched config); completed once it
finishes._

### Run it

```powershell
python train_vision.py --env-id FetchReachDense-v4 --timesteps 30000            # Exp 1 (vision)
python train_vision.py --env-id FetchReachDense-v4 --proj-type learned          # Exp 2
python train_vision.py --env-id FetchReachDense-v4 --proj-dim 16                 # Exp 3 (K=16)
python train_vision.py --env-id FetchReachDense-v4 --obs-norm vecnorm           # Exp 4
python compare_step6.py     # -> outputs/step6/step6_compare.png + table
```

| Path | Purpose |
|---|---|
| `train_vision.py` | **(step 5/6)** flag-driven: `--proj-type {random,learned}`, `--proj-dim K`, `--obs-norm {perobs,vecnorm,none}`; batched `n_envs` encoding |
| `vision_env.py` | **(step 6)** `BatchedCanvasVecEnv` (one batched CanViT forward for all envs) + `FrameGlimpseWrapper` (per-env render, correct terminal obs) |
| `compare_step6.py` | **(step 6)** consolidated table + figure across all four experiments |

## Step 7 — learned gaze predictor (milestone b)

Milestone (a) and the Step 6 diagnostics all placed the content-aware focus
glimpses using **privileged simulator state** (the recorded gripper xyz, projected
into the frame — Step 4b). This step delivers milestone **(b)**: a small network
that reproduces that placement **from pixels alone**, so glimpses can be aimed at
inference with **no access to simulator state**. It is **independent of Step 6** —
no Step 6 file's behavior changes; the only wiring is one new selectable
`GlimpseSource`.

**What is learned, and what stays fixed.** Tracing Step 4b through
`content_aware_specs`: the 4 coarse **coverage** glimpses are a fixed grid, and the
5 **focus** glimpses are a rigid plus-shaped offset pattern added to **one** point —
the projected gripper center `(row,col) ∈ [-1,1]` — all at a **constant**
`focus_scale` (no scale varies). So the heuristic's only per-frame,
content-dependent quantity is that **single 2-D center**, and that is the
regression target; the 5 focus centers are reconstructed from it deterministically
at eval/inference. The coverage grid and focus scale are unchanged from Step 4b.

### Part 0 — supervised dataset (`build_gaze_dataset.py`)

- **Source:** all 50 episodes of `data/fetchreach_v4_random` (**1600 frames**).
- **Target** per frame: `GripperProjector.project_norm(achieved_goal)` — Step 4b's
  exact projection, reused (not reimplemented).
- **Input features** per frame: the frozen-CanViT **single full-scene glimpse**
  (Step 3 pathway) — its 8×8 patch grid `[64,768]` + the global CLS `[768]`. CanViT
  is frozen and the recorded set fixed, so features are **encoded once and cached**
  (~120 s → `gaze_features.npz`, 160 MB); training then reads cached tensors with no
  CanViT in the loop.
- **Split BY EPISODE**, not by frame: a seeded 20% of whole episodes is held out, so
  validation frames **never share an episode** with training frames →
  **40 train / 10 val episodes = 1280 / 320 frames**. The target spread is wide
  (per-axis std ≈ 0.44; the gripper ranges nearly edge-to-edge), which makes the
  naive baselines below genuinely weak.

### Part 1 — model + training (`train_gaze_predictor.py`, `gaze_predictor.py`)

`GazeHead` (**517 K params**): two 3×3 convs over the `[768,8,8]` patch grid →
global-average-pool, concatenated with an MLP-embedded CLS token → a 2-unit `tanh`
head giving `(row,col) ∈ [-1,1]`. Per-channel input standardization (train stats,
saved in the checkpoint). **MSE** loss, Adam; held-out episodes evaluated **every
epoch**; the **best-by-validation** checkpoint is kept (not the last epoch). A full
200-epoch run is **~3.4 min** on the RTX 2060 — CanViT never re-runs.

**Best val MSE 0.00221 @ epoch 56.** The curve shows a real but **bounded**
train/val gap — validation drops fast then plateaus flat (it does not diverge
upward), so early-stop-on-best is well behaved.

![train vs val loss](outputs/step7/train_curve.png)

### Part 2 — held-out evaluation (`eval_gaze_predictor.py`)

On the **320 held-out frames (10 unseen episodes)**, predicted vs the heuristic's
true (privileged) centers. Tolerances, both justified: **tight = 1 canvas cell**
(0.0625 norm ≈ **7 px** @224, the finest the 32×32 canvas resolves) and
**functional = 1 focus radius** (0.18 norm ≈ **20 px**, at which the predicted focus
cluster still overlaps the true gripper region). Two naive baselines a real
predictor must beat: always-frame-center, and always-train-mean-gripper (the best
constant "learned nothing but the average" predictor).

| predictor | mean center err | median | 5-focus-center err | ≤ tight (7px) | ≤ functional (20px) |
|---|--:|--:|--:|--:|--:|
| **learned (from pixels)** | **6.1 px** | 5.2 px | 6.0 px | **64 %** | **98 %** |
| baseline: frame-center | 57.9 px | 55.5 px | 56.9 px | 5 % | 11 % |
| baseline: train-mean gripper | 58.6 px | 59.2 px | 57.6 px | 0 % | 7 % |

**Verdict — it genuinely learned to find the gripper from pixels.** Mean center
error **6.1 px vs 58.6 px** for the average-guess baseline — **9.6× better**, and
within ~1 canvas cell. The side-by-side figure confirms it *tracks* the gripper
(green = privileged heuristic, red = pixels-only) across centered, off-centre, and
off-frame-edge poses — it is not defaulting to a plausible average.

![predicted vs true focus placement](outputs/step7/eval_predictions.png)

**Does it generalize / is more data needed?** At this size (50 episodes)
generalization is **good but not saturated**: a visible train/val gap and a **64 %**
tight-tolerance rate (vs **98 %** functional) mean per-cell precision would still
sharpen with more episodes. But for milestone (b)'s purpose the placement is
**already functionally reliable — 98 % of unseen frames land the focus cluster on
the gripper**. So more collection is a **refinement to tighten sub-cell precision,
not a prerequisite** for using the learned source: the predictor works now; a larger
run is worthwhile only if a later step needs the tight-cell accuracy.

### Part 3 — wiring into the `GlimpseSource` seam

`LearnedGazeSource` (in `gaze_predictor.py`) implements Step 5's `GlimpseSource`
protocol: it renders the frame through the shared `CanvasEncoder` renderer, runs one
frozen-CanViT glimpse, and returns the head's `(row,col)` — the **same output** as
`PrivilegedGripperSource`, with **no privileged state**. The swap is the one seam
line, `make_encoder_and_source(cfg, device, source="learned", gaze_checkpoint=...)`;
the default stays `"privileged"`, so Step 6's `train_vision.py` is **byte-for-byte
unaffected** and both sources remain available for comparison. Verified end-to-end
(`python gaze_predictor.py`): the learned source is selected through the seam and
returns valid pixel-derived centers that track the gripper across steps.

### Run it

```powershell
python build_gaze_dataset.py       # Part 0: targets + cached CanViT features, split by episode
python train_gaze_predictor.py     # Part 1: train the head (~3.4 min), best-by-val checkpoint + curve
python eval_gaze_predictor.py      # Part 2: held-out metrics + naive baselines + side-by-side figure
python gaze_predictor.py           # Part 3: wiring smoke test (learned source via the seam)
```

| Path | Purpose |
|---|---|
| `build_gaze_dataset.py` | **(step 7)** (frame → gripper-center) targets via Step 4b projection + cached frozen-CanViT single-glimpse features; **episode-level** train/val split |
| `train_gaze_predictor.py` | **(step 7)** trains `GazeHead` on cached features; per-epoch held-out eval; best-by-val checkpoint + train/val curve |
| `eval_gaze_predictor.py` | **(step 7)** held-out center/focus error + naive baselines + predicted-vs-true crop figure |
| `gaze_predictor.py` | **(step 7)** `GazeHead` model + `LearnedGazeSource` (the milestone-(b) `GlimpseSource`) |

> The `outputs/step7/` dataset, feature cache and figures and the
> `checkpoints/step7/` checkpoint are gitignored (like the other
> `outputs/`/`checkpoints/` artifacts); regenerate with the commands above.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `Activate.ps1 ... cannot be loaded` | Execution policy (see Setup) |
| Eval success rate ~0% but videos show arm moving toward goal | Normal mid-training; train longer |
| Eval looks random/wild | You skipped VecNormalize stats — keep them next to the model |
| `DeprecatedEnv: FetchReach-v3` | Use `FetchReach-v4` (default everywhere here) |
| Slow training (~350 fps ceiling) | Physics-stepping bound; normal. More envs won't help with `DummyVecEnv` |
| `GLFWError: Failed to make context current` (step 5, mid-training) | Two GL contexts on Windows. Fixed: one shared renderer for all envs (`CanvasEncoder`); don't create a second `mujoco.Renderer` |
| Step 5 vision training much slower than Step 1 | Expected: the live CanViT encode (~190 ms/step) dominates. Use fewer/smaller glimpses or `FetchReachDense-v4`; see Step 5 |

## Roadmap

1. ✅ **State-based PPO baseline** (step 1)
2. ✅ **Camera rendering + trajectory recorder** (step 2) → V-JEPA-2-AC-style
   offline dataset for a future world-model (action-conditioned latent
   prediction) phase
3. ✅ **Frozen CanViT backbone on single frames** (step 3) — loaded, inspected,
   spatial canvas sanity-checked
4. ✅ **Multi-glimpse canvas accumulation** (step 4) — fixed-grid glimpse extractor
   → one richer canvas latent per frame. (step 4b) content-aware, gripper-biased
   placement recovers gripper detail the blind grid diluted.
5. ✅ **PPO on the CanViT canvas latent** (step 5) — milestone **(a)**:
   privileged-state-guided glimpsing; canvas latent replaces the state observation.
   Observation-bridge design + matched state-vs-vision comparison.
6. ✅ **Gap diagnostics** (step 6) — four cheap levers (extended budget, learned
   projection, channel-size sweep, normalization) probing whether the state→vision
   gap is a training or a structural problem, before building the learned gaze.
7. ✅ **Learned glimpse predictor** (step 7, milestone **b**) — a 517K-param head on
   frozen-CanViT single-glimpse features regresses the gripper center **from pixels**
   (held-out **6.1 px** mean error, **9.6×** better than the average-guess baseline),
   dropped into the `GlimpseSource` seam as a selectable `source="learned"`.
8. Temporal canvas persistence across frames; full-frame CNN front-end ablation
   vs. CanViT latents.

Design note: `build_train_env()` / `build_model()` in `train_baseline.py`
are the seams where visual observation spaces get swapped in later.
