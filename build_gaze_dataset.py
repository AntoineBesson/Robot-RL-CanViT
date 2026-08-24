r"""Step 7 (milestone b), Part 0: build the supervised gaze dataset.

Milestone (a) placed the content-aware focus glimpses using PRIVILEGED simulator
state (the recorded gripper xyz, projected into the frame -- Step 4b). Milestone
(b) learns to reproduce that placement from PIXELS ALONE. This script builds the
supervised dataset for that: for every recorded frame it computes the target the
Step 4b heuristic would choose and caches the frozen-CanViT features the predictor
will regress from.

What the heuristic actually chooses (traced through content_aware_canvit.py):
  * 4 COARSE COVERAGE glimpses -- a fixed grid, NOT content-dependent, unchanged.
  * 5 FOCUS glimpses -- a rigid plus-shaped offset pattern added to ONE point:
    the projected gripper center (row,col) in [-1,1], all at a CONSTANT focus_scale.
So the only per-frame, content-dependent quantity the heuristic varies is the
single 2-D gripper center. That is the regression TARGET here; the 5 focus centers
are a deterministic transform of it (content_aware_specs), reconstructed at eval /
inference time. (Scale is constant, so there is no scale to predict.)

Two artifacts are written (both under outputs/, gitignored):
  * gaze_dataset.npz  -- the (frame_reference, target) pairs + episode split.
  * gaze_features.npz -- cached CanViT single-glimpse features (encode once; the
    backbone is frozen and the recorded dataset is fixed, so caching is valid and
    keeps Part 1 training to seconds. Same row order as gaze_dataset.npz).

Split is BY EPISODE (never by frame) so validation frames never share an episode
with training frames -- the honest test of generalization to unseen rollouts.

Run:  python build_gaze_dataset.py
      python build_gaze_dataset.py --data-dir data/fetchreach_v4_random --val-frac 0.2
      python build_gaze_dataset.py --no-encode-features   # refs+targets only (fast)
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from glimpse_salience import GripperProjector
from load_canvit import encode_scene, frames_to_scene, load_frozen_canvit, pick_device


def gather_episodes(data_dirs: list[str]) -> list[Path]:
    """All ep*.npz across the given dirs, sorted deterministically (dir, then name)."""
    files: list[Path] = []
    for d in data_dirs:
        found = sorted(Path(d).glob("ep*.npz"))
        if not found:
            raise FileNotFoundError(f"No ep*.npz found in {d} -- run collect_trajectories.py first.")
        files.extend(found)
    return files


def split_episodes(n_eps: int, val_frac: float, seed: int) -> np.ndarray:
    """Boolean [n_eps] mask, True = validation episode. Held-out fraction is
    ceil(val_frac * n_eps) whole episodes, chosen by a seeded shuffle."""
    n_val = int(np.ceil(val_frac * n_eps))
    n_val = min(max(n_val, 1), n_eps - 1)  # keep at least 1 in each split
    rng = np.random.default_rng(seed)
    order = rng.permutation(n_eps)
    is_val_ep = np.zeros(n_eps, dtype=bool)
    is_val_ep[order[:n_val]] = True
    return is_val_ep


def encode_features(model, device, frames: np.ndarray, chunk: int
                    ) -> tuple[np.ndarray, np.ndarray]:
    """(T,224,224,3) uint8 -> (patches [T,64,768] f16, cls [T,768] f16) via ONE
    full-scene CanViT glimpse per frame (Step 3 pathway). Frozen, no gradients."""
    patches_parts, cls_parts = [], []
    for s in range(0, len(frames), chunk):
        scene = frames_to_scene(frames[s:s + chunk], device)       # [b,3,512,512]
        out = encode_scene(model, scene)
        patches_parts.append(out.local_patches.half().cpu().numpy())          # [b,64,768]
        cls_parts.append(out.state.recurrent_cls.squeeze(1).half().cpu().numpy())  # [b,768]
    return np.concatenate(patches_parts), np.concatenate(cls_parts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", nargs="+", default=["data/fetchreach_v4_random"],
                        help="One or more directories of ep*.npz recordings.")
    parser.add_argument("--val-frac", type=float, default=0.2, help="Fraction of EPISODES held out for validation.")
    parser.add_argument("--seed", type=int, default=0, help="Seeds the episode split.")
    parser.add_argument("--out-dir", default="outputs/step7")
    parser.add_argument("--chunk-size", type=int, default=16, help="Frames per CanViT forward (VRAM knob).")
    parser.add_argument("--no-encode-features", dest="encode_features", action="store_false",
                        help="Skip the CanViT feature cache (write refs+targets only).")
    # Placement params recorded into the dataset so eval/inference reconstruct the
    # SAME 5 focus centers the heuristic used (must match Step 4b / Step 5 defaults).
    parser.add_argument("--total", type=int, default=9)
    parser.add_argument("--coverage", type=int, default=4)
    parser.add_argument("--focus-scale", type=float, default=0.18)
    args = parser.parse_args()

    device = pick_device()
    print(f"device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    ep_files = gather_episodes(args.data_dir)
    is_val_ep = split_episodes(len(ep_files), args.val_frac, args.seed)
    print(f"episodes: {len(ep_files)} total -> {int((~is_val_ep).sum())} train / {int(is_val_ep.sum())} val "
          f"(val_frac={args.val_frac}, seed={args.seed}, split BY EPISODE)")

    projector = GripperProjector.from_camera()  # Step 4b heuristic's exact camera
    model = load_frozen_canvit(device) if args.encode_features else None

    ep_idx_all, frame_idx_all, targets_all, is_val_all = [], [], [], []
    patches_all, cls_all = [], []
    frame_hw = None
    t0 = time.perf_counter()
    for ei, path in enumerate(ep_files):
        d = np.load(path)
        frames, ag = d["frames"], d["achieved_goals"]  # (T,224,224,3), (T,3)
        T = len(frames)
        frame_hw = frames.shape[1:3]
        targets = np.stack([projector.project_norm(xyz) for xyz in ag]).astype(np.float32)  # [T,2] (row,col)

        ep_idx_all.append(np.full(T, ei, dtype=np.int32))
        frame_idx_all.append(np.arange(T, dtype=np.int32))
        targets_all.append(targets)
        is_val_all.append(np.full(T, is_val_ep[ei], dtype=bool))

        if args.encode_features:
            p, c = encode_features(model, device, frames, args.chunk_size)
            patches_all.append(p)
            cls_all.append(c)
        if (ei + 1) % 10 == 0 or ei == len(ep_files) - 1:
            print(f"  encoded {ei + 1}/{len(ep_files)} episodes ({time.perf_counter() - t0:.1f}s)")

    ep_idx = np.concatenate(ep_idx_all)
    frame_idx = np.concatenate(frame_idx_all)
    targets = np.concatenate(targets_all)
    is_val = np.concatenate(is_val_all)
    N = len(targets)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ds_path = out_dir / "gaze_dataset.npz"
    np.savez(
        ds_path,
        ep_files=np.array([str(p) for p in ep_files]),
        ep_idx=ep_idx, frame_idx=frame_idx, targets=targets, is_val=is_val,
        val_frac=np.float32(args.val_frac), seed=np.int64(args.seed),
        total=np.int64(args.total), coverage=np.int64(args.coverage),
        focus_scale=np.float32(args.focus_scale),
        frame_h=np.int64(frame_hw[0]), frame_w=np.int64(frame_hw[1]),
    )
    print(f"\nsaved {ds_path}  ({N} frames: {int((~is_val).sum())} train / {int(is_val.sum())} val)")

    if args.encode_features:
        patches = np.concatenate(patches_all)  # [N,64,768] f16
        cls = np.concatenate(cls_all)          # [N,768] f16
        feat_path = out_dir / "gaze_features.npz"
        np.savez(feat_path, patches=patches, cls=cls)
        mb = (patches.nbytes + cls.nbytes) / 1e6
        print(f"saved {feat_path}  (patches {patches.shape} + cls {cls.shape} f16, {mb:.0f} MB)")

    # Quick sanity on the target distribution (informs how strong the naive
    # baselines will be: a wide spread means center/mean predictors are weak).
    print(f"\ntarget (row,col) stats over all frames:")
    print(f"  mean {np.round(targets.mean(0), 3)}  std {np.round(targets.std(0), 3)}  "
          f"min {np.round(targets.min(0), 3)}  max {np.round(targets.max(0), 3)}")
    print("OK -- Part 0 dataset built.")


if __name__ == "__main__":
    main()
