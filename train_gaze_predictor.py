r"""Step 7 (milestone b), Part 1: train the gaze predictor.

Regresses the 2-D gripper center (row,col) the Step 4b heuristic derives from
privileged state, from PIXELS ALONE -- i.e. from frozen-CanViT single-glimpse
features cached by build_gaze_dataset.py. CanViT is frozen (features are
precomputed); only the small `GazeHead` trains, so a full run is seconds, not
hours.

Train on the training episodes, evaluate on the held-out episodes EVERY epoch,
log both losses (so overfitting is visible), keep the BEST-by-validation
checkpoint (not the last epoch), and save a train-vs-val loss curve.

Run:  python train_gaze_predictor.py
      python train_gaze_predictor.py --epochs 200 --lr 1e-3
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from gaze_predictor import GazeHead, compute_feature_stats, save_gaze_checkpoint


def load_split(dataset_path: Path, features_path: Path):
    ds = np.load(dataset_path, allow_pickle=False)
    feats = np.load(features_path)
    is_val = ds["is_val"]
    targets = ds["targets"].astype(np.float32)
    patches = feats["patches"]  # [N,64,768] f16
    cls = feats["cls"]          # [N,768] f16
    config = dict(total=int(ds["total"]), coverage=int(ds["coverage"]),
                  focus_scale=float(ds["focus_scale"]),
                  frame_h=int(ds["frame_h"]), frame_w=int(ds["frame_w"]))
    tr, va = ~is_val, is_val
    return (patches[tr], cls[tr], targets[tr]), (patches[va], cls[va], targets[va]), config


def to_tensors(patches, cls, targets, device):
    return (torch.from_numpy(patches.astype(np.float32)).to(device),
            torch.from_numpy(cls.astype(np.float32)).to(device),
            torch.from_numpy(targets).to(device))


@torch.no_grad()
def full_loss(model, patches, cls, targets, loss_fn, batch=512):
    model.eval()
    total = 0.0
    for s in range(0, len(targets), batch):
        pred = model(patches[s:s + batch], cls[s:s + batch])
        total += loss_fn(pred, targets[s:s + batch]).item() * len(pred)
    return total / len(targets)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="outputs/step7/gaze_dataset.npz")
    parser.add_argument("--features", default="outputs/step7/gaze_features.npz")
    parser.add_argument("--out-dir", default="outputs/step7")
    parser.add_argument("--ckpt-dir", default="checkpoints/step7")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    (trp, trc, trt), (vap, vac, vat), config = load_split(Path(args.dataset), Path(args.features))
    print(f"train frames: {len(trt)} | val frames: {len(vat)} "
          f"(held-out EPISODES -- no shared episode with train)")

    # Per-channel input standardization from TRAIN features only (no val leakage).
    pm, ps, cm, cs = compute_feature_stats(trp, trc)

    trp, trc, trt = to_tensors(trp, trc, trt, device)
    vap, vac, vat = to_tensors(vap, vac, vat, device)

    model = GazeHead().to(device)
    model.set_norm_stats(pm, ps, cm, cs)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"GazeHead: {n_params/1e3:.0f}K params (frozen CanViT features -> (row,col))")

    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.MSELoss()

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(args.ckpt_dir); ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_path = ckpt_dir / "gaze_head_best.pt"

    n = len(trt)
    hist = {"train": [], "val": []}
    best_val, best_epoch = float("inf"), -1
    t0 = time.perf_counter()
    for epoch in range(args.epochs):
        model.train()
        perm = torch.randperm(n, device=device)
        for s in range(0, n, args.batch_size):
            idx = perm[s:s + args.batch_size]
            opt.zero_grad()
            loss = loss_fn(model(trp[idx], trc[idx]), trt[idx])
            loss.backward()
            opt.step()

        tr_loss = full_loss(model, trp, trc, trt, loss_fn)
        va_loss = full_loss(model, vap, vac, vat, loss_fn)
        hist["train"].append(tr_loss); hist["val"].append(va_loss)
        if va_loss < best_val:
            best_val, best_epoch = va_loss, epoch
            save_gaze_checkpoint(best_path, model, config, va_loss, epoch)
        if epoch % 20 == 0 or epoch == args.epochs - 1:
            print(f"  epoch {epoch:>4}  train MSE {tr_loss:.5f}  val MSE {va_loss:.5f}"
                  f"{'   <- best' if epoch == best_epoch else ''}")

    dt = time.perf_counter() - t0
    # MSE (in normalized [-1,1]^2, summed over 2 coords by MSELoss mean) -> a mean
    # per-coordinate RMS and an approximate mean pixel error, for intuition.
    rms_coord = best_val ** 0.5
    px = rms_coord * (2 ** 0.5) * (config["frame_w"] / 2.0)  # ~mean L2 in px on the recorded frame
    print(f"\ntrained {args.epochs} epochs in {dt:.1f}s. BEST val MSE {best_val:.5f} @ epoch {best_epoch} "
          f"-> saved {best_path}")
    print(f"  (~{rms_coord:.3f} per-coord RMS in [-1,1]; ~{px:.1f}px mean error on the "
          f"{config['frame_w']}px frame)")

    # Train-vs-val curve (overfitting visible if val diverges upward from train).
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(hist["train"], label="train MSE")
    ax.plot(hist["val"], label="val MSE (held-out episodes)")
    ax.axvline(best_epoch, color="k", ls=":", lw=1, label=f"best val @ {best_epoch}")
    ax.set_xlabel("epoch"); ax.set_ylabel("MSE (normalized coords)")
    ax.set_yscale("log"); ax.legend(); ax.grid(alpha=0.3)
    ax.set_title("Step 7 gaze predictor: train vs held-out validation loss")
    fig.tight_layout()
    curve_path = out_dir / "train_curve.png"
    fig.savefig(curve_path, dpi=120); plt.close(fig)
    print(f"saved {curve_path}")


if __name__ == "__main__":
    main()
