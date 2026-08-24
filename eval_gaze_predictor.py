r"""Step 7 (milestone b), Part 2: evaluate the learned gaze predictor.

Runs the trained head on the HELD-OUT episode frames (never seen in training) and
answers, honestly, the one question that matters: did it learn to FIND THE GRIPPER
from pixels, or just learn to guess a plausible average location?

To make that a testable claim, not an impression, it is compared against two naive
baselines a predictor MUST beat to have learned anything real:
  * frame-center      -- always predict (0,0).
  * train-mean gripper -- always predict the average gripper center over the TRAIN
    set (the best possible constant / "learned nothing but the average" predictor).

Reported (predictor vs both baselines):
  * mean & median center error -- normalized [-1,1] and pixels on the recorded frame,
  * mean 5-focus-glimpse-center error (the centers reconstructed via Step 4b's
    content_aware_specs from the predicted vs true gripper center),
  * fraction of frames within a TIGHT (~1 canvas cell) and a FUNCTIONAL (~one
    focus-glimpse radius) tolerance -- both justified in the printout.

Also saves a side-by-side figure: for a spread of held-out frames, the PREDICTED
focus crops (from pixels) vs the TRUE heuristic focus crops (from privileged state),
Step-4b style, so it is visually inspectable whether the predictor tracks the
gripper as it moves off-centre (the discriminating case) or sits near the average.

Run:  python eval_gaze_predictor.py
      python eval_gaze_predictor.py --n-show 6
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from content_aware_canvit import content_aware_specs
from gaze_predictor import load_gaze_head


def focus_centers(center: np.ndarray, cfg: dict) -> np.ndarray:
    """The 5 focus-glimpse centers Step 4b derives from one gripper center."""
    centers, _ = content_aware_specs(center.astype(np.float32), total=cfg["total"],
                                     coverage=cfg["coverage"], focus_scale=cfg["focus_scale"])
    return centers[cfg["coverage"]:]  # focus glimpses follow the coverage grid


def metrics(pred: np.ndarray, true: np.ndarray, cfg: dict, half_w: float) -> dict:
    """pred/true [M,2] gripper centers -> error metrics (normalized + px)."""
    d = np.linalg.norm(pred - true, axis=1)                     # [M] center L2 (norm)
    foc = np.array([np.mean(np.linalg.norm(focus_centers(p, cfg) - focus_centers(t, cfg), axis=1))
                    for p, t in zip(pred, true)])               # [M] mean over 5 focus centers
    tight, func = 1.0 / 32.0 * 2, cfg["focus_scale"]            # 1 canvas cell (norm), 1 focus radius (norm)
    return {
        "center_norm": float(d.mean()), "center_px": float(d.mean() * half_w),
        "center_med_px": float(np.median(d) * half_w),
        "focus_norm": float(foc.mean()), "focus_px": float(foc.mean() * half_w),
        "within_tight": float((d <= tight).mean()), "within_func": float((d <= func).mean()),
        "tight_norm": tight, "func_norm": func,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="outputs/step7/gaze_dataset.npz")
    parser.add_argument("--features", default="outputs/step7/gaze_features.npz")
    parser.add_argument("--checkpoint", default="checkpoints/step7/gaze_head_best.pt")
    parser.add_argument("--out-dir", default="outputs/step7")
    parser.add_argument("--n-show", type=int, default=6, help="Held-out frames in the side-by-side figure.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = np.load(args.dataset, allow_pickle=False)
    feats = np.load(args.features)
    model, cfg, ckpt = load_gaze_head(args.checkpoint, device)
    print(f"loaded {args.checkpoint}: best val MSE {ckpt['val_loss']:.5f} @ epoch {ckpt['epoch']}")

    is_val = ds["is_val"]
    targets = ds["targets"].astype(np.float32)
    W = int(ds["frame_w"]); half_w = W / 2.0                    # 1 norm unit = W/2 px (W==H here)
    train_mean = targets[~is_val].mean(0)                       # naive baseline #2

    vp = feats["patches"][is_val].astype(np.float32)
    vc = feats["cls"][is_val].astype(np.float32)
    true = targets[is_val]
    with torch.inference_mode():
        pred = model(torch.from_numpy(vp).to(device), torch.from_numpy(vc).to(device)).cpu().numpy()

    M = len(true)
    m_pred = metrics(pred, true, cfg, half_w)
    m_center = metrics(np.zeros_like(true), true, cfg, half_w)
    m_mean = metrics(np.tile(train_mean, (M, 1)), true, cfg, half_w)

    n_val_eps = len(np.unique(ds["ep_idx"][is_val]))
    print(f"\nHeld-out evaluation on {M} frames from {n_val_eps} unseen episodes (frame {W}x{W}).")
    print(f"tolerances: TIGHT = 1 canvas cell = {m_pred['tight_norm']:.4f} norm (~{m_pred['tight_norm']*half_w:.1f}px)"
          f"  |  FUNCTIONAL = 1 focus radius = {m_pred['func_norm']:.3f} norm (~{m_pred['func_norm']*half_w:.1f}px)")
    print(f"  (tight = finest the 32x32 canvas grid resolves; functional = predicted focus")
    print(f"   cluster still overlaps the true gripper region, so placement stays useful.)\n")

    hdr = f"  {'predictor':<26}{'center px':>11}{'center(med)':>13}{'focus px':>10}{'<=tight':>9}{'<=func':>8}"
    print(hdr)
    for name, m in [("LEARNED (from pixels)", m_pred),
                    ("baseline: frame-center", m_center),
                    ("baseline: train-mean grip", m_mean)]:
        print(f"  {name:<26}{m['center_px']:>11.1f}{m['center_med_px']:>13.1f}{m['focus_px']:>10.1f}"
              f"{m['within_tight']*100:>8.0f}%{m['within_func']*100:>7.0f}%")

    ratio = m_mean["center_px"] / m_pred["center_px"] if m_pred["center_px"] else float("inf")
    beats = m_pred["center_px"] < m_mean["center_px"] * 0.5
    print(f"\nVERDICT: learned predictor mean center error {m_pred['center_px']:.1f}px vs "
          f"train-mean baseline {m_mean['center_px']:.1f}px ({ratio:.1f}x better).")
    print(f"  {'It has genuinely learned to localize the gripper from pixels' if beats else 'It is NOT clearly better than guessing the average -- more data likely needed'}"
          f" (beats the average-guess baseline by {'>2x' if beats else '<2x'}).")

    _visualize(ds, feats, pred, true, cfg, W, train_mean, Path(args.out_dir), args.n_show)


def _visualize(ds, feats, pred, true, cfg, W, train_mean, out_dir, n_show):
    """Side-by-side PREDICTED vs TRUE focus crops on a spread of held-out frames."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    is_val = ds["is_val"]
    ep_files = ds["ep_files"]; ep_idx = ds["ep_idx"][is_val]; frame_idx = ds["frame_idx"][is_val]

    # Pick frames spread by true-center displacement from the train mean, so the
    # figure includes the DISCRIMINATING off-average cases (where "finds gripper"
    # and "guesses average" visibly diverge), not just easy near-centre frames.
    disp = np.linalg.norm(true - train_mean, axis=1)
    order = np.argsort(disp)
    sel = order[np.linspace(0, len(order) - 1, n_show).round().astype(int)]

    H = W
    n2p = lambda v, s: (v + 1.0) / 2.0 * s
    fscale = cfg["focus_scale"]

    def draw(ax, frame, center, color, label):
        ax.imshow(frame)
        fcs = focus_centers(center, cfg)
        hw, hh = fscale * W / 2.0, fscale * H / 2.0
        for (cy, cx) in fcs:
            ax.add_patch(Rectangle((n2p(cx, W) - hw, n2p(cy, H) - hh), 2 * hw, 2 * hh,
                                   fill=False, edgecolor=color, linewidth=1.6))
        ax.plot(n2p(center[1], W), n2p(center[0], H), "+", color=color, ms=13, mew=2.2)
        ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(label, fontsize=9)

    fig, axs = plt.subplots(n_show, 2, figsize=(6.6, 3.1 * n_show))
    axs = np.atleast_2d(axs)
    for r, i in enumerate(sel):
        frame = np.load(ep_files[ep_idx[i]])["frames"][frame_idx[i]]
        err_px = np.linalg.norm(pred[i] - true[i]) * (W / 2.0)
        draw(axs[r, 0], frame, true[i], "lime", f"TRUE (privileged state)  ep{ep_idx[i]} f{frame_idx[i]}")
        draw(axs[r, 1], frame, pred[i], "red", f"PREDICTED (pixels only)  err={err_px:.1f}px")
    fig.suptitle("Step 7: predicted vs true focus-glimpse placement on held-out frames\n"
                 "(green = heuristic from privileged state, red = learned from pixels; + = gripper center)",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out_path = out_dir / "eval_predictions.png"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=125); plt.close(fig)
    print(f"\nsaved {out_path}  ({n_show} held-out frames, spread by displacement from the average)")


if __name__ == "__main__":
    main()
