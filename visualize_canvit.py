r"""Step 3, Part 3: visual sanity check of CanViT's spatial canvas.

CanViT's canvas IS spatially structured: get_spatial(canvas) is a 32x32 grid of
1024-d cells covering the whole scene (see load_canvit.py). That makes it
visualizable. For a chosen recorded frame we run one full-scene glimpse and plot
the per-cell feature **magnitude** (L2 norm over the 1024 channels) as a 32x32
heatmap, upsampled and overlaid on the frame.

Honest caveat: feature magnitude is a *rough salience proxy*, not attention
weights. High magnitude = the canvas cell carries a strong feature there. It is
enough to confirm CanViT reacts to scene content (arm / goal region) rather than
producing spatially flat garbage; it is not a claim about where CanViT "looks".

Run:  python visualize_canvit.py                       # ep0000 frame 0
      python visualize_canvit.py --episode-index 7 --frame-index 3
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless / no display needed on Windows
import matplotlib.pyplot as plt
import numpy as np
import torch

from load_canvit import (
    CANVAS_GRID,
    encode_scene,
    frames_to_scene,
    load_episode,
    load_frozen_canvit,
    pick_device,
)


def cell_magnitude(tokens: torch.Tensor, side: int) -> np.ndarray:
    """[1, side*side, D] or [1, side, side, D] -> [side, side] L2-norm magnitude map."""
    t = tokens.reshape(1, side, side, -1)
    return t.norm(dim=-1)[0].float().cpu().numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default="data/fetchreach_v4_random")
    parser.add_argument("--episode-index", type=int, default=0)
    parser.add_argument("--frame-index", type=int, default=0)
    parser.add_argument("--out-dir", default="outputs/canvit")
    args = parser.parse_args()

    device = pick_device()
    print(f"device: {device}")
    model = load_frozen_canvit(device)

    frames, path = load_episode(args.data_dir, args.episode_index)
    frame = frames[args.frame_index]  # (H,W,3) uint8
    H, W = frame.shape[:2]
    out = encode_scene(model, frames_to_scene(frame, device))

    canvas_mag = cell_magnitude(model.get_spatial(out.state.canvas), CANVAS_GRID)  # [32,32]
    glimpse_side = int(round(out.local_patches.shape[1] ** 0.5))                    # 8
    glimpse_mag = cell_magnitude(out.local_patches, glimpse_side)                   # [8,8]
    print(f"canvas magnitude {canvas_mag.shape}: min={canvas_mag.min():.2f} max={canvas_mag.max():.2f} "
          f"mean={canvas_mag.mean():.2f} std={canvas_mag.std():.2f}")

    extent = (0, W, H, 0)  # canvas 32x32 covers the full (square) frame, so it maps 1:1
    fig, ax = plt.subplots(1, 3, figsize=(15, 5.4))

    ax[0].imshow(frame)
    ax[0].set_title("recorded frame (224x224)")

    im = ax[1].imshow(canvas_mag, cmap="magma", interpolation="nearest")
    ax[1].set_title(f"canvas cell magnitude ({CANVAS_GRID}x{CANVAS_GRID})")
    fig.colorbar(im, ax=ax[1], fraction=0.046, pad=0.04, label="L2 feature norm")

    ax[2].imshow(frame, extent=extent)
    ax[2].imshow(canvas_mag, cmap="magma", alpha=0.55, extent=extent, interpolation="bilinear")
    ax[2].set_title("overlay (magnitude on frame)")

    for a in ax:
        a.set_xticks([]); a.set_yticks([])
    fig.suptitle(f"CanViT canvas — {path.name} frame {args.frame_index}   "
                 f"(magnitude = rough salience proxy, not attention)", fontsize=11)
    fig.tight_layout()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"canvit_canvas_ep{args.episode_index:04d}_fr{args.frame_index:02d}.png"
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    print(f"saved {out_path}")
    print("Eyeball it: the magnitude map should show spatial structure aligned with scene\n"
          "content (arm / workspace / goal region), not a flat or random field.")


if __name__ == "__main__":
    main()
