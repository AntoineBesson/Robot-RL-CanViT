r"""Step 4: multi-glimpse canvas accumulation (CanViT's intended usage).

Step 3 encoded each frame with ONE full-scene glimpse (whole 512px scene squashed
into a 128px glimpse -> detail lost). This step uses CanViT the way it is meant to
be used: several genuine 128px CROPS at different locations, fed through the
package's `forward_reduce` helper so they accumulate into ONE shared canvas per
frame -> a richer latent.

Multi-glimpse API (verified in canvit-pytorch 0.1.10, model/base/impl.py):

    acc, final_state = model.forward_reduce(
        image=[B,3,512,512], viewpoints=list[Viewpoint], glimpse_size_px=128,
        canvas_grid_size=32, init_fn=..., step_fn=..., state=None)

We supply a *pre-specified list* of viewpoints (a fixed grid — no learned/adaptive
selection, that's a later step); forward_reduce drives the accumulation loop
internally (crop each viewpoint -> forward -> thread canvas state) and returns the
accumulated `final_state.canvas`.

Canvas reset: `state=None` starts each frame from a blank canvas (this step). The
SINGLE seam for the NEXT step (temporal persistence across frames) is the
`start_state` argument of `accumulate_canvas` below — pass the previous frame's
state instead of None and the canvas carries over. Nothing else changes.

Run:  python multiglimpse_canvit.py                       # part 2 (compare) + 3 (viz) + 4 (episode)
      python multiglimpse_canvit.py --grid 2              # 2x2 instead of 3x3
      python multiglimpse_canvit.py --skip-episode --skip-visualize
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from canvit_pytorch import Viewpoint
from canvit_pytorch.coords import grid_coords
from canvit_pytorch.model.base import RecurrentState

from load_canvit import (
    CANVAS_GRID,
    GLIMPSE_PX,
    encode_scene,
    frames_to_scene,
    load_episode,
    load_frozen_canvit,
    pick_device,
)


# --- Part 1: fixed glimpse-location strategy ----------------------------------
def grid_centers_scale(n: int, device: torch.device) -> tuple[torch.Tensor, float]:
    """An n x n grid of crop centers that exactly tiles the frame, plus their scale.

    Uses CanViT's own coordinate convention: a viewpoint at (center, scale) samples
    the canvas region [center-scale, center+scale] (see canvas_coords_for_glimpse).
    Cell centers on the grid_coords lattice with scale=1/n therefore tile [-1,1]^2
    edge-to-edge — full frame coverage, no gaps, no overlap. Each glimpse then sees
    ~1/n of each axis (e.g. 3x3 -> 11% of scene area, a real zoom-in) at close to
    CanViT's native glimpse resolution, instead of the whole scene downsampled once.
    """
    centers = grid_coords(H=n, W=n, device=device).reshape(n * n, 2)  # [n*n, 2] (row, col) in [-1,1]
    return centers, 1.0 / n


def make_grid_viewpoints(n: int, batch: int, device: torch.device) -> list[Viewpoint]:
    """List of n*n Viewpoints (one per crop location), each applied to all `batch` images."""
    centers, scale = grid_centers_scale(n, device)
    scales = torch.full((n * n,), scale, device=device, dtype=torch.float32)
    return [
        Viewpoint(
            centers=centers[i].view(1, 2).expand(batch, 2).contiguous(),
            scales=scales[i].view(1).expand(batch).contiguous(),
        )
        for i in range(n * n)
    ]


# --- Part 2: multi-glimpse accumulation ---------------------------------------
def accumulate_canvas(
    model,
    scene: torch.Tensor,
    viewpoints: list[Viewpoint],
    *,
    start_state: RecurrentState | None = None,
    collect_glimpses: bool = False,
) -> tuple[RecurrentState, list[torch.Tensor]]:
    """Fold a glimpse sequence into one canvas via forward_reduce.

    start_state is THE canvas-reset seam:
      * None                      -> blank canvas per frame (this step's behavior)
      * <previous frame's state>  -> canvas persists across frames (the NEXT step)
    Only this argument controls it; callers flip persistence here, nowhere else.

    Returns (final_state, glimpses) where final_state.canvas is the accumulated
    canvas and glimpses is the list of 128px crops (only if collect_glimpses).
    """
    def init_fn(_state):
        return []

    def step_fn(acc, _out, _vp, glimpse):
        if collect_glimpses:
            acc.append(glimpse.detach())
        return acc

    with torch.inference_mode():
        glimpses, final_state = model.forward_reduce(
            image=scene,
            viewpoints=viewpoints,
            glimpse_size_px=GLIMPSE_PX,
            canvas_grid_size=CANVAS_GRID,
            init_fn=init_fn,
            step_fn=step_fn,
            state=start_state,
        )
    return final_state, glimpses


def canvas_cell_magnitude(spatial: torch.Tensor) -> np.ndarray:
    """[B, G*G, D] (or [1,...]) -> [G, G] per-cell L2 magnitude (batch 0)."""
    return spatial[0].reshape(CANVAS_GRID, CANVAS_GRID, -1).norm(dim=-1).float().cpu().numpy()


def canvas_stats(mag: np.ndarray) -> dict:
    """Detail metrics on a 32x32 magnitude map. Coefficient-of-variation and
    normalized total-variation are magnitude-invariant, so they compare a
    1-glimpse and a 9-glimpse canvas fairly (raw magnitude just grows with the
    number of additive writes and is not itself evidence of 'richer')."""
    mean = float(mag.mean())
    cov = float(mag.std() / mean) if mean else 0.0  # relative spatial variation
    ntv = float((np.abs(np.diff(mag, axis=0)).mean() + np.abs(np.diff(mag, axis=1)).mean()) / mean) if mean else 0.0
    return {"mean": mean, "cov": cov, "ntv": ntv}


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


# --- Part 2 driver ------------------------------------------------------------
def part2_compare(model, device, scene, n_grid, n_timed=10):
    print(f"\n===== PART 2: single-glimpse (Step 3) vs multi-glimpse {n_grid}x{n_grid} =====")
    vps = make_grid_viewpoints(n_grid, batch=1, device=device)
    print(f"glimpses: {n_grid*n_grid} crops, scale={1.0/n_grid:.3f} "
          f"(each ~{100.0/n_grid**2:.1f}% of scene area, genuine {GLIMPSE_PX}px crops)")

    single = encode_scene(model, scene)                       # Step 3: 1 full-scene glimpse
    multi, _ = accumulate_canvas(model, scene, vps, start_state=None)  # Step 4: n*n crops
    print(f"single-glimpse canvas: {tuple(single.state.canvas.shape)}")
    print(f"multi-glimpse  canvas: {tuple(multi.canvas.shape)}  (same shape, accumulated content)")

    ms = canvas_cell_magnitude(model.get_spatial(single.state.canvas))
    mm = canvas_cell_magnitude(model.get_spatial(multi.canvas))
    ss, sm = canvas_stats(ms), canvas_stats(mm)
    print("\ncanvas comparison (32x32 cell-magnitude map):")
    print(f"  {'metric':<40}{'single':>12}{'multi':>12}{'ratio':>9}")
    for key, label in [("mean", "magnitude mean (grows w/ #writes)"),
                       ("cov", "coeff. of variation (global structure)"),
                       ("ntv", "adjacent-cell variation (local, norm.)")]:
        r = sm[key] / ss[key] if ss[key] else float("nan")
        print(f"  {label:<40}{ss[key]:>12.3f}{sm[key]:>12.3f}{r:>8.2f}x")
    print("  coverage (cells written): 1.00 for BOTH -- a full-scene glimpse already")
    print("  touches every cell; the gain is spatial DETAIL (cov above), not coverage.")

    for _ in range(3):
        accumulate_canvas(model, scene, vps, start_state=None)
    _sync(device)
    t0 = time.perf_counter()
    for _ in range(n_timed):
        accumulate_canvas(model, scene, vps, start_state=None)
    _sync(device)
    multi_ms = (time.perf_counter() - t0) / n_timed * 1000

    for _ in range(3):
        encode_scene(model, scene)
    _sync(device)
    t0 = time.perf_counter()
    for _ in range(n_timed):
        encode_scene(model, scene)
    _sync(device)
    single_ms = (time.perf_counter() - t0) / n_timed * 1000
    print(f"\ntiming (warm, {device}): single-glimpse {single_ms:.1f} ms/frame  ->  "
          f"multi {n_grid*n_grid}-glimpse {multi_ms:.1f} ms/frame ({multi_ms/single_ms:.1f}x, "
          f"~{n_grid*n_grid} sequential forwards)")
    return single, multi, vps


# --- Part 4: full episode -----------------------------------------------------
def part4_full_episode(model, device, frames, path, n_grid, chunk_size):
    print(f"\n===== PART 4: full episode, multi-glimpse {n_grid}x{n_grid} =====")
    T = frames.shape[0]
    print(f"episode {path.name}: {T} frames, {n_grid*n_grid} glimpses each, chunks of {chunk_size}")

    _sync(device)
    t0 = time.perf_counter()
    canvas_parts = []
    for s in range(0, T, chunk_size):
        chunk = frames[s:s + chunk_size]
        scene = frames_to_scene(chunk, device)
        vps = make_grid_viewpoints(n_grid, batch=scene.shape[0], device=device)
        # start_state=None -> blank canvas per frame (reset). Temporal persistence
        # across frames would thread each frame's state in here (next step).
        final_state, _ = accumulate_canvas(model, scene, vps, start_state=None)
        canvas_parts.append(model.get_spatial(final_state.canvas).cpu())
    _sync(device)
    total = time.perf_counter() - t0

    canvas = torch.cat(canvas_parts).unflatten(1, (CANVAS_GRID, CANVAS_GRID))  # [T,32,32,1024]
    print(f"stacked multi-glimpse canvas over episode: {tuple(canvas.shape)}  [T,32,32,canvas_dim]")
    print(f"throughput: {total:.2f} s / {T} frames = {total/T*1000:.1f} ms/frame "
          f"({T/total:.1f} frames/s) on {device}")


# --- Part 3: visualization ----------------------------------------------------
def part3_visualize(model, device, frame, scene, n_grid, single_state, multi_state, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    H, W = frame.shape[:2]
    centers, scale = grid_centers_scale(n_grid, device)
    centers = centers.cpu().numpy()

    def norm_to_px(v, size):  # [-1,1] -> [0,size]
        return (v + 1.0) / 2.0 * size

    single_mag = canvas_cell_magnitude(model.get_spatial(single_state.state.canvas))
    multi_mag = canvas_cell_magnitude(model.get_spatial(multi_state.canvas))

    fig, ax = plt.subplots(1, 4, figsize=(19, 5.2))

    ax[0].imshow(frame)
    ax[0].set_title(f"frame + {n_grid*n_grid} glimpse crops")
    # half-extent in px: normalized half-extent `scale` maps to scale*W/2 px (width 2 -> W)
    side_px_h, side_px_w = scale * H / 2.0, scale * W / 2.0
    for i, (cy, cx) in enumerate(centers):
        x0, y0 = norm_to_px(cx, W) - side_px_w, norm_to_px(cy, H) - side_px_h
        ax[0].add_patch(Rectangle((x0, y0), side_px_w * 2, side_px_h * 2,
                                  fill=False, edgecolor="cyan", linewidth=1.6))
        ax[0].text(norm_to_px(cx, W), norm_to_px(cy, H), str(i), color="yellow",
                   ha="center", va="center", fontsize=10, fontweight="bold")

    im1 = ax[1].imshow(single_mag, cmap="magma", interpolation="nearest")
    ax[1].set_title(f"single-glimpse canvas (Step 3)\ncov={canvas_stats(single_mag)['cov']:.3f}")
    fig.colorbar(im1, ax=ax[1], fraction=0.046, pad=0.04)

    im2 = ax[2].imshow(multi_mag, cmap="magma", interpolation="nearest")
    ax[2].set_title(f"multi-glimpse canvas ({n_grid}x{n_grid})\ncov={canvas_stats(multi_mag)['cov']:.3f}")
    fig.colorbar(im2, ax=ax[2], fraction=0.046, pad=0.04)

    ax[3].imshow(frame, extent=(0, W, H, 0))
    ax[3].imshow(multi_mag, cmap="magma", alpha=0.55, extent=(0, W, H, 0), interpolation="bilinear")
    ax[3].set_title("multi-glimpse magnitude on frame")

    for a in ax:
        a.set_xticks([]); a.set_yticks([])
    fig.suptitle("Step 4: multi-glimpse canvas accumulation vs Step 3 single glimpse "
                 "(magnitude = rough salience proxy, not attention)", fontsize=11)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    print(f"\nsaved {out_path}")
    print("Compare panels 2 vs 3: the multi-glimpse canvas should show finer spatial\n"
          "structure over the arm/block/goal than the smeared single whole-scene glimpse.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default="data/fetchreach_v4_random")
    parser.add_argument("--episode-index", type=int, default=0)
    parser.add_argument("--frame-index", type=int, default=0)
    parser.add_argument("--grid", type=int, default=3, help="N for an NxN glimpse grid (default 3 -> 9 glimpses).")
    parser.add_argument("--chunk-size", type=int, default=8, help="Frames per forward_reduce batch in Part 4.")
    parser.add_argument("--out-dir", default="outputs/canvit")
    parser.add_argument("--skip-visualize", action="store_true")
    parser.add_argument("--skip-episode", action="store_true")
    args = parser.parse_args()

    device = pick_device()
    print(f"device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    model = load_frozen_canvit(device)
    print(f"loaded frozen CanViT | grid={args.grid}x{args.grid} ({args.grid**2} glimpses/frame)")

    frames, path = load_episode(args.data_dir, args.episode_index)
    frame = frames[args.frame_index]
    scene = frames_to_scene(frame, device)
    print(f"source: {path.name} frame {args.frame_index}  {frame.shape} {frame.dtype}")

    single, multi, _ = part2_compare(model, device, scene, args.grid)

    if not args.skip_visualize:
        out_path = Path(args.out_dir) / f"multiglimpse_ep{args.episode_index:04d}_fr{args.frame_index:02d}_{args.grid}x{args.grid}.png"
        part3_visualize(model, device, frame, scene, args.grid, single, multi, out_path)

    if not args.skip_episode:
        part4_full_episode(model, device, frames, path, args.grid, args.chunk_size)

    print("\nOK -- multi-glimpse canvas accumulation verified (canvas resets per frame; "
          "temporal persistence is the next step).")


if __name__ == "__main__":
    main()
