r"""Step 4b: content-aware glimpse placement (gripper-biased), vs Step 4's blind grid.

Step 4's fixed 3x3 grid spends glimpses evenly, diluting detail on the small
gripper while over-covering the big white block. This step biases glimpse
placement toward the gripper using the cheap, non-learned salience heuristic in
glimpse_salience.py (project the recorded gripper 3D position into the frame), to
test whether gripper-region canvas detail recovers. NO RL / learned gaze.

Placement (Part 1), configurable, total glimpse count matched to Step 4 (=9 by
default) so compute is apples-to-apples:
  * COVERAGE: a coarse `--coverage` grid (default 4 = 2x2 @ scale 0.5) keeps global
    context so we don't lose the rest of the scene.
  * FOCUS: the remaining `total-coverage` glimpses (default 5) form a tight, small-
    scale (`--focus-scale`, high-zoom) cluster centered on the projected gripper,
    tiling its neighborhood — this is where the recovered detail should come from.

Baseline Step 4 code (make_grid_viewpoints / accumulate_canvas) is imported, not
modified. Canvas still resets per frame (accumulate_canvas start_state seam).

Run:  python content_aware_canvit.py                    # part 2 (3-way compare + viz) + part 3 (episode)
      python content_aware_canvit.py --total 9 --coverage 4 --focus-scale 0.18
      python content_aware_canvit.py --skip-episode
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from canvit_pytorch import Viewpoint

from load_canvit import (
    CANVAS_GRID,
    encode_scene,
    frames_to_scene,
    load_episode,
    load_frozen_canvit,
    pick_device,
)
from multiglimpse_canvit import (
    accumulate_canvas,
    canvas_cell_magnitude,
    canvas_stats,
    make_grid_viewpoints,
)
from glimpse_salience import GripperProjector, gripper_salient_centers


# --- Part 1: content-aware placement ------------------------------------------
def _coarse_grid(cg: int, scale: float) -> np.ndarray:
    """cg x cg centers tiling [-1,1]^2 (cell-center convention), returned [cg*cg, 2]."""
    ticks = (np.arange(cg) + 0.5) / cg * 2.0 - 1.0
    rr, cc = np.meshgrid(ticks, ticks, indexing="ij")
    return np.stack([rr.ravel(), cc.ravel()], axis=1)


def content_aware_specs(
    gripper_center: np.ndarray,
    *,
    total: int = 9,
    coverage: int = 4,
    coverage_scale: float | None = None,
    focus_scale: float = 0.18,
) -> tuple[np.ndarray, np.ndarray]:
    """One frame's placement: (centers [K,2] in (row,col), scales [K]), K=total.

    Order is [coverage..., focus...] and stable across frames (so batches align).
    """
    focus = total - coverage
    assert focus >= 1, f"total ({total}) must exceed coverage ({coverage})"

    cg = int(round(coverage ** 0.5))
    assert cg * cg == coverage, f"coverage ({coverage}) must be a perfect square (1,4,9,...)"
    cscale = coverage_scale if coverage_scale is not None else 1.0 / cg
    cov_centers = _coarse_grid(cg, cscale)
    cov_scales = np.full(coverage, cscale, dtype=np.float32)

    # Focus: a small grid centered on the gripper; take the `focus` cells nearest
    # the gripper (5 -> plus-shape, 4 -> 2x2, 9 -> full 3x3), each at focus_scale.
    fg = int(np.ceil(focus ** 0.5))
    off = (np.arange(fg) - (fg - 1) / 2.0) * (2.0 * focus_scale)  # tile spacing = 2*scale
    orr, occ = np.meshgrid(off, off, indexing="ij")
    cand = np.stack([orr.ravel(), occ.ravel()], axis=1)
    cand = cand[np.argsort(np.linalg.norm(cand, axis=1))][:focus]  # nearest-to-center
    foc_centers = np.clip(gripper_center[None, :] + cand, -1.0, 1.0)
    foc_scales = np.full(focus, focus_scale, dtype=np.float32)

    centers = np.concatenate([cov_centers, foc_centers], axis=0).astype(np.float32)
    scales = np.concatenate([cov_scales, foc_scales], axis=0).astype(np.float32)
    return centers, scales


def content_aware_viewpoints(
    gripper_centers: np.ndarray, device: torch.device, **spec_kw
) -> tuple[list[Viewpoint], np.ndarray, np.ndarray]:
    """Batched per-frame placement. gripper_centers [B,2] -> (list of K Viewpoints
    each with [B,2] centers, centers_bk2, scales_bk). Each frame gets its OWN
    glimpse locations; forward_reduce still runs one pass over the batch because a
    Viewpoint carries a per-batch center."""
    specs = [content_aware_specs(g, **spec_kw) for g in gripper_centers]
    centers = np.stack([s[0] for s in specs])  # [B, K, 2]
    scales = np.stack([s[1] for s in specs])   # [B, K]
    B, K, _ = centers.shape
    ct = torch.from_numpy(centers).to(device)
    st = torch.from_numpy(scales).to(device)
    vps = [Viewpoint(centers=ct[:, i, :].contiguous(), scales=st[:, i].contiguous()) for i in range(K)]
    return vps, centers, scales


# --- metrics ------------------------------------------------------------------
def gripper_region_stats(mag: np.ndarray, gripper_center: np.ndarray, half: int = 3) -> tuple[dict, tuple]:
    """CoV within a (2*half+1) window of canvas cells around the projected gripper."""
    g = (gripper_center + 1.0) / 2.0 * CANVAS_GRID
    gr, gc = int(np.clip(round(g[0]), 0, CANVAS_GRID - 1)), int(np.clip(round(g[1]), 0, CANVAS_GRID - 1))
    r0, r1 = max(0, gr - half), min(CANVAS_GRID, gr + half + 1)
    c0, c1 = max(0, gc - half), min(CANVAS_GRID, gc + half + 1)
    return canvas_stats(mag[r0:r1, c0:c1]), (r0, r1, c0, c1, gr, gc)


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def _time(fn, device, n=8, warm=3):
    for _ in range(warm):
        fn()
    _sync(device)
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    _sync(device)
    return (time.perf_counter() - t0) / n * 1000


# --- Part 2: three-way comparison ---------------------------------------------
def part2_compare(model, device, frame, scene, gripper_center, args):
    print(f"\n===== PART 2: single (Step 3) vs fixed {args.grid}x{args.grid} (Step 4) vs "
          f"content-aware {args.total}-glimpse (Step 4b) =====")
    grid_vps = make_grid_viewpoints(args.grid, batch=1, device=device)
    ca_vps, ca_centers, ca_scales = content_aware_viewpoints(
        gripper_center[None, :], device, total=args.total, coverage=args.coverage,
        focus_scale=args.focus_scale)
    print(f"content-aware: {args.coverage} coverage @ scale {1/int(round(args.coverage**0.5)):.2f} + "
          f"{args.total-args.coverage} focus @ scale {args.focus_scale:.2f} on gripper "
          f"(row,col)={np.round(gripper_center,3)}")

    single = encode_scene(model, scene)
    fixed, _ = accumulate_canvas(model, scene, grid_vps, start_state=None)
    ca, _ = accumulate_canvas(model, scene, ca_vps, start_state=None)

    mags = {
        "single":  canvas_cell_magnitude(model.get_spatial(single.state.canvas)),
        "fixed":   canvas_cell_magnitude(model.get_spatial(fixed.canvas)),
        "content": canvas_cell_magnitude(model.get_spatial(ca.canvas)),
    }
    print("\n  method                       global-CoV   grip-CoV   grip-magnitude")
    reg = {}
    for k, label in [("single", "single-glimpse (Step 3)"), ("fixed", f"fixed {args.grid}x{args.grid} (Step 4)"),
                     ("content", "content-aware  (Step 4b)")]:
        gstat = canvas_stats(mags[k])
        rstat, box = gripper_region_stats(mags[k], gripper_center, half=args.region_half)
        reg[k] = (rstat, box)
        print(f"  {label:<28} {gstat['cov']:>8.3f}   {rstat['cov']:>8.3f}   {rstat['mean']:>13.0f}")

    fcov, ccov = reg["fixed"][0]["cov"], reg["content"][0]["cov"]
    fmag, cmag = reg["fixed"][0]["mean"], reg["content"][0]["mean"]
    print(f"\n  gripper-region CoV (structure/detail): content {ccov:.3f} vs fixed {fcov:.3f} "
          f"({(ccov-fcov)/fcov*100:+.0f}%)")
    print(f"  gripper-region magnitude (signal strength): content {cmag:.0f} vs fixed {fmag:.0f} "
          f"({cmag/fmag:.2f}x)")
    print("  (magnitude favouring content-aware is partly by construction: 5 focus writes vs ~1.")
    print("   CoV is the fair structural test. Single-frame result; episode aggregate below is the verdict.)")

    single_ms = _time(lambda: encode_scene(model, scene), device)
    fixed_ms = _time(lambda: accumulate_canvas(model, scene, grid_vps, start_state=None), device)
    ca_ms = _time(lambda: accumulate_canvas(model, scene, ca_vps, start_state=None), device)
    print(f"\ntiming (warm, {device}): single {single_ms:.0f} ms | fixed {args.grid}x{args.grid} "
          f"{fixed_ms:.0f} ms | content-aware {ca_ms:.0f} ms  (both multi = {args.total} glimpses)")
    return mags, reg, ca_centers, ca_scales, grid_vps


# --- Part 2 visualization -----------------------------------------------------
def part2_visualize(frame, mags, reg, ca_centers, ca_scales, grid_n, gripper_center, out_path, region_half):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    H, W = frame.shape[:2]
    n2p = lambda v, s: (v + 1.0) / 2.0 * s  # normalized [-1,1] -> pixel

    def draw_boxes(ax, centers, scales, colors):
        # A glimpse at (center, scale) spans normalized [center-scale, center+scale];
        # since normalized width 2 maps to W px, its half-extent is scale*W/2 px.
        for (cy, cx), sc, col in zip(centers, np.atleast_1d(scales), colors):
            hw, hh = sc * W / 2.0, sc * H / 2.0
            ax.add_patch(Rectangle((n2p(cx, W) - hw, n2p(cy, H) - hh), 2 * hw, 2 * hh,
                                   fill=False, edgecolor=col, linewidth=1.5))
        ax.set_xlim(0, W); ax.set_ylim(H, 0)

    grid_c = _coarse_grid(grid_n, 1.0 / grid_n)
    grid_s = np.full(grid_n * grid_n, 1.0 / grid_n)
    cov_mask = ca_scales >= ca_scales.max() - 1e-6   # coverage glimpses = larger scale
    box_colors = ["yellow" if m else "cyan" for m in cov_mask]

    rows = [("single-glimpse (Step 3)", "single", np.array([[0.0, 0.0]]), np.array([1.0]), ["lime"]),
            (f"fixed {grid_n}x{grid_n} (Step 4)", "fixed", grid_c, grid_s, ["cyan"] * len(grid_c)),
            ("content-aware (Step 4b)", "content", ca_centers, ca_scales, box_colors)]

    fig, axs = plt.subplots(3, 4, figsize=(16, 12))
    for r, (title, key, centers, scales, colors) in enumerate(rows):
        # col 0: frame + crop boxes
        axs[r, 0].imshow(frame)
        draw_boxes(axs[r, 0], centers, scales, colors)
        axs[r, 0].plot(n2p(gripper_center[1], W), n2p(gripper_center[0], H), "r+", ms=12, mew=2)
        axs[r, 0].set_title(f"{title}\ncrops (red+ = gripper)")
        # col 1: full canvas magnitude
        axs[r, 1].imshow(mags[key], cmap="magma", interpolation="nearest")
        axs[r, 1].set_title(f"canvas magnitude\nglobal cov={canvas_stats(mags[key])['cov']:.3f}")
        # col 2: magnitude on frame
        axs[r, 2].imshow(frame, extent=(0, W, H, 0))
        axs[r, 2].imshow(mags[key], cmap="magma", alpha=0.55, extent=(0, W, H, 0), interpolation="bilinear")
        axs[r, 2].set_title("magnitude on frame")
        # col 3: gripper-region zoom
        rstat, (r0, r1, c0, c1, gr, gc) = reg[key]
        axs[r, 3].imshow(mags[key][r0:r1, c0:c1], cmap="magma", interpolation="nearest")
        axs[r, 3].set_title(f"gripper region {r1-r0}x{c1-c0}\nregion cov={rstat['cov']:.3f}")

    for a in axs.ravel():
        a.set_xticks([]); a.set_yticks([])
    fig.suptitle("Step 4b: single vs fixed-grid vs content-aware (gripper-biased) canvas "
                 "— cyan=focus/grid, yellow=coverage crops", fontsize=12)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=105)
    plt.close(fig)
    print(f"saved {out_path}")


# --- Part 3: full episode -----------------------------------------------------
def part3_full_episode(model, device, frames, gripper_xyz, projector, path, args):
    print(f"\n===== PART 3: full episode -- content-aware vs fixed-grid, all frames =====")
    T = frames.shape[0]
    # State projection has NO cross-frame dependency, so the first frame is not a
    # special case (unlike motion frame-diff). Off-frame gripper poses are handled
    # by the clamp inside project_norm. Both edge cases handled explicitly.
    gcenters = np.stack([projector.project_norm(xyz) for xyz in gripper_xyz])  # [T,2]
    grid_vps_cache = make_grid_viewpoints(args.grid, batch=1, device=device)
    print(f"episode {path.name}: {T} frames, per-frame placement, chunks of {args.chunk_size}")

    # Aggregate gripper-region metrics per frame for BOTH methods (robust verdict
    # across all gripper positions, not just the one comparison frame).
    agg = {"fixed": {"cov": [], "mag": []}, "content": {"cov": [], "mag": []}}

    def region_metrics(final_state, t):
        mag = canvas_cell_magnitude(model.get_spatial(final_state))
        rstat, _ = gripper_region_stats(mag, gcenters[t], half=args.region_half)
        return rstat["cov"], rstat["mean"]

    _sync(device)
    t0 = time.perf_counter()
    for s in range(0, T, args.chunk_size):
        scene = frames_to_scene(frames[s:s + args.chunk_size], device)
        b = scene.shape[0]
        ca_vps, _, _ = content_aware_viewpoints(gcenters[s:s + b], device, total=args.total,
                                                coverage=args.coverage, focus_scale=args.focus_scale)
        ca_state, _ = accumulate_canvas(model, scene, ca_vps, start_state=None)
        for j in range(b):
            cov, mag = region_metrics(ca_state.canvas[j:j + 1], s + j)
            agg["content"]["cov"].append(cov); agg["content"]["mag"].append(mag)
    _sync(device)
    ca_time = time.perf_counter() - t0

    # Fixed-grid pass (same batching) for the head-to-head aggregate.
    for s in range(0, T, args.chunk_size):
        scene = frames_to_scene(frames[s:s + args.chunk_size], device)
        b = scene.shape[0]
        grid_vps = make_grid_viewpoints(args.grid, batch=b, device=device)
        fx_state, _ = accumulate_canvas(model, scene, grid_vps, start_state=None)
        for j in range(b):
            cov, mag = region_metrics(fx_state.canvas[j:j + 1], s + j)
            agg["fixed"]["cov"].append(cov); agg["fixed"]["mag"].append(mag)

    print(f"content-aware throughput: {ca_time:.2f} s / {T} frames = {ca_time/T*1000:.1f} ms/frame "
          f"({T/ca_time:.1f} fps) on {device}  (Step 4 fixed 3x3 was ~311 ms/frame; ~equal, both {args.total} glimpses)")

    fcov, ccov = float(np.mean(agg["fixed"]["cov"])), float(np.mean(agg["content"]["cov"]))
    fmag, cmag = float(np.mean(agg["fixed"]["mag"])), float(np.mean(agg["content"]["mag"]))
    wins = int(np.sum(np.array(agg["content"]["cov"]) > np.array(agg["fixed"]["cov"])))
    print(f"\nEPISODE-AVERAGE gripper-region metrics ({T} frames):")
    print(f"  CoV (structure/detail):     content {ccov:.3f} vs fixed {fcov:.3f}  ({(ccov-fcov)/fcov*100:+.0f}%)  "
          f"content-aware wins on {wins}/{T} frames")
    print(f"  magnitude (signal on grip): content {cmag:.0f} vs fixed {fmag:.0f}  ({cmag/fmag:.2f}x)")
    verdict = ("recovers" if ccov > fcov * 1.05 else "does NOT clearly recover")
    print(f"\nVERDICT: content-aware placement {verdict} gripper-region STRUCTURE (CoV) vs the fixed grid.")
    print("  It does concentrate far more signal MAGNITUDE on the gripper (by construction).")
    print("  See README Step 4b for the honest interpretation.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default="data/fetchreach_v4_random")
    parser.add_argument("--episode-index", type=int, default=0)
    parser.add_argument("--frame-index", type=int, default=0)
    parser.add_argument("--total", type=int, default=9, help="Total glimpses/frame (match Step 4's 9).")
    parser.add_argument("--coverage", type=int, default=4, help="Coarse coverage glimpses (perfect square).")
    parser.add_argument("--focus-scale", type=float, default=0.18, help="Scale of the gripper-focus glimpses.")
    parser.add_argument("--grid", type=int, default=3, help="Step 4 baseline grid N (for comparison).")
    parser.add_argument("--region-half", type=int, default=3, help="Gripper-region window half-size (cells).")
    parser.add_argument("--chunk-size", type=int, default=8)
    parser.add_argument("--out-dir", default="outputs/canvit")
    parser.add_argument("--skip-visualize", action="store_true")
    parser.add_argument("--skip-episode", action="store_true")
    args = parser.parse_args()

    device = pick_device()
    print(f"device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    projector = GripperProjector.from_camera()
    model = load_frozen_canvit(device)

    frames, path = load_episode(args.data_dir, args.episode_index)
    gripper_xyz = np.load(path)["achieved_goals"]
    frame = frames[args.frame_index]
    scene = frames_to_scene(frame, device)
    gripper_center = projector.project_norm(gripper_xyz[args.frame_index])
    print(f"source: {path.name} frame {args.frame_index}; gripper pixel="
          f"{np.round(projector.project(gripper_xyz[args.frame_index]),1)}")

    mags, reg, ca_centers, ca_scales, _ = part2_compare(model, device, frame, scene, gripper_center, args)

    if not args.skip_visualize:
        out = Path(args.out_dir) / f"contentaware_ep{args.episode_index:04d}_fr{args.frame_index:02d}.png"
        part2_visualize(frame, mags, reg, ca_centers[0], ca_scales[0], args.grid, gripper_center, out, args.region_half)

    if not args.skip_episode:
        part3_full_episode(model, device, frames, gripper_xyz, projector, path, args)

    print("\nOK -- content-aware placement run. Canvas resets per frame (temporal persistence still next).")


if __name__ == "__main__":
    main()
