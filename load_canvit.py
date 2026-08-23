r"""Step 3: load the frozen pretrained CanViT backbone and inspect its outputs.

CanViT (Canvas Vision Transformer, arXiv 2603.22570) is an *active-vision*
foundation model: it does not encode a whole image in one shot. It processes a
scene through **glimpses** sampled at **viewpoints** and accumulates them into a
recurrent, scene-wide latent **canvas** (its "memory"). A single forward pass is
one glimpse into that canvas state. It separates two streams:

  - "thinking"  (retinotopic, backbone-level) -> per-glimpse patch tokens + a
                 recurrent global CLS token.
  - "memory"    (spatiotopic, canvas-level)    -> a 32x32 grid of canvas cells,
                 a persistent scene-wide workspace, linearly decodable to the
                 DINOv3 teacher space it was distilled from.

This script does NOT train anything. It (Part 1) loads the frozen checkpoint,
runs one recorded frame through it and prints every output component labelled,
then (Part 2) runs a whole recorded episode to check batching + throughput.

Bridging our data: recorded frames are 224x224x3 uint8 (step 2). CanViT's native
scene resolution is 512x512, so each frame is upscaled 224 -> 512 (bilinear) and
ImageNet-normalized before a single full-scene glimpse (128px) is sampled from it.

Run:  python load_canvit.py                 # part 1 (one frame) + part 2 (one episode)
      python load_canvit.py --episode-index 7 --frame-index 3
      python load_canvit.py --skip-episode   # part 1 only
"""

import argparse
import os
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")  # Windows cache w/o Dev Mode

import numpy as np
import torch
from PIL import Image

from canvit_pytorch import CanViTForPretrainingHFHub, Viewpoint, sample_at_viewpoint
from canvit_pytorch.checkpoints import FLAGSHIP_PRETRAIN_REPO
from canvit_pytorch.preprocess import preprocess

# --- CanViT interface constants (verified against canvit-pytorch 0.1.10) -------
CHECKPOINT = FLAGSHIP_PRETRAIN_REPO  # canvit/canvitb16-add-vpe-pretrain-g128px-s512px-in21k-dv3b16-2026-02-02
SCENE_PX = 512     # CanViT's native scene resolution (preprocess target)
GLIMPSE_PX = 128   # glimpse crop size in pixels; full_scene glimpse = whole scene at this res
CANVAS_GRID = 32   # canvas spatial side length in tokens (32x32 = 1024 cells)
DEFAULT_DATA_DIR = "data/fetchreach_v4_random"

_PREPROCESS = preprocess(SCENE_PX)  # Resize(512) -> CenterCrop(512) -> ToTensor -> ImageNet-normalize


def pick_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_frozen_canvit(device: torch.device) -> CanViTForPretrainingHFHub:
    """Download (first run) + load the pretrained CanViT, frozen and in eval mode."""
    model = CanViTForPretrainingHFHub.from_pretrained(CHECKPOINT).to(device).eval()
    model.requires_grad_(False)
    return model


def frames_to_scene(frames: np.ndarray, device: torch.device) -> torch.Tensor:
    """(T,H,W,3) or (H,W,3) uint8 -> [B,3,512,512] float32, ImageNet-normalized.

    Our recorded frames are square 224x224, so Resize(512) upscales with no crop
    (CenterCrop(512) is a no-op on an already-512 square) -- no aspect distortion.
    """
    if frames.ndim == 3:
        frames = frames[None]
    batch = torch.stack([_PREPROCESS(Image.fromarray(f)) for f in frames])
    return batch.to(device)


def encode_scene(model: CanViTForPretrainingHFHub, scene: torch.Tensor):
    """One full-scene glimpse per image. scene: [B,3,512,512] -> CanViTOutput (batched)."""
    batch_size = scene.shape[0]
    state = model.init_state(batch_size=batch_size, canvas_grid_size=CANVAS_GRID)  # on model device
    vp = Viewpoint.full_scene(batch_size=batch_size, device=scene.device)
    glimpse = sample_at_viewpoint(spatial=scene, viewpoint=vp, glimpse_size_px=GLIMPSE_PX)
    with torch.inference_mode():
        return model(glimpse=glimpse, state=state, viewpoint=vp)


def load_episode(data_dir: str, index: int) -> tuple[np.ndarray, Path]:
    files = sorted(Path(data_dir).glob("ep*.npz"))
    if not files:
        raise FileNotFoundError(f"No ep*.npz found in {data_dir} -- run collect_trajectories.py first.")
    if not 0 <= index < len(files):
        raise IndexError(f"episode index {index} out of range (found {len(files)} episodes)")
    path = files[index]
    return np.load(path)["frames"], path


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def describe_outputs(model: CanViTForPretrainingHFHub, out) -> None:
    """Print every CanViT output component, labelled by what it is."""
    canvas = out.state.canvas                       # [B, 16 registers + 1024 spatial, 1024]
    spatial = model.get_spatial(canvas)             # [B, 1024, 1024] (registers dropped)
    B = canvas.shape[0]
    grid = spatial.unflatten(1, (CANVAS_GRID, CANVAS_GRID))
    teacher = model.predict_teacher_scene(canvas)   # [B, 1024, 768] canvas -> DINOv3 space

    def line(label, t, note):
        print(f"  {label:<34} {str(tuple(t.shape)):<22} {str(t.dtype):<14} {note}")

    print("  --- MEMORY stream (spatiotopic canvas / scene-wide working memory) ---")
    line("state.canvas", canvas, f"{model.n_canvas_registers} canvas-registers + {CANVAS_GRID}x{CANVAS_GRID} spatial cells")
    line("get_spatial(canvas)", spatial, f"spatial cells only -> grid {tuple(grid.shape)}")
    line("predict_teacher_scene(canvas)", teacher, "canvas linearly decoded to DINOv3-ViT-B/16 features")
    print("  --- THINKING stream (retinotopic backbone-level) ---")
    line("local_patches", out.local_patches, "this glimpse's patch tokens (8x8 for a 128px glimpse @ patch16)")
    line("state.recurrent_cls", out.state.recurrent_cls, "global CLS token, persists/recurs across glimpses")
    if out.vpe is not None:
        line("vpe", out.vpe, "processed viewpoint-position encoding token")
    print(f"  (batch size B = {B})")


def part1_single_frame(model, device, frames, path, frame_index, n_timed=20) -> None:
    print(f"\n===== PART 1: single frame smoke test =====")
    frame = frames[frame_index]
    print(f"source: {path.name}  frame {frame_index}  raw {frame.shape} {frame.dtype} "
          f"range[{frame.min()},{frame.max()}]")
    scene = frames_to_scene(frame, device)
    print(f"preprocessed scene: {tuple(scene.shape)} {scene.dtype} "
          f"range[{scene.min():.2f},{scene.max():.2f}]  (224 -> {SCENE_PX} upscale + ImageNet-norm)")

    for _ in range(3):          # warm up (CUDA autotune/allocator) before timing
        encode_scene(model, scene)
    _sync(device)
    t0 = time.perf_counter()
    for _ in range(n_timed):
        out = encode_scene(model, scene)
    _sync(device)
    ms = (time.perf_counter() - t0) / n_timed * 1000

    print("outputs:")
    describe_outputs(model, out)
    print(f"warm inference: {ms:.1f} ms/frame on {device} (avg of {n_timed}, single full-scene glimpse)")


def part2_full_episode(model, device, frames, path, chunk_size) -> None:
    print(f"\n===== PART 2: full episode =====")
    T = frames.shape[0]
    print(f"episode {path.name}: {T} frames, encoding in chunks of {chunk_size}")

    _sync(device)
    t0 = time.perf_counter()
    canvas_parts, cls_parts, patch_parts = [], [], []
    for s in range(0, T, chunk_size):
        chunk = frames[s:s + chunk_size]
        out = encode_scene(model, frames_to_scene(chunk, device))
        canvas_parts.append(model.get_spatial(out.state.canvas).cpu())  # -> CPU to keep VRAM flat
        cls_parts.append(out.state.recurrent_cls.cpu())
        patch_parts.append(out.local_patches.cpu())
    _sync(device)
    total = time.perf_counter() - t0

    canvas = torch.cat(canvas_parts).unflatten(1, (CANVAS_GRID, CANVAS_GRID))  # [T,32,32,1024]
    cls = torch.cat(cls_parts)          # [T,1,768]
    patches = torch.cat(patch_parts)    # [T,64,768]
    print("stacked over the whole episode (T = timesteps):")
    print(f"  canvas spatial grid   {tuple(canvas.shape)}   [T, 32, 32, canvas_dim] (memory)")
    print(f"  recurrent_cls         {tuple(cls.shape)}      [T, 1, 768] (thinking, global)")
    print(f"  local_patches         {tuple(patches.shape)}     [T, 64, 768] (thinking, retinotopic)")
    print(f"episode throughput: {total:.2f} s for {T} frames = {total / T * 1000:.1f} ms/frame "
          f"({T / total:.1f} frames/s) on {device}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    parser.add_argument("--episode-index", type=int, default=0)
    parser.add_argument("--frame-index", type=int, default=0, help="Which frame within the episode for Part 1.")
    parser.add_argument("--chunk-size", type=int, default=16, help="Frames per forward in Part 2 (VRAM knob).")
    parser.add_argument("--skip-episode", action="store_true", help="Run Part 1 only.")
    args = parser.parse_args()

    device = pick_device()
    print(f"device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    print(f"checkpoint: {CHECKPOINT}")

    t0 = time.perf_counter()
    model = load_frozen_canvit(device)
    n_params = sum(p.numel() for p in model.parameters())
    frozen = not any(p.requires_grad for p in model.parameters())
    print(f"loaded in {time.perf_counter() - t0:.1f} s | {n_params / 1e6:.1f}M params | "
          f"frozen={frozen} eval={not model.training} | patch={model.backbone.patch_size_px} "
          f"embed_dim={model.backbone.embed_dim} blocks={model.backbone.n_blocks} canvas_dim={model.canvas_dim}")

    frames, path = load_episode(args.data_dir, args.episode_index)
    part1_single_frame(model, device, frames, path, args.frame_index)
    if not args.skip_episode:
        part2_full_episode(model, device, frames, path, args.chunk_size)
    print("\nOK -- CanViT loaded, ran on recorded frames, outputs inspected.")


if __name__ == "__main__":
    main()
