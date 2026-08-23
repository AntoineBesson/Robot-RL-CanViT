r"""Step 2c: sanity-check recorded trajectory data.

Loads a few episodes from a collection directory (see collect_trajectories.py),
verifies internal consistency -- all arrays have matching lengths, timestamps
are strictly increasing with the expected spacing, actions lie inside the env's
bounds -- prints shape/dtype summaries, and reconstructs a short video from one
episode so you can visually confirm the recording is temporally coherent
(not corrupted, frames in order).

Examples:
    python inspect_trajectories.py                          # first episodes of the default dir
    python inspect_trajectories.py --index 7                # video for episode 7
    python inspect_trajectories.py --data-dir data/my_run --num-check 5
"""

import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np

REQUIRED_KEYS = ("frames", "states", "actions",
                 "achieved_goals", "desired_goals", "timestamps")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--data-dir", default="data/fetchreach_v4_random")
    p.add_argument("--index", type=int, default=None,
                   help="Manifest episode index for the video + detailed printout "
                        "(default: first collected).")
    p.add_argument("--num-check", type=int, default=3,
                   help="How many episodes to load and length-check.")
    p.add_argument("--out-dir", default="outputs/trajectory_inspect")
    p.add_argument("--no-video", action="store_true")
    return p.parse_args()


def save_video(frames: np.ndarray, path: Path, fps: float) -> None:
    try:
        imageio.mimsave(path, frames, fps=fps, codec="libx264",
                        pixelformat="yuv420p", macro_block_size=1)
    except Exception as exc:  # ffmpeg missing/broken -> fall back to gif
        print(f"      mp4 failed ({exc}); writing gif instead")
        imageio.mimsave(path.with_suffix(".gif"), frames, fps=max(int(round(fps)), 1))


def check_episode(data: dict, meta: dict, label: str) -> tuple[int, np.ndarray]:
    """Consistency checks shared by every inspected episode."""
    for key in REQUIRED_KEYS:
        assert key in data, f"{label}: missing array '{key}'"
    lengths = {k: len(data[k]) for k in REQUIRED_KEYS}
    assert len(set(lengths.values())) == 1, f"{label}: length mismatch across arrays: {lengths}"
    t = lengths["frames"]

    stamps = data["timestamps"]
    assert t >= 2, f"{label}: only {t} frames -- cannot verify temporal coherence"
    assert bool(np.all(np.diff(stamps) > 0)), f"{label}: timestamps not strictly increasing"
    target_period = 1.0 / meta["fps"]
    spacings = np.diff(stamps)
    assert abs(float(np.median(spacings)) - target_period) < 0.05 * target_period, \
        f"{label}: median frame spacing {np.median(spacings):.4f}s != expected {target_period:.4f}s"

    acts = data["actions"]
    assert float(acts.min()) >= -1.0001 and float(acts.max()) <= 1.0001, \
        f"{label}: actions outside [-1, 1]: [{acts.min()}, {acts.max()}]"
    assert bool(np.isfinite(data["states"]).all()), f"{label}: non-finite values in states"

    h, w = data["frames"].shape[1:3]
    assert (h, w) == (meta["height"], meta["width"]), \
        f"{label}: frame size {(h, w)} != manifest {(meta['width'], meta['height'])}"
    return t, spacings


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    manifest = json.loads((data_dir / "manifest.json").read_text())
    entries = manifest["episodes"]
    assert entries, f"no episodes listed in {data_dir / 'manifest.json'}"
    meta = {"fps": manifest["fps"], "width": manifest["width"], "height": manifest["height"]}

    start = 0 if args.index is None else args.index
    chosen = entries[start:start + args.num_check]
    primary = entries[args.index if args.index is not None else 0]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for entry in chosen:
        label = f"ep{entry['episode']:04d} ({entry['file']})"
        with np.load(data_dir / entry["file"]) as z:
            data = {k: z[k] for k in REQUIRED_KEYS}
            stored_fps = float(z["fps"])
            stored_dt = float(z["control_dt"])
            stored_env = str(z["env_id"])
            stored_seed = int(z["seed"])

        t, spacings = check_episode(data, meta, label)
        print(f"OK {label}")
        if entry["episode"] == primary["episode"]:
            print(f"   metadata      : env={stored_env} seed={stored_seed} "
                  f"fps={stored_fps:g} control_dt={stored_dt}s")
            for key in REQUIRED_KEYS:
                arr = data[key]
                print(f"   {key:<15}: shape={str(arr.shape):<18} dtype={arr.dtype}")
            print(f"   time span     : {data['timestamps'][0]:.2f}s -> "
                  f"{data['timestamps'][-1]:.2f}s "
                  f"(spacing min/median/max = {spacings.min():.3f}/"
                  f"{np.median(spacings):.3f}/{spacings.max():.3f}s)")
            print(f"   action range  : [{data['actions'].min():.3f}, "
                  f"{data['actions'].max():.3f}]")
            print(f"   gripper start : {np.round(data['achieved_goals'][0], 3)}")
            print(f"   gripper end   : {np.round(data['achieved_goals'][-1], 3)}")
            print(f"   goal          : {np.round(data['desired_goals'][0], 3)}")

            if not args.no_video:
                video_path = out_dir / f"inspect_ep{entry['episode']:04d}.mp4"
                save_video(data["frames"], video_path, stored_fps)
                try:
                    reader = imageio.get_reader(video_path)
                    n_read = reader.count_frames()
                    reader.close()
                    assert n_read == t, f"video has {n_read} frames, expected {t}"
                    print(f"   video         : {video_path} ({n_read} frames @ "
                          f"{stored_fps:g} fps, verified readable)")
                except AssertionError:
                    raise
                except Exception as exc:
                    print(f"   video         : written but could not be re-read "
                          f"for verification ({exc})")

    total = sum(e["num_frames"] for e in entries)
    print("=" * 62)
    print(f"checked {len(chosen)}/{len(entries)} episodes | ALL CHECKS PASSED "
          f"(lengths aligned, timestamps monotonic @ ~{meta['fps']:g} fps, "
          f"actions in bounds)")
    print(f"(collection holds {len(entries)} episodes, {total} timesteps total)")
    print("=" * 62)


if __name__ == "__main__":
    main()
