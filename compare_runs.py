r"""Step 5 (Part 3): compare state-based (Step 1) vs CanViT-vision (Step 5) PPO.

Reads the EvalCallback logs (`evaluations.npz`) written by train_baseline.py and
train_vision.py and plots matched learning curves -- deterministic-eval success
rate and mean reward vs timesteps -- for the two observation modalities trained
at the SAME timestep budget on the SAME env. This is the headline research
comparison: can PPO learn FetchReach from the CanViT canvas (vision + a
privileged-state glimpse heuristic) about as well as from privileged state?

Run (after both trainings finish):
    python compare_runs.py --state-log logs/cmp_state/eval \
                           --vision-log logs/cmp_vision/eval \
                           --out outputs/step5/compare.png
"""

import argparse
from pathlib import Path

import numpy as np


def load_eval(log_dir: Path) -> dict:
    """Load an EvalCallback evaluations.npz -> per-eval timesteps, reward, success."""
    path = Path(log_dir) / "evaluations.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found -- did that training run finish?")
    d = np.load(path)
    ts = d["timesteps"]
    reward_mean = d["results"].mean(axis=1)
    reward_std = d["results"].std(axis=1)
    out = {"timesteps": ts, "reward_mean": reward_mean, "reward_std": reward_std}
    if "successes" in d.files:
        succ = d["successes"]                      # [n_evals, n_episodes]
        out["success_mean"] = succ.mean(axis=1)
        out["success_std"] = succ.std(axis=1)
    return out


def summarize(label: str, ev: dict) -> None:
    last_r = ev["reward_mean"][-1]
    line = f"  {label:<22} final eval reward={last_r:8.3f}"
    if "success_mean" in ev:
        best_s = ev["success_mean"].max()
        last_s = ev["success_mean"][-1]
        line += f" | success final={last_s:.0%} best={best_s:.0%}"
    line += f" | evals={len(ev['timesteps'])} @ up to {int(ev['timesteps'][-1])} steps"
    print(line)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--state-log", default="logs/cmp_state/eval")
    p.add_argument("--vision-log", default="logs/cmp_vision/eval")
    p.add_argument("--state-label", default="state (Step 1)")
    p.add_argument("--vision-label", default="CanViT canvas (Step 5)")
    p.add_argument("--out", default="outputs/step5/compare.png")
    p.add_argument("--title", default="FetchReach PPO: privileged state vs CanViT-canvas vision")
    args = p.parse_args()

    state = load_eval(args.state_log)
    vision = load_eval(args.vision_log)

    print("Comparison summary:")
    summarize(args.state_label, state)
    summarize(args.vision_label, vision)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    have_success = "success_mean" in state and "success_mean" in vision
    ncols = 2 if have_success else 1
    fig, axes = plt.subplots(1, ncols, figsize=(7.5 * ncols, 5.0), squeeze=False)
    axes = axes[0]

    col = 0
    if have_success:
        ax = axes[col]; col += 1
        for ev, label, c in [(state, args.state_label, "tab:blue"),
                             (vision, args.vision_label, "tab:orange")]:
            ax.plot(ev["timesteps"], ev["success_mean"], "-o", color=c, label=label)
            ax.fill_between(ev["timesteps"],
                            np.clip(ev["success_mean"] - ev["success_std"], 0, 1),
                            np.clip(ev["success_mean"] + ev["success_std"], 0, 1),
                            color=c, alpha=0.15)
        ax.set_xlabel("timesteps"); ax.set_ylabel("eval success rate")
        ax.set_ylim(-0.02, 1.02); ax.set_title("Success rate"); ax.legend(); ax.grid(alpha=0.3)

    ax = axes[col]
    for ev, label, c in [(state, args.state_label, "tab:blue"),
                         (vision, args.vision_label, "tab:orange")]:
        ax.plot(ev["timesteps"], ev["reward_mean"], "-o", color=c, label=label)
        ax.fill_between(ev["timesteps"],
                        ev["reward_mean"] - ev["reward_std"],
                        ev["reward_mean"] + ev["reward_std"], color=c, alpha=0.15)
    ax.set_xlabel("timesteps"); ax.set_ylabel("mean eval reward")
    ax.set_title("Mean eval reward"); ax.legend(); ax.grid(alpha=0.3)

    fig.suptitle(args.title, fontsize=12)
    fig.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
