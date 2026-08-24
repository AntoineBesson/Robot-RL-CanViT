r"""Step 6 (closing the gap): consolidate the four diagnostic experiments.

Reads the EvalCallback logs from the Step-6 runs and produces (1) a printed
table of deterministic-eval success rate + mean reward at 15k (and 30k where
run), and (2) a two-panel figure: the extended-budget learning curves (Exp 1)
and a 15k head-to-head bar chart across projection type, channel size K, and
normalization mode -- all against the state-based baseline.

Run (after run_step6 finishes): python compare_step6.py
"""

import argparse
from pathlib import Path

import numpy as np

# label -> (eval-log dir, budget). K=32 random/perobs at 15k is read from the
# base 30k run's 15k eval point (same config, same seed -> same trajectory).
RUNS = {
    "state (baseline)":        ("logs/s6_state_30k/eval", 30000),
    "vision K32 (baseline)":   ("logs/s6_vision_base30k/eval", 30000),
    "vision K32 learned":      ("logs/s6_vision_learned/eval", 15000),
    "vision K16":              ("logs/s6_vision_k16/eval", 15000),
    "vision K64":              ("logs/s6_vision_k64/eval", 15000),
    "vision K32 vecnorm":      ("logs/s6_vision_vecnorm/eval", 15000),
}


def load_eval(log_dir: str):
    path = Path(log_dir) / "evaluations.npz"
    if not path.exists():
        return None
    d = np.load(path)
    out = {"timesteps": d["timesteps"],
           "reward": d["results"].mean(axis=1),
           "reward_std": d["results"].std(axis=1)}
    if "successes" in d.files:
        out["success"] = d["successes"].mean(axis=1)
        out["success_std"] = d["successes"].std(axis=1)
    return out


def at(ev, t):
    """success, reward at the eval nearest timestep t (or None)."""
    if ev is None:
        return None, None
    i = int(np.argmin(np.abs(ev["timesteps"] - t)))
    if abs(ev["timesteps"][i] - t) > 1:
        return None, None
    s = ev.get("success", [None] * len(ev["timesteps"]))[i]
    return s, ev["reward"][i]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="outputs/step6/step6_compare.png")
    args = p.parse_args()

    data = {label: load_eval(d) for label, (d, _) in RUNS.items()}

    print("\nStep 6 consolidated results (deterministic eval):")
    print(f"  {'config':<26}{'success@15k':>12}{'reward@15k':>12}{'success@30k':>13}{'reward@30k':>12}")
    for label, ev in data.items():
        if ev is None:
            print(f"  {label:<26}{'(missing)':>12}")
            continue
        s15, r15 = at(ev, 15000)
        s30, r30 = at(ev, 30000)
        fs = lambda x: "-" if x is None else f"{x:.0%}"
        fr = lambda x: "-" if x is None else f"{x:.2f}"
        print(f"  {label:<26}{fs(s15):>12}{fr(r15):>12}{fs(s30):>13}{fr(r30):>12}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(15, 5.5))

    # Panel A -- Exp 1: extended-budget learning curves (state vs vision baseline).
    for label, color in [("state (baseline)", "tab:blue"),
                         ("vision K32 (baseline)", "tab:orange")]:
        ev = data[label]
        if ev and "success" in ev:
            axL.plot(ev["timesteps"], ev["success"], "-o", color=color, label=label)
    axL.axvline(15000, ls=":", color="gray", lw=1, label="Step 5 budget")
    axL.set_xlabel("timesteps"); axL.set_ylabel("eval success rate")
    axL.set_ylim(-0.02, 1.02); axL.set_title("Exp 1 -- extended budget (to 30k)")
    axL.legend(); axL.grid(alpha=0.3)

    # Panel B -- 15k head-to-head across the levers.
    order = ["state (baseline)", "vision K32 (baseline)", "vision K32 learned",
             "vision K16", "vision K64", "vision K32 vecnorm"]
    labels, succ = [], []
    for label in order:
        s, _ = at(data.get(label), 15000)
        labels.append(label.replace("vision ", "").replace(" (baseline)", "*"))
        succ.append(0 if s is None else s)
    colors = ["tab:blue"] + ["tab:orange"] * (len(order) - 1)
    bars = axR.bar(range(len(labels)), succ, color=colors)
    for b, s in zip(bars, succ):
        axR.text(b.get_x() + b.get_width() / 2, s + 0.01, f"{s:.0%}", ha="center", fontsize=9)
    axR.axhline(succ[0], ls=":", color="tab:blue", lw=1)  # state reference
    axR.set_xticks(range(len(labels))); axR.set_xticklabels(labels, rotation=25, ha="right", fontsize=9)
    axR.set_ylabel("eval success rate @ 15k"); axR.set_ylim(0, 1.05)
    axR.set_title("15k head-to-head: projection / K / normalization")

    fig.suptitle("Step 6 -- closing the state->vision gap: four diagnostic levers", fontsize=13)
    fig.tight_layout()
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
