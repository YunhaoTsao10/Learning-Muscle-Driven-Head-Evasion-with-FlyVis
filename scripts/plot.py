"""Plot training curves from the TensorBoard logs to results/figures/curves.png."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator  # noqa: E402

PROJECT = Path(__file__).resolve().parents[1]
LABELS = {"evade_state_synergies": "state", "evade_pixels_synergies": "CNN",
          "evade_flyvis_synergies": "FlyVis T4/T5",
          "evade_flyvis_synergies_t4t5_pool6": "FlyVis T4/T5, pooled",
          "evade_flyvis_synergies_all_pool6": "FlyVis all types, pooled"}
TAGS = {"rollout/ep_rew_mean": "episode return",
        "rollout/ep_len_mean": "episode length (steps of 10 ms)",
        "rollout/success_rate": "success rate (evade)"}


class TrainingLog:
    """Scalar curves of one training session, i.e. one TensorBoard event file.
    Each file is its own line, labelled by LABELS or else by its run folder."""

    def __init__(self, event_file):
        acc = EventAccumulator(str(event_file))
        acc.Reload()
        run = event_file.parents[1].name
        self.name = LABELS.get(run, run)
        self.curves = {tag: ([e.step for e in acc.Scalars(tag)], [e.value for e in acc.Scalars(tag)])
                       if tag in acc.Tags()["scalars"] else ([], []) for tag in TAGS}


def main():
    results = PROJECT / "results"
    names = sys.argv[1:] or sorted(p.name for p in results.iterdir() if p.is_dir())
    runs = [TrainingLog(f) for n in names for f in sorted((results / n).glob("PPO_*/events.out.tfevents.*"))]
    fig, axes = plt.subplots(1, len(TAGS), figsize=(5 * len(TAGS), 3.6))
    for ax, (tag, label) in zip(axes, TAGS.items()):
        for run in runs:
            steps, values = run.curves[tag]
            if steps:
                ax.plot(steps, values, label=run.name)
        ax.set_title(label)
        ax.set_xlabel("environment steps")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    out = results / "figures" / "curves.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
