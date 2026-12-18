"""Record all 65 FlyVis cell types during one episode (head held still, or driven by --run) as a GIF and plots."""
import argparse
import sys
from pathlib import Path

import matplotlib
import mujoco
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from evaluate import Agent, Evaluator  # noqa: E402
from neck_rl.env import EnvConfig, NeckEvadeEnv  # noqa: E402
from neck_rl.flyvis_encoder import ALL, FlyVisStepEncoder  # noqa: E402

STAGES = [("photoreceptor and lamina", [("R1", ""), ("L1", "ON"), ("L2", "OFF")]),
          ("medulla", [("Mi1", "ON"), ("Tm3", "ON"), ("Tm1", "OFF"), ("Tm2", "OFF")]),
          ("T4: ON motion", [(f"T4{d}", "") for d in "abcd"]),
          ("T5: OFF motion", [(f"T5{d}", "") for d in "abcd"])]
CELLS = tuple(name for _, cells in STAGES for name, _ in cells)
TOP_COLUMNS = 10


class EpisodeRecorder:
    """Run one episode; keep the side-view frames and the activity of all 65 cell types.
    Without an agent the head is held still: the neck pose is restored after every step."""

    def __init__(self, agent, config):
        self.agent = agent
        self.env = NeckEvadeEnv(config, render_mode="rgb_array")
        self.encoder = FlyVisStepEncoder(ALL, config.flyvis_render_size)
        self.types = list(self.encoder.cell_types)                          # connectome order
        node_types = np.array(self.encoder.network.connectome.nodes.type[:]).astype(str)
        bounds = np.cumsum([0] + [int((node_types == t).sum()) for t in self.types])
        self.slices = {t: slice(bounds[k], bounds[k + 1]) for k, t in enumerate(self.types)}

    def record(self, seed):
        env, size = self.env, self.env.cfg.flyvis_render_size
        obs, _ = env.reset(seed=seed)
        pose = env.data.qpos.copy()
        activity = [self.encoder.reset(env._camera_gray(size))]
        frames, times, done = [env.render()], [env.data.time], False
        while not done:
            action = self.agent.act(obs) if self.agent else np.zeros(env.action_space.shape, np.float32)
            obs, _, term, trunc, info = env.step(action)
            done = term or trunc
            if not self.agent:
                env.data.qpos[:], env.data.qvel[:] = pose, 0.0
                mujoco.mj_forward(env.model, env.data)
            activity.append(self.encoder.step(env._camera_gray(size)))
            frames.append(env.render())
            times.append(env.data.time)
        events = dict(launch=env.ball.launch_time, passed=env.ball.pass_time,
                      outcome="dodged" if info["is_success"] else "hit" if info["hit"] else "fell")
        activity = np.array(activity)
        return frames, np.array(times), activity - activity[0], events

    def pathway(self, change):
        """(T, 15, 721) change of the 15 pathway cell types."""
        return np.stack([change[:, self.slices[t]] for t in CELLS], axis=1)

    def responses(self, change):
        """(T, 65) response of every cell type: mean |change| of its 10 most changed neurons."""
        return np.stack([np.sort(np.abs(change[:, self.slices[t]]), axis=1)[:, -TOP_COLUMNS:].mean(axis=1)
                         for t in self.types], axis=1)


class ActivityMovie:
    """Side view + one hexagonal map per cell type, frame by frame, as GIF frames."""

    def __init__(self, centres):
        self.x, self.y = centres[:, 1], -centres[:, 0]        # image column -> x, row -> -y

    def frames(self, side_frames, times, change, events, every=2):
        scale = np.maximum(np.percentile(np.abs(change), 99, axis=(0, 2)), 1e-6)
        fig = plt.figure(figsize=(14, 6.4), dpi=72)
        grid = fig.add_gridspec(4, 6, width_ratios=[1.5, 1.5, 1, 1, 1, 1])
        side_ax = fig.add_subplot(grid[:, :2])
        side = side_ax.imshow(side_frames[0])
        side_ax.axis("off")
        dots, i = [], 0
        for row, (_, cells) in enumerate(STAGES):
            for col, (name, path) in enumerate(cells):
                ax = fig.add_subplot(grid[row, 2 + col])
                dots.append(ax.scatter(self.x, self.y, c=change[0, i], s=10, marker="h", cmap="RdBu_r",
                                       vmin=-scale[i], vmax=scale[i], linewidths=0))
                ax.set_title(f"{name} ({path})" if path else name, fontsize=11)
                ax.set_aspect("equal")
                ax.axis("off")
                i += 1
        note = fig.add_subplot(grid[0, 5])
        note.axis("off")
        note.text(0, 0.5, "colour: change since start\nred = up, blue = down", fontsize=10, va="center")
        title = fig.suptitle("", fontsize=13)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        images = []
        for k in range(0, len(times), every):
            side.set_data(side_frames[k])
            for d, values in zip(dots, change[k]):
                d.set_array(values)
            title.set_text(f"t = {times[k]:.2f} s   {self.phase(times[k], events)}")
            fig.canvas.draw()
            images.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
        plt.close(fig)
        return images

    @staticmethod
    def phase(t, events):
        if t < events["launch"]:
            return "ball waiting"
        if t < events["passed"]:
            return f"ball flying, arrives in {events['passed'] - t:.2f} s"
        return f"ball passed ({events['outcome']})"


class ResponsePlot:
    """Response of every cell type over time, one panel per stage of the pathway."""

    @staticmethod
    def save(times, top, events, path):
        """top: (T, 15) responses of the pathway cell types."""
        response = top / np.maximum(top.max(axis=0), 1e-9)
        fig, axes = plt.subplots(1, len(STAGES), figsize=(15, 3.4), sharey=True)
        i = 0
        for ax, (stage, cells) in zip(axes, STAGES):
            for name, p in cells:
                ax.plot(times, response[:, i], lw=1.6, label=f"{name} ({p})" if p else name)
                i += 1
            ax.axvspan(events["launch"], events["passed"], color="#999999", alpha=0.15, lw=0)
            ax.axvline(events["passed"], color="#555555", lw=1, ls="--")
            ax.set_title(stage, fontsize=11)
            ax.set_xlabel("time (s)", fontsize=10)
            ax.tick_params(labelsize=9)
            ax.legend(fontsize=9, loc="upper left")
            ax.grid(alpha=0.3)
        axes[0].set_ylabel(f"response (top {TOP_COLUMNS} columns,\nscaled to max)", fontsize=10)
        fig.suptitle(f"grey: ball flying, dashed: ball reaches the head ({events['outcome']})", fontsize=11)
        fig.tight_layout()
        fig.savefig(path, dpi=130)
        plt.close(fig)


class AllTypesPlot:
    """All 65 cell types: when they respond (heat map) and how strongly (bars).
    Sized for the full text width of a two-column paper (7.16 in)."""

    @staticmethod
    def save(times, response, types, events, path):
        timing = response / np.maximum(response.max(axis=0), 1e-9)
        n = len(types)
        fig, (ax, bar) = plt.subplots(2, 1, figsize=(7.16, 3.6), sharex=True,
                                      gridspec_kw=dict(height_ratios=[2, 1]))
        ax.imshow(timing, aspect="auto", cmap="magma", interpolation="nearest", origin="lower",
                  extent=(-0.5, n - 0.5, times[0], times[-1]))
        for t in (events["launch"], events["passed"]):
            ax.axhline(t, color="#4FC3F7", lw=1.0, ls="--")
        ax.set_ylabel("time (s)", fontsize=7)
        ax.set_title("response over time, scaled per cell type (dashed: launch, contact)", fontsize=8)
        ax.tick_params(labelsize=6)
        peak = response.max(axis=0)
        bar.bar(range(n), peak, width=0.8,
                color=["#C00000" if t.startswith(("T4", "T5")) else "#1F3A68" for t in types])
        bar.set_ylabel("largest\nresponse", fontsize=7)
        bar.set_xticks(range(n))
        bar.set_xticklabels(types, rotation=90, fontsize=6)
        bar.tick_params(axis="y", labelsize=6)
        bar.set_xlim(-0.5, n - 0.5)
        bar.grid(axis="y", alpha=0.3)
        fig.tight_layout(pad=0.3, h_pad=0.4)
        fig.savefig(path, dpi=300)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, help="run directory from train.py (default: head held still)")
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--seed", type=int, default=2000)
    args = ap.parse_args()

    if args.run:
        agent, config = Agent(args.run), Agent.config_from(args.run)
        out_dir, stem = args.run, "flyvis"
    else:
        agent, config = None, EnvConfig(action_mode="synergies")
        out_dir, stem = PROJECT / "results" / "figures", "flyvis_still"
    out_dir.mkdir(parents=True, exist_ok=True)

    recorder = EpisodeRecorder(agent, config)
    movie = ActivityMovie(recorder.encoder.eye.receptor_centers.numpy())
    for ep in range(args.episodes):
        side_frames, times, change, events = recorder.record(args.seed + ep)
        path = out_dir / f"{stem}_{args.seed + ep}"
        response = recorder.responses(change)
        Evaluator.save_gif(movie.frames(side_frames, times, recorder.pathway(change), events),
                           path.with_suffix(".gif"), every=1, slow_motion=4)
        ResponsePlot.save(times, response[:, [recorder.types.index(t) for t in CELLS]], events,
                          f"{path}_pathway.png")
        AllTypesPlot.save(times, response, recorder.types, events, f"{path}_all.png")
        print(f"{events['outcome']:7s} -> {path}.gif, _pathway.png, _all.png")
    recorder.env.close()


if __name__ == "__main__":
    main()
