"""Evaluate a trained run in the normal, slow, fast and wide conditions; writes eval.json and optional GIFs."""
import argparse
import json
import sys
from dataclasses import fields, replace
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from neck_rl.env import EnvConfig, NeckEvadeEnv  # noqa: E402

CONDITIONS = {
    "normal": {},
    "slow": dict(speed=(1.5, 2.5)),
    "fast": dict(speed=(3.5, 4.5)),
    "wide": dict(approach_cone_deg=(35.0, 20.0), aim_offset=0.12),
}


class Agent:
    """A trained PPO policy with the observation normalisation it was trained with.
    It acts with the mean of its Gaussian action distribution."""

    def __init__(self, run_dir):
        from stable_baselines3 import PPO
        from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
        self.model = PPO.load(run_dir / "model.zip", device="cpu")
        dummy = DummyVecEnv([lambda: NeckEvadeEnv(self.config_from(run_dir))])
        self.norm = VecNormalize.load(str(run_dir / "vecnormalize.pkl"), dummy)
        self.norm.training = False

    @staticmethod
    def config_from(run_dir):
        """EnvConfig saved by train.py; keys of removed options (e.g. "task") are skipped."""
        raw = json.loads((run_dir / "config.json").read_text())
        known = {f.name for f in fields(EnvConfig)}
        return EnvConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in raw.items() if k in known})

    def act(self, obs):
        obs = self.norm.normalize_obs({k: v[None] for k, v in obs.items()})
        return self.model.predict(obs, deterministic=True)[0][0]


class Evaluator:
    def __init__(self, agent, base_config, episodes, n_videos, out_dir):
        self.agent, self.base, self.episodes = agent, base_config, episodes
        self.n_videos, self.out_dir = n_videos, out_dir

    def run_condition(self, name, overrides, seed):
        env = NeckEvadeEnv(replace(self.base, **overrides),
                           render_mode="rgb_array" if self.n_videos else None)
        rows = []
        for ep in range(self.episodes):
            obs, _ = env.reset(seed=seed + ep)
            frames, ret, uprights, efforts, done = [], 0.0, [], [], False
            while not done:
                obs, r, term, trunc, info = env.step(self.agent.act(obs))
                ret += r
                uprights.append(info["upright"])
                efforts.append(info["effort"])
                done = term or trunc
                if ep < self.n_videos:
                    frames.append(env.render())
            rows.append(dict(success=info["is_success"], hit=info["hit"], fell=info["fell"],
                             min_clearance_cm=100 * info["min_clearance"], ret=ret,
                             upright=np.mean(uprights), effort=np.mean(efforts)))
            if frames:
                self.save_gif(frames, self.out_dir / f"video_{name}_{ep}.gif")
        env.close()
        return {k: round(float(np.mean([r[k] for r in rows])), 3) for k in rows[0]}

    @staticmethod
    def save_gif(frames, path, every=2, scale=1, slow_motion=2):
        """GIF opens in any image viewer (no codec needed). Keeps every 2nd frame and
        plays at half speed (each frame = 20 ms of sim, shown for 40 ms)."""
        from PIL import Image
        images = [Image.fromarray(f[::scale, ::scale]) for f in frames[::every]]
        ms = int(every * 10 * slow_motion)
        images[0].save(path, save_all=True, append_images=images[1:], duration=ms, loop=0)

    def run(self, seed=1000):
        return {name: self.run_condition(name, ov, seed) for name, ov in CONDITIONS.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True, help="run directory from train.py")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--video", type=int, default=0, help="GIF videos per condition")
    args = ap.parse_args()

    config = Agent.config_from(args.run)
    out_file = args.run / "eval.json"
    agent = Agent(args.run)
    results = Evaluator(agent, config, args.episodes, args.video, args.run).run()
    out_file.write_text(json.dumps(results, indent=2))
    cols = list(next(iter(results.values())))
    print(f"{'condition':10s}" + "".join(f"{c:>17s}" for c in cols))
    for name, res in results.items():
        print(f"{name:10s}" + "".join(f"{res[c]:17.3f}" for c in cols))
    print(f"saved -> {out_file}")


if __name__ == "__main__":
    main()
