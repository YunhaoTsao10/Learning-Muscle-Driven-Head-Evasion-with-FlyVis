"""Train a PPO policy from scratch; each run gets its own folder in results/."""
import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.callbacks import CheckpointCallback  # noqa: E402
from stable_baselines3.common.monitor import Monitor  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize  # noqa: E402

from neck_rl.env import EnvConfig, NeckEvadeEnv  # noqa: E402


class EnvFactory:
    """Picklable callable that builds one monitored env (SubprocVecEnv needs this)."""

    def __init__(self, config, seed):
        self.config, self.seed = config, seed

    def __call__(self):
        env = Monitor(NeckEvadeEnv(self.config))  # SB3 logs rollout/success_rate from info["is_success"]
        env.reset(seed=self.seed)
        return env


def make_vec_env(config, n_envs, seed=0):
    factories = [EnvFactory(config, seed * 1000 + i) for i in range(n_envs)]
    return SubprocVecEnv(factories) if n_envs > 1 else DummyVecEnv(factories)


def normalized(venv, obs_mode):
    """Running mean/std normalization of vector observations and of the reward.
    Images are left as uint8; SB3's CNN scales them to [0, 1] itself."""
    keys = ["proprio"] + {"state": ["ball"], "flyvis": ["flyvis"], "pixels": []}[obs_mode]
    return VecNormalize(venv, norm_obs_keys=keys, norm_reward=True, clip_obs=10.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--obs-mode", choices=["state", "pixels", "flyvis"], default="state")
    ap.add_argument("--action-mode", choices=["muscles", "synergies"], default="muscles")
    ap.add_argument("--steps", type=int, default=1_000_000)
    ap.add_argument("--n-envs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--target-kl", type=float, default=0.02,
                    help="stop an update early once the policy has moved this far (KL)")
    ap.add_argument("--rollout", type=int, default=16384,
                    help="env steps collected per PPO update, summed over all envs")
    ap.add_argument("--log-std-init", type=float,
                    help="initial log std of the policy noise (default: -2, std 0.14, for muscles; "
                         "-0.5, std 0.61, for synergies)")
    ap.add_argument("--flyvis-cells", choices=["t4t5", "all"], default="t4t5",
                    help="flyvis only: T4/T5 (8 cell types) or all 65 cell types")
    ap.add_argument("--flyvis-pool", type=int, default=0,
                    help="flyvis only: 0 = every neuron; n = mean per cell type over n x n eye patches")
    ap.add_argument("--name", help="run name (default: evade_<obs_mode>[_synergies], plus FlyVis options)")
    args = ap.parse_args()
    if args.log_std_init is None:
        args.log_std_init = -0.5 if args.action_mode == "synergies" else -2.0

    config = EnvConfig(obs_mode=args.obs_mode, action_mode=args.action_mode, flyvis_pool_grid=args.flyvis_pool)
    if args.flyvis_cells == "all":
        config.flyvis_cell_types = ("all",)
    default_name = f"evade_{args.obs_mode}" + ("_synergies" if args.action_mode == "synergies" else "")
    if args.obs_mode == "flyvis" and (args.flyvis_cells != "t4t5" or args.flyvis_pool):
        default_name += f"_{args.flyvis_cells}" + (f"_pool{args.flyvis_pool}" if args.flyvis_pool else "")
    run_dir = PROJECT / "results" / (args.name or default_name)
    if run_dir.exists():
        sys.exit(f"{run_dir} already exists: delete it or pass a different --name")
    run_dir.mkdir(parents=True)
    (run_dir / "config.json").write_text(json.dumps(asdict(config), indent=2))

    venv = normalized(make_vec_env(config, args.n_envs, args.seed), args.obs_mode)
    model = PPO("MultiInputPolicy", venv, n_steps=args.rollout // args.n_envs,
                batch_size=args.rollout // 16, n_epochs=10,
                learning_rate=args.lr, target_kl=args.target_kl,
                gamma=0.99, gae_lambda=0.95, clip_range=0.2,
                policy_kwargs=dict(net_arch=[256, 256], log_std_init=args.log_std_init),
                tensorboard_log=str(run_dir), seed=args.seed, verbose=1)
    ckpt = CheckpointCallback(save_freq=max(100_000 // args.n_envs, 1), save_path=str(run_dir / "checkpoints"),
                              save_vecnormalize=True)
    model.learn(total_timesteps=args.steps, callback=ckpt)
    model.save(run_dir / "model.zip")
    venv.save(str(run_dir / "vecnormalize.pkl"))
    print(f"saved -> {run_dir}")


if __name__ == "__main__":
    main()
