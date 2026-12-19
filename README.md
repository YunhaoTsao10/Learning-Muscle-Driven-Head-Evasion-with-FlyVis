# Learning Muscle-Driven Head Evasion with FlyVis

**English** | [简体中文](README_zh.md)

EC518 final project. A musculoskeletal neck model (MyoConverter Neck6D, 72 muscles)
in MuJoCo learns with PPO to move the head out of the path of a thrown ball.
All policies share the same control head (MLP, 2 x 256) and differ only in what
they observe besides the 84 neck values (6 joint angles, 6 velocities, 72 muscle
activations):

| `--obs-mode` | Input | Encoder |
|---|---|---|
| `state` | ball position and velocity relative to the head | none (reference) |
| `pixels` | last 4 gray 64 x 64 head-camera frames | NatureCNN, trained from scratch |
| `flyvis` | gray 128 x 128 head-camera frames | frozen pretrained FlyVis, T4/T5 or all 65 cell types, optionally pooled on a 6 x 6 grid |

The policy outputs 12 muscle synergies (`--action-mode synergies`), computed from
the moment arms of the model.

## Setup

Tested on Ubuntu 22.04, Python 3.10, MuJoCo 3.2.5, CPU only.

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
flyvis download-pretrained        # pretrained FlyVis weights (model flow/0000/000)
```

The task model `assets/neck6d_task.xml` is built from the original Neck6D XML
automatically on first use.

## Reproduce

Train the five policies (3 M steps each). FlyVis runs are slow on a CPU, so use
2 environments and run one training at a time.

```bash
python3 scripts/train.py --obs-mode state  --action-mode synergies --steps 3000000
python3 scripts/train.py --obs-mode pixels --action-mode synergies --steps 3000000
python3 scripts/train.py --obs-mode flyvis --action-mode synergies --steps 3000000 --n-envs 2
python3 scripts/train.py --obs-mode flyvis --action-mode synergies --steps 3000000 --n-envs 2 --flyvis-pool 6
python3 scripts/train.py --obs-mode flyvis --action-mode synergies --steps 3000000 --n-envs 2 --flyvis-pool 6 --flyvis-cells all
```

Evaluate each run in four conditions (normal, slow, fast, wide; 50 episodes each,
mean action) and save one GIF per condition:

```bash
for r in evade_state_synergies evade_pixels_synergies evade_flyvis_synergies \
         evade_flyvis_synergies_t4t5_pool6 evade_flyvis_synergies_all_pool6; do
  python3 scripts/evaluate.py --run results/$r --episodes 50 --video 1
done
```


<img width="1000" height="246" alt="demo" src="https://github.com/user-attachments/assets/569c1c38-a347-4a19-92c5-dc41636ac21a" />

Figures:

```bash
python3 scripts/plot.py       # training curves -> results/figures/curves.png
python3 scripts/visualize.py  # responses of all FlyVis cell types, head held still
```

## Results

Test success rate (mean action, 50 episodes per condition, one training seed):

| Policy | Normal | Slow | Fast | Wide | Mean |
|---|---|---|---|---|---|
| State | 86% | 72% | 84% | 62% | 76% |
| CNN | 4% | 24% | 0% | 18% | 11.5% |
| FlyVis T4/T5 | 68% | 78% | 44% | 56% | 61.5% |
| FlyVis T4/T5, pooled | 90% | 58% | 86% | 84% | 79.5% |
| FlyVis all types, pooled | 90% | 78% | 72% | 78% | 79.5% |


## Layout

```
assets/       original Neck6D model and meshes
neck_rl/
  env.py              Gymnasium task: ball, reward, observations
  synergies.py        12 muscle synergies from moment arms
  flyvis_encoder.py   frozen FlyVis as a frame-by-frame encoder
  model_builder.py    original XML -> task model
scripts/
  train.py  evaluate.py  plot.py  visualize.py
results/      one folder per run (model.zip, vecnormalize.pkl, config.json,
              TensorBoard logs, eval.json, GIFs) and figures/
```

`config.json` and `vecnormalize.pkl` are needed to evaluate a run. Checkpoints,
TensorBoard logs and evaluation GIFs are not tracked by git.

## License and credits

Code: MIT (see `LICENSE`). The Neck6D model in `assets/` was converted from
OpenSim by [MyoConverter](https://github.com/MyoHub/myoconverter) and is licensed
under Apache 2.0. FlyVis (Lappalainen et al., Nature 2024) and its pretrained
weights are downloaded separately with `flyvis download-pretrained`.
