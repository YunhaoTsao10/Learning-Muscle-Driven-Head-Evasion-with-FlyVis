# 基于 FlyVis 的肌肉驱动头部躲避学习

[English](README.md) | **简体中文**

EC518 课程期末项目。MuJoCo 中的一个肌肉骨骼颈部模型（MyoConverter Neck6D，72 块肌肉）通过 PPO 学习移动头部，躲开飞来的球。所有策略使用相同的控制头（MLP，2 x 256）。除了 84 个颈部数值（6 个关节角度、6 个关节速度、72 个肌肉激活度）之外，各策略的区别只在于其余的观测输入：

| `--obs-mode` | 输入 | 编码器 |
|---|---|---|
| `state` | 球相对于头部的位置和速度 | 无（作为参考） |
| `pixels` | 头部相机最近 4 帧 64 x 64 灰度图像 | NatureCNN，从头训练 |
| `flyvis` | 头部相机的 128 x 128 灰度图像 | 冻结的预训练 FlyVis，使用 T4/T5 或全部 65 种细胞类型，可选择在 6 x 6 网格上做池化 |

策略输出 12 个肌肉协同（`--action-mode synergies`），这些协同由模型的力臂计算得到。

## 安装

测试环境为 Ubuntu 22.04、Python 3.10、MuJoCo 3.2.5，仅使用 CPU。

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
flyvis download-pretrained        # 预训练 FlyVis 权重（模型 flow/0000/000）
```

任务模型 `assets/neck6d_task.xml` 会在首次使用时由原始 Neck6D XML 自动生成。

## 复现

训练五个策略（每个 300 万步）。FlyVis 的训练在 CPU 上很慢，因此请使用 2 个环境，并且一次只运行一个训练。

```bash
python3 scripts/train.py --obs-mode state  --action-mode synergies --steps 3000000
python3 scripts/train.py --obs-mode pixels --action-mode synergies --steps 3000000
python3 scripts/train.py --obs-mode flyvis --action-mode synergies --steps 3000000 --n-envs 2
python3 scripts/train.py --obs-mode flyvis --action-mode synergies --steps 3000000 --n-envs 2 --flyvis-pool 6
python3 scripts/train.py --obs-mode flyvis --action-mode synergies --steps 3000000 --n-envs 2 --flyvis-pool 6 --flyvis-cells all
```

在四种条件（normal、slow、fast、wide）下评估每个训练结果，并为每种条件保存一个 GIF。每种条件测试 50 个回合，使用策略的均值动作：

```bash
for r in evade_state_synergies evade_pixels_synergies evade_flyvis_synergies \
         evade_flyvis_synergies_t4t5_pool6 evade_flyvis_synergies_all_pool6; do
  python3 scripts/evaluate.py --run results/$r --episodes 50 --video 1
done
```

<img width="1000" height="246" alt="demo" src="https://github.com/user-attachments/assets/569c1c38-a347-4a19-92c5-dc41636ac21a" />

生成图片：

```bash
python3 scripts/plot.py       # 训练曲线 -> results/figures/curves.png
python3 scripts/visualize.py  # 头部静止时所有 FlyVis 细胞类型的响应
```

## 结果

测试成功率（均值动作，每种条件 50 个回合，一个训练种子）：

| 策略 | Normal | Slow | Fast | Wide | 平均 |
|---|---|---|---|---|---|
| State | 86% | 72% | 84% | 62% | 76% |
| CNN | 4% | 24% | 0% | 18% | 11.5% |
| FlyVis T4/T5 | 68% | 78% | 44% | 56% | 61.5% |
| FlyVis T4/T5，池化 | 90% | 58% | 86% | 84% | 79.5% |
| FlyVis 全部类型，池化 | 90% | 78% | 72% | 78% | 79.5% |

## 目录结构

```
assets/       原始 Neck6D 模型和网格文件
neck_rl/
  env.py              Gymnasium 任务：球、奖励、观测
  synergies.py        由力臂计算的 12 个肌肉协同
  flyvis_encoder.py   将冻结的 FlyVis 用作逐帧编码器
  model_builder.py    原始 XML -> 任务模型
scripts/
  train.py  evaluate.py  plot.py  visualize.py
results/      每次训练一个文件夹（model.zip、vecnormalize.pkl、config.json、
              TensorBoard 日志、eval.json、GIF），以及 figures/
```

评估训练结果时需要 `config.json` 和 `vecnormalize.pkl`。检查点、TensorBoard 日志和评估 GIF 不由 git 跟踪。

## 许可证与致谢

代码采用 MIT 许可证（见 `LICENSE`）。`assets/` 中的 Neck6D 模型由 [MyoConverter](https://github.com/MyoHub/myoconverter) 从 OpenSim 转换而来，采用 Apache 2.0 许可证。FlyVis（Lappalainen et al., Nature 2024）及其预训练权重需通过 `flyvis download-pretrained` 单独下载。
