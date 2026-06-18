# SideNet

<p>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.x-blue.svg">
  <img alt="PyTorch" src="https://img.shields.io/badge/Framework-PyTorch-ee4c2c.svg">
  <img alt="Task" src="https://img.shields.io/badge/Task-Cone%20Left%2FRight-yellow.svg">
  <img alt="License" src="https://img.shields.io/badge/License-MIT-green.svg">
</p>

**FSD（大学生无人方程式）锥桶左右（Left / Right）分类器。** SideNet 是一个轻量神经网络，挂在 3D 检测器（如 PointPillars / CenterPoint）**之后**，对每个检测到的锥桶判定它属于赛道**左边界**还是**右边界**。训练数据由配套的 [bitfsd-generator](https://github.com/Functionhx/bitfsd-generator) 产出。

> 📖 本文档**以中文为主**，English version is available [below ↓](#english)

---

## 🎯 解决什么问题

FSD 比赛里赛车靠锥桶识别赛道边界：**蓝桶 = 左边界、黄桶 = 右边界**。但 PointPillars 等 3D 检测器通常只回答「这里有一个锥桶」，输出标签统一是 `Cone`，**不区分左右**。左右信息要么靠手工几何规则（离中线左侧 = Left），要么干脆不做。

SideNet 把「左右分类」单独拎出来做成一个后处理网络：输入检测到的锥桶坐标，输出每个锥桶的 Left / Right 标签。

### 为什么是「两阶段」而不是端到端

检测器的输出路径（`argmax → NMS`）**不可微**，梯度无法从左右分类回传到检测器。因此 SideNet **只能两阶段**：检测器先出框，SideNet 在 GT / 检测坐标上独立训练。详见 [`docs/backprop_and_differentiability.md`](docs/backprop_and_differentiability.md)。

---

## 📊 Benchmark

单赛道内随机 80/20 切分，714 帧、约 22000 个锥桶：

| 方法            | 验证准确率   | 参数量 | 核心思路                          |
| --------------- | ----------- | ------ | --------------------------------- |
| k-NN (k=5)      | 47.3%       | 0      | 纯几何近邻投票，约等于瞎猜        |
| PointNet        | 79.9%       | 1.1M   | 全局 max pool                     |
| PointNet++      | 83.1%       | 65K    | 层次采样 + 插值                   |
| Transformer     | 92.4%       | 100K   | 自注意力，跨锥桶看相对位置        |
| **DGCNN**       | **95.6%**   | 91K    | EdgeConv（显式编码 k-NN 边特征）  |

**关键发现：**

- k-NN 仅 47% → 说明「空间近邻直接投票」无用，左右靠的不是谁离得近；
- DGCNN 的 EdgeConv 显式编码 `(邻居坐标 − 自身坐标)`，捕捉局部几何，显著优于 Transformer 的隐式注意力；
- PointNet++ 的采样在小点集（约 30 点/帧）上丢信息，反而不如扁平结构；
- DGCNN 仅 91K 参数、推理 < 1 ms/帧，适合上车部署。

> ⚠️ 当前为单赛道内随机切分（同一赛道的帧同时出现在 train/val）。按赛道 hold-out 的泛化评测见 `advisory_report.md` 中的后续计划。

---

## 🏗️ 模型架构

默认的 Transformer 变体：

```
输入锥桶 (N, D)，D 取决于 input_mode
        │
  ┌─────┴─────┐
  │ input_proj │  Linear(D→32) + ReLU         ──→ token 特征 (32)
  │ pos_enc    │  对 x,y 做 8 频 sin/cos 编码  ──→ 位置嵌入 (32)
  └─────┬─────┘
        ▼  concat → (N, 64) → LayerNorm
        ▼
  TransformerEncoder ×3  (d=64, nhead=4, FFN=128, dropout=0.1)
        ▼
  Linear(64 → 2) → Left/Right logits
```

自注意力在**同一帧内的锥桶之间**进行——锥桶「看」它的空间邻居，靠相对位置推断左右。

`sidenet.py` 支持三种输入模式（`input_mode`）：`xy`（仅 x,y）、`xyz`、`xyzs`（含 score 通道，训练默认）。

---

## 🚀 安装

需要 PyTorch（建议复用 OpenPCDet 的 `openpcdet` conda 环境）：

```bash
git clone git@github.com:Functionhx/SideNet.git
cd SideNet
conda activate openpcdet        # 或任意装好 torch / numpy / pyyaml 的环境
```

---

## 📖 训练与推理

训练入口 `train_sidenet.py`，可传配置文件或用命令行覆盖超参：

```bash
# 用某个架构配置训练（configs/ 下有 knn / pointnet / pointnet2 / transformer / dgcnn）
python train_sidenet.py configs/dgcnn.yaml

# 或命令行覆盖（config 位置参数可省略，回落到 config.yaml）
python train_sidenet.py --epochs 200 --lr 0.001 --batch_size 16
```

可覆盖参数：`--epochs`、`--lr`、`--batch_size`、`--save_dir`、`--data_dir`。

推理 / 评测：

```bash
python infer.py --ckpt /path/to/sidenet.pth --data-dir /path/to/sidenet_data
python infer.py --ckpt /path/to/sidenet.pth --data-dir /path/to/data --no-gt   # 无 GT，仅预测
```

> 配置文件里的 `data_dir` / `save_dir` 默认指向本机绝对路径，请按你的环境修改 `config.yaml` 与 `configs/*.yaml`。

### 数据格式

数据来自 [bitfsd-generator](https://github.com/Functionhx/bitfsd-generator) 的感知导出。每帧一个 `cloud_{id}.txt`，每行一个锥桶：

```text
x y z dx dy dz heading class_name Left|Right
```

加载器只用 `x y z` 和末尾的 Left / Right 标签，中间的 `dx dy dz heading` 被忽略。

**数据增强**（保持左右标签不变）：绕 Z 轴旋转（±15°）、尺度抖动（±3%）、坐标噪声（σ=0.02）。注意**不做翻转**——翻转 X/Y 会交换左右。

---

## 📁 项目结构

```
SideNet/
├── sidenet.py            # 模型定义（Transformer / DGCNN / PointNet / PointNet++ / k-NN）
├── train_sidenet.py      # 训练入口（数据加载 / 增强 / 训练循环）
├── infer.py              # 推理与评测
├── config.yaml           # 默认训练配置
├── configs/              # 各架构对比配置：knn / pointnet / pointnet2 / transformer / dgcnn
├── docs/
│   └── backprop_and_differentiability.md   # 为何只能两阶段：可微性分析
├── advisory_report.md    # 项目阶段汇报（问题定义 / benchmark / 投稿方向讨论）
└── CLAUDE.md             # 架构与约定速查
```

---

## 🔗 相关项目

- **[bitfsd-generator](https://github.com/Functionhx/bitfsd-generator)** —— FSD 赛道与感知数据合成平台，产出 SideNet 的训练数据。
- **[OpenPCDet](https://github.com/open-mmlab/OpenPCDet)** —— 上游 3D 检测器（PointPillars / CenterPoint）的训练框架。

---
<a name="english"></a>

## English

**A Left/Right cone classifier for Formula Student Driverless (FSD).** SideNet is a lightweight network that runs **after** a 3D detector (PointPillars / CenterPoint) and decides, for each detected cone, whether it belongs to the **left** or **right** track boundary. Training data is produced by the companion [bitfsd-generator](https://github.com/Functionhx/bitfsd-generator).

### The problem

FSD cars read track boundaries from cones: **blue = left, yellow = right**. But detectors usually only say "there is a cone" (label `Cone`) without a side. SideNet adds the side as a post-processing step.

It is **two-stage only**: the detector's `argmax → NMS` decode is non-differentiable, so gradients can't flow back from the side classifier — SideNet must train independently on coordinates. See [`docs/backprop_and_differentiability.md`](docs/backprop_and_differentiability.md).

### Benchmark

Random 80/20 split within one track (714 frames, ~22k cones):

| Method      | Val Acc.  | Params | Idea                                   |
| ----------- | --------- | ------ | -------------------------------------- |
| k-NN (k=5)  | 47.3%     | 0      | geometric neighbor vote (≈ chance)     |
| PointNet    | 79.9%     | 1.1M   | global max pool                        |
| PointNet++  | 83.1%     | 65K    | hierarchical sampling                  |
| Transformer | 92.4%     | 100K   | self-attention over cones              |
| **DGCNN**   | **95.6%** | 91K    | EdgeConv (explicit k-NN edge features) |

EdgeConv's explicit `(neighbor − self)` encoding beats the Transformer's implicit attention; k-NN at 47% shows proximity voting alone is useless. DGCNN runs < 1 ms/frame at 91K params.

### Architecture

The default Transformer variant: `Linear(D→32)+ReLU` token features concatenated with 8-frequency sin/cos positional encoding of (x, y) → `LayerNorm` → 3× `TransformerEncoder` (d=64, nhead=4, FFN=128) → `Linear(64→2)`. Self-attention runs across cones within a frame. Input modes (`input_mode`): `xy` / `xyz` / `xyzs` (default).

### Train & infer

```bash
git clone git@github.com:Functionhx/SideNet.git && cd SideNet
conda activate openpcdet

python train_sidenet.py configs/dgcnn.yaml           # train a chosen architecture
python train_sidenet.py --epochs 200 --lr 0.001      # or override hyper-params
python infer.py --ckpt sidenet.pth --data-dir /path/to/sidenet_data
```

Edit the absolute `data_dir` / `save_dir` paths in `config.yaml` and `configs/*.yaml` for your machine.

**Data format** (from bitfsd-generator), one cone per line:

```text
x y z dx dy dz heading class_name Left|Right
```

Only `x y z` and the trailing side label are used. Augmentation (Z-rotation ±15°, scale ±3%, noise σ=0.02) preserves labels — no flips, since flipping X/Y would swap Left↔Right.

### Related

- **[bitfsd-generator](https://github.com/Functionhx/bitfsd-generator)** — generates SideNet's training data.
- **[OpenPCDet](https://github.com/open-mmlab/OpenPCDet)** — framework for the upstream 3D detector.

---

## 📄 License

[MIT](LICENSE) © Yuchen Fan
