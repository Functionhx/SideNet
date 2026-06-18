# 反向传播与可导性：什么能训练，什么不能

> 以 CenterPoint + SideNet 为例，理解神经网络训练的边界。

## 什么是反向传播

反向传播是神经网络学习的核心机制：**损失函数对每个参数的偏导数，沿计算图反向传递，告诉优化器"这个参数往哪个方向调、调多大"**。

```
Forward:  输入 → Layer1 → Layer2 → ... → 输出 → Loss
                                              ↑
Backward:  grad ← ∂Loss/∂LayerN ← ... ← ∂Loss/∂Layer1
                    ↑ 链式法则逐层传递
```

每一个中间操作必须满足：给定输出梯度，能算出输入梯度。这就是**可导**。

## 可导操作：训练的灵魂

```python
# ✅ 这些都是可导的
x = torch.tensor([1.0, 2.0], requires_grad=True)
y = x * 2           # 乘法: ∂y/∂x = 2，反向传 dy * 2
y = x.sin()         # sin: ∂y/∂x = cos(x)
y = x @ W           # 矩阵乘: ∂y/∂x = W^T
y = F.softmax(x)    # softmax: 有解析梯度
y = F.cross_entropy(logits, labels)  # 内部 softmax + log + NLL，全程可导
```

只要操作是**连续的、平滑的**（输入微小变化 → 输出微小变化），就能求导。

## 不可导操作：训练的断点

```python
# ❌ 不可导 / 梯度为 0
x = torch.tensor([1.5, -2.3, 0.8], requires_grad=True)

y = x.argmax()       # 输出: 0 (索引)，离散变化，梯度为 0 或不存在
y = x > 0            # 输出: [True, False, True]，布尔值不可导
y = sorted_x = x.sort()  # 排序操作，排列不可导
y = x[0] if x[0] > 0 else x[1]  # 条件分支，不同输入走不同路径
```

这些操作在推理时无处不在（选最大值的索引、NMS 过滤、阈值判断），但在训练时**必须绕过它们**。

## 完整案例：CenterPoint 的"分身术"

CenterPoint 用同一个 heatmap 输出，走两条不同路径完成训练和推理：

```
CenterHead 输出: (B, C, H, W) 密集 heatmap，每个像素都有预测值
                          │
        ┌─────────────────┼─────────────────┐
        │ 训练路径 (可导)                      │ 推理路径 (不可导)
        │                                     │
        ▼                                     ▼
┌───────────────────┐                 ┌──────────────────┐
│ Target Assigner   │                 │ sigmoid          │
│ GT 框 → heatmap 对应位置            │ heatmap → 概率图  │
│ → Focal Loss (分类)                │                  │
│ → L1 Loss (回归)                   ▼                  │
│                                     │
│ ✅ 只在 GT 位置算 loss              │ argmax           │
│ ✅ 连续值，可导                     │ 每个类别找最高响应 │
│                                     │ → 离散像素坐标    │
└──────────┬────────────┘             │ ❌ 不可导         │
           │                          │                  │
           ▼                          ▼                  │
    backward() 反向传播          ┌──────────────┐       │
    梯度 → CenterHead            │ decode 坐标   │       │
    梯度 → Backbone              │ heatmap 像素 → │       │
    梯度 → VFE                   │ 世界坐标       │       │
                                 │ ❌ 不可导      │       │
                                 └──────┬───────┘       │
                                        │               │
                                        ▼               │
                                 ┌──────────────┐       │
                                 │ NMS 去重      │       │
                                 │ IoU 计算      │       │
                                 │ 阈值过滤      │       │
                                 │ ❌ 全都不可导  │       │
                                 └──────┬───────┘       │
                                        │               │
                                        ▼               │
                                 检测框 (x,y,z,...)     │
```

### 关键洞察

**同一个网络、同一组权重，训练走可导的"特殊通道"，推理走不可导的"后处理通道"**。训练时的 loss 直接作用在 heatmap 连续值上，跳过了 argmax/NMS 等不可导操作。

这就好比学投篮：训练时教练直接告诉你"手腕角度偏了 5 度"（连续梯度信号），不需要你先投中再评价。

## SideNet：为什么只能串联

```
CenterPoint 推理 → 检测框 (离散坐标)
                        │
                        ▼
                  SideNet → Left/Right
```

SideNet 在 Postprocessor 之后接收离散坐标。这个接口本身不可导（坐标来自 argmax），所以 SideNet **只能单独训练**（用 GT 坐标），**不能端到端微调** CenterPoint。

```
✅ SideNet 单独训练:
   GT 坐标 → SideNet → CrossEntropyLoss(Left/Right)

❌ 不能联合训练:
   PointCloud → CenterPoint → argmax (断点!) → SideNet → loss
```

## 什么可以训练，什么不行

| 操作 | 可导？ | 常见于 |
|------|--------|--------|
| Linear / Conv / 矩阵乘 | ✅ | 所有神经网络 |
| sin/cos/exp/log | ✅ | 激活函数、位置编码 |
| softmax / sigmoid | ✅ | 概率输出 |
| ReLU / GELU | ✅ | 激活函数 |
| LayerNorm / BatchNorm | ✅ | 归一化 |
| 加法 / 点乘 | ✅ | 残差连接 |
| `x[a:b]` 固定切片 | ✅ | token 拼接 |
| `torch.where(condition)` | 部分✅ | 注意：只对选择的分支求导 |
| **argmax / argmin** | ❌ | heatmap 解码 |
| **阈值判断 (>, <)** | ❌ | NMS 过滤 |
| **排序 / Top-K** | ❌ | NMS 按分数排序 |
| **稀疏索引 gather** | ❌ | 不可导，但前向值可当输入 |
| **条件分支 (if)** | ❌ | 控制流中断计算图 |
| **离散采样** | ❌ | Gumbel-Softmax 可作为近似 |

## 记忆口诀

> 训练看 loss graph，推理看后处理。  
> 连续值都行，离散值都断。  
> argmax 解码，NMS 过滤，这两步只能在推理路径上。  
> 联合训练要打通这两步——要么重写（DETR 式），要么放弃（两阶段训练）。
