# PCN：损失函数与粗、细输出权重的差异

令 $C$、$F$ 分别为粗、细输出点云，$G$ 为真实完整点云。

- **原版 PCN-CD**：两项均使用 CD-L1（最近邻欧氏距离的双向均值取平均），损失为

  $$L=\mathrm{CD}_{L1}(C,G)+\alpha\,\mathrm{CD}_{L1}(F,G).$$

  官方训练代码在训练步数 10,000、20,000、50,000 处调整 $\alpha$，依次取 $0.01\rightarrow0.1\rightarrow0.5\rightarrow1$。

- **修改前 PoinTr 中的 PCN 实现**：两项均使用 CD-L2（最近邻欧氏距离平方的双向均值之和），损失为

  $$L=\mathrm{CD}_{L2}(C,G)+\mathrm{CD}_{L2}(F,G).$$

  粗、细两项的权重全程固定为 **1∶1**，没有原版的渐进加权；这不表示两项损失的数值相等。

**本次修改后**：两项均改为 CD-L1，总损失与原版 PCN-CD 一致，恢复上述 alpha 调度；按优化器累计更新步数计算权重，并对齐官方切换边界。BatchNorm 由下述开关控制。

当前代码：[PCN.py](PoinTr/models/PCN.py)、[runner.py](PoinTr/tools/runner.py)、[CD 定义](PoinTr/extensions/chamfer_dist/__init__.py)。原版依据：[PCN-CD 损失](https://github.com/wentaoyuan/pcn/blob/master/models/pcn_cd.py)、[权重调度](https://github.com/wentaoyuan/pcn/blob/master/train.py)、[CD 定义](https://github.com/wentaoyuan/pcn/blob/master/tf_util.py)。

# PCN：额外加入 BatchNorm

**原版 PCN-CD 未使用 BatchNorm**：官方 `mlp`、`mlp_conv` 的归一化参数默认为 `bn=None`，模型调用时未启用。这里预留的是可接入 BatchNorm 的归一化接口，并未创建实际 BN 层。当前实现默认启用 **4 个 `BatchNorm1d`**，均位于卷积之后、ReLU 之前：

- 编码器 `first_conv`：`3→128` 卷积后，使用 `BatchNorm1d(128)`。
- 编码器 `second_conv`：`512→512` 卷积后，使用 `BatchNorm1d(512)`。
- 细输出解码器 `final_conv`：前两层卷积（`1029→512`、`512→512`）后，各使用一个 `BatchNorm1d(512)`。

例如 `first_conv` 中的两行代码：

```python
nn.Conv1d(3,128,1),
nn.BatchNorm1d(128),
```

粗输出的全连接解码器 `mlp` 和各模块的最后输出层均未加入 BatchNorm。

训练 YAML 中的 `model.use_bn: true` 启用上述四处 BN，设为 `false` 时使用 `Identity` 跳过；省略时默认开启。原版接口与当前 BN 的机制相同，但原版接口还覆盖 `mlp` 隐藏层，本开关仅控制上述四个卷积位置，并非控制两套 BN。

当前代码：[PCN.py](PoinTr/models/PCN.py)。原版依据：[模型调用](https://github.com/wentaoyuan/pcn/blob/master/models/pcn_cd.py)、[MLP 定义](https://github.com/wentaoyuan/pcn/blob/master/tf_util.py)。

# FoldingNet：编码器替换为 PCN 编码器

- **原版 FoldingNet**：图编码器（点坐标与局部协方差特征、K 近邻图上的局部最大池化）＋两次 folding 的解码器。
- **当前 PoinTr 中的 FoldingNet 实现**：与本仓库 PCN 相同的编码器（逐点 MLP、全局最大池化与特征拼接）＋FoldingNet 式的两次 folding 解码器；未使用原版的局部协方差特征和图邻域池化。

因此，当前实现可概括为 **PCN encoder＋FoldingNet decoder**，编码器与 FoldingNet 原论文不同。

当前代码：[FoldingNet.py](PoinTr/models/FoldingNet.py)、[PCN.py](PoinTr/models/PCN.py)。原版依据：[FoldingNet 论文第 2.1、2.2 节](https://arxiv.org/html/1712.07262v2#S2.SS1)。

# 我们的训练结果

| 模型 | 我们的测试结果 | 参考成绩 | 相对差异 |
|---|---:|---:|---:|
| PCN | 11.0605 | 社区实现 10.4897 | 高约 5.4% |
| FoldingNet | 11.9601 | PCN 论文 Folding：10.074 | 高约 18.7% |
| PoinTr | 7.8183 | 官方修正成绩 7.26 | 高约 7.7% |
