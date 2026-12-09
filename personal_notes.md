损失函数中的CD-L1与CD-L2距离全部都是没有过滤生成点云中的x+y+z=0的点，但test与validation指标全部过滤了这些点。
原因在于pointr在输出结果的时候直接拼接了输入的点云，而输入点云在点数量不足2048的时候会补（0，0，0）的点。因此pointr的结果在进行过滤前后的数据差异很大
我们的训练曲线计算的指标没有进行零点过滤，这样看来PCN和foldingnet的结果差异不大，pointr的结果会变差不少。

# 指标是否过滤x+y+z=0的点

| 指标 | [PoinTr 原论文](https://openaccess.thecvf.com/content/ICCV2021/papers/Yu_PoinTr_Diverse_Point_Cloud_Completion_With_Geometry-Aware_Transformers_ICCV_2021_paper.pdf)报告情况 | [官方公开评估代码](https://github.com/yuxumin/PoinTr/blob/master/utils/metrics.py)是否过滤零点（论文未逐项声明） | 当前三个模型的正式测试 CSV 是否过滤零点 |
| --- | --- | --- | --- |
| CD-L1 | PCN 主对比表 Table 3 报告 | 是，`ignore_zeros=True`；batch size 为 1 时，对预测和 GT 保留 `x+y+z != 0` 的点，不等同于仅删除已知补零行 | 否，全部预测点和 GT 点参与计算 |
| CD-L2 | PCN 主对比表未报告；ShapeNet 基准使用 | 是，`ignore_zeros=True`；过滤规则与 CD-L1 相同 | 否，全部预测点和 GT 点参与计算 |
| F-score@0.01 | PCN 消融表 Table 4 报告 | 否，使用完整点集计算最近邻距离，阈值为严格 `< 0.01` | 否，使用完整点集，阈值为严格 `< 0.01` |
| Precision@0.01 | 未作为独立指标报告，是 F-score 的中间量 | 否 | 否 |
| Recall@0.01 | 未作为独立指标报告，是 F-score 的中间量 | 否 | 否 |
| EMD | PCN 主对比表未报告 | 启用 EMD 计算时不滤，完整点集直接进入近似 EMD；`eps=0.005`、`iterations=100` | 否，完整点集进入近似 EMD；`eps=0.005`、`iterations=100` |

# CD 零点过滤前后与论文结果对照

本地结果均为 PCN test 的 1,200 个样本，沿用相同 checkpoint。CD-L1、CD-L2、EMD 均乘以 1,000，越低越好；F-score、Precision、Recall 按 0～1 显示，阈值为严格 `<0.01`，越高越好。修改前两个 CD 不滤零，修改后对预测和 GT 保留 `x+y+z != 0`；其余四项指标未改动。

| 模型 | 结果版本 | CD-L1 ×1000 ↓ | CD-L2 ×1000 ↓ | F-score@0.01 ↑ | Precision@0.01 ↑ | Recall@0.01 ↑ | EMD ×1000 ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PCN | 修改前 | 11.06054697 | 0.47236053 | 0.603153 | 0.603611 | 0.621058 | 39.360783 |
| PCN | 修改后 | 11.06054824 | 0.47236056 | 0.603153 | 0.603611 | 0.621058 | 39.360783 |
| PCN | PoinTr 原论文中的 PCN 基线 | 9.64 | 未报告 | 未报告 | 未报告 | 未报告 | 未报告 |
| FoldingNet | 修改前 | 11.96009061 | 0.49737745 | 0.434390 | 0.728231 | 0.347415 | 53.660621 |
| FoldingNet | 修改后 | 11.96009955 | 0.49737759 | 0.434390 | 0.728231 | 0.347415 | 53.660621 |
| FoldingNet | PoinTr 原论文中的 FoldingNet 基线 | 14.31 | 未报告 | 未报告 | 未报告 | 未报告 | 未报告 |
| PoinTr | 修改前 | 8.86478778 | 0.50156832 | 0.761984 | 0.792324 | 0.742016 | 27.552482 |
| PoinTr | 修改后 | 7.81827026 | 0.24471708 | 0.761984 | 0.792324 | 0.742016 | 27.552482 |
| PoinTr | PoinTr 原论文 | 8.38 | 未报告 | 0.745 | 未报告 | 未报告 | 未报告 |
| PoinTr | 官方后续修正版 PCN_new（非原论文表格） | 7.26 | 未报告 | 未报告 | 未报告 | 未报告 | 未报告 |

本地数值分别取自[修改前备份](../results-backup/)与[修改后结果](results/)中各测试的 `metric_summary.csv`。论文基线 CD 来自 [PoinTr 原论文 Table 3](https://openaccess.thecvf.com/content/ICCV2021/papers/Yu_PoinTr_Diverse_Point_Cloud_Completion_With_Geometry-Aware_Transformers_ICCV_2021_paper.pdf#page=7)，PoinTr 的 F-score 来自同页 Table 4；7.26 来自[官方权重表](https://github.com/yuxumin/PoinTr#pretrained-models)。表中的“未报告”仅指这些来源未提供对应的 PCN 指标，不代表其他论文也没有报告。

上文零点过滤对照表记录的是修改前的状态；现在正式 CSV 的两个 CD 已按新规则重算。本次没有重新训练或重新选择最佳 epoch。


