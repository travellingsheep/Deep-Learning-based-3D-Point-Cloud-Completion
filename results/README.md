# PCN、FoldingNet 与 PoinTr 测试结果汇总

整理日期：2026-12-09。下表均来自本目录中三次实际测试的 CSV，不使用验证集指标或论文结果代替本地测试。

## 共同评估口径

- 数据划分：PCN test，共 1,200 个样本，8 类各 150 个，均使用 `00` 视角；三个 CSV 的类别、物体、视角身份及有效输入点数逐项一致。
- 输入送入模型时为 2,048 点，不足部分补零；三个模型的最终预测和 GT 均为 16,384 点。指标保留全部预测点与 GT 点，不按坐标删除原点。
- CD-L1 为双向欧氏最近邻距离均值的平均；CD-L2 为双向平方距离均值之和；EMD 为近似匹配平方距离开方后的均值。下表三个距离指标均乘以 1,000，越低越好；原 CSV 保存未缩放的 raw 值。
- F-score、Precision、Recall 使用严格距离阈值 `< 0.01`，按 0～1 显示，越高越好。先计算每个样本的指标，再取均值；由于每类样本数相同，样本均值与类别均值一致。

## 总体结果

| 模型 | checkpoint epoch | 样本数 | CD-L1 ×1000 ↓ | CD-L2 ×1000 ↓ | F-score@0.01 ↑ | Precision ↑ | Recall ↑ | EMD ×1000 ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PCN | 150 | 1200 | 11.0605 | 0.4724 | 0.6032 | 0.6036 | 0.6211 | 39.3608 |
| FoldingNet | 146 | 1200 | 11.9601 | 0.4974 | 0.4344 | 0.7282 | 0.3474 | 53.6606 |
| PoinTr | 298 | 1200 | 8.8648 | 0.5016 | 0.7620 | 0.7923 | 0.7420 | 27.5525 |

本次测试中，PoinTr 的平均 CD-L1、F-score 和 EMD 最优；PCN 的平均 CD-L2 最优。不同指标分别反映距离误差、阈值内覆盖情况和匹配误差，不能仅用其中一个指标替代其余指标。

## 分类 CD-L1 ×1000

每类 150 个样本，越低越好。

| 类别 | taxonomy_id | PCN | FoldingNet | PoinTr |
| --- | --- | ---: | ---: | ---: |
| 飞机 | 02691156 | 6.4847 | 8.5715 | 4.8359 |
| 柜子 | 02933112 | 12.3429 | 13.1820 | 11.4332 |
| 汽车 | 02958343 | 9.7284 | 11.0559 | 9.2064 |
| 椅子 | 03001627 | 12.6746 | 13.1904 | 9.3350 |
| 灯 | 03636649 | 12.8789 | 12.9152 | 7.8452 |
| 沙发 | 04256520 | 13.6067 | 13.8239 | 10.6522 |
| 桌子 | 04379243 | 10.6275 | 11.6646 | 10.0671 |
| 船 | 04530566 | 10.1408 | 11.2772 | 7.5433 |

## 分类 F-score@0.01

每类 150 个样本，越高越好。

| 类别 | taxonomy_id | PCN | FoldingNet | PoinTr |
| --- | --- | ---: | ---: | ---: |
| 飞机 | 02691156 | 0.8446 | 0.6943 | 0.9231 |
| 柜子 | 02933112 | 0.5124 | 0.3484 | 0.6605 |
| 汽车 | 02958343 | 0.6545 | 0.4885 | 0.7218 |
| 椅子 | 03001627 | 0.5109 | 0.3225 | 0.7229 |
| 灯 | 03636649 | 0.5418 | 0.3623 | 0.8237 |
| 沙发 | 04256520 | 0.4541 | 0.2939 | 0.6298 |
| 桌子 | 04379243 | 0.6505 | 0.4893 | 0.8157 |
| 船 | 04530566 | 0.6564 | 0.4759 | 0.7984 |

## 测试文件与图片

每次测试归档包含完整终端日志、逐样本指标、汇总指标、案例表和 20 张 PNG。案例按本模型全测试集 CD-L1 选最好与最差各 5 个，每例各有一张 Input / Prediction / GT 三联图和一张双向误差图；不同模型的入选案例不保证是同一物体。

| 模型 | 完整日志 | 逐样本指标 | 汇总指标 | 案例清单 | 图片目录 |
| --- | --- | --- | --- | --- | --- |
| PCN | [full.log](pcn/test_pcn_vis/full.log) | [sample_metrics.csv](pcn/test_pcn_vis/artifacts/test/epoch_150/sample_metrics.csv) | [metric_summary.csv](pcn/test_pcn_vis/artifacts/test/epoch_150/metric_summary.csv) | [cases.csv](pcn/test_pcn_vis/artifacts/test/epoch_150/cases.csv) | [images/](pcn/test_pcn_vis/artifacts/test/epoch_150/images/) |
| FoldingNet | [full.log](foldingnet/test_foldingnet_best_vis/full.log) | [sample_metrics.csv](foldingnet/test_foldingnet_best_vis/artifacts/test/epoch_146/sample_metrics.csv) | [metric_summary.csv](foldingnet/test_foldingnet_best_vis/artifacts/test/epoch_146/metric_summary.csv) | [cases.csv](foldingnet/test_foldingnet_best_vis/artifacts/test/epoch_146/cases.csv) | [images/](foldingnet/test_foldingnet_best_vis/artifacts/test/epoch_146/images/) |
| PoinTr | [full.log](pointr/test_pointr_best_vis/full.log) | [sample_metrics.csv](pointr/test_pointr_best_vis/artifacts/test/epoch_298/sample_metrics.csv) | [metric_summary.csv](pointr/test_pointr_best_vis/artifacts/test/epoch_298/metric_summary.csv) | [cases.csv](pointr/test_pointr_best_vis/artifacts/test/epoch_298/cases.csv) | [images/](pointr/test_pointr_best_vis/artifacts/test/epoch_298/images/) |

已有训练曲线分别保留在各模型的 `curves/` 中。本归档沿用 PCN 的精简结构，不包含 `sample.npz`、checkpoint 或运行配置；CSV 中的 `pointcloud_path`、`checkpoint_path` 是原实验 artifacts 内部的相对路径，不代表本归档中存在对应文件。图片路径则已按本归档结构核对可用。

FoldingNet、PoinTr 的完整实验目录保留在：

- [FoldingNet 原实验](../PoinTr/experiments/FoldingNet/PCN_models/test_foldingnet_best_vis/)
- [PoinTr 原实验](../PoinTr/experiments/PoinTr/PCN_models/test_pointr_best_vis/)

## 核对记录

- FoldingNet 与 PoinTr 共复制 48 个归档文件，SHA-256 与各自源文件逐一一致；原实验目录和已有 PCN 归档未修改。
- 三个模型各有 1,200 条逐样本指标、8 条分类汇总、类别均值和样本均值；六项指标从逐样本 CSV 复算后与汇总表在绝对误差 `1e-12` 内一致。
- 三个模型各有 5 个最好案例、5 个最差案例和 20 张图片；逐样本指标及案例清单中的非空图片路径全部存在。
