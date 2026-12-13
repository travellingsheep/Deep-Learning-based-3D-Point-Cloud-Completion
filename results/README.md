# PCN、FoldingNet、PoinTr 与 AdaPoinTr 测试结果汇总

整理日期：2026-12-13。下表均来自本目录中四次实际测试的 CSV，不使用验证集指标或论文结果代替本地测试。

PCN、FoldingNet、PoinTr 的六指标案例对比另见 [model_comparison](model_comparison/README.md)，包含80张对比图、评分和推理记录，不包含预测点云。

## 共同评估口径

- 数据划分：PCN test，共 1,200 个样本，8 类各 150 个，均使用 `00` 视角；四个 CSV 的类别、物体、视角身份及有效输入点数逐项一致。
- 输入送入模型时为 2,048 点，不足部分补零；四个模型的最终预测和 GT 均为 16,384 点。CD-L1、CD-L2 对预测和 GT 均保留 `x+y+z != 0` 的点，与官方评估规则一致；该规则也会删除坐标和为零的非原点。F-score、Precision、Recall、EMD 及局部误差图继续使用完整点集。
- CD-L1 为双向欧氏最近邻距离均值的平均；CD-L2 为双向平方距离均值之和；EMD 为近似匹配平方距离开方后的均值。下表三个距离指标均乘以 1,000，越低越好；原 CSV 保存未缩放的 raw 值。
- F-score、Precision、Recall 使用严格距离阈值 `< 0.01`，按 0～1 显示，越高越好。先计算每个样本的指标，再取均值；由于每类样本数相同，样本均值与类别均值一致。

## 总体结果

| 模型 | checkpoint epoch | 样本数 | CD-L1 ×1000 ↓ | CD-L2 ×1000 ↓ | F-score@0.01 ↑ | Precision ↑ | Recall ↑ | EMD ×1000 ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PCN | 150 | 1200 | 11.0605 | 0.4724 | 0.6032 | 0.6036 | 0.6211 | 39.3608 |
| FoldingNet | 146 | 1200 | 11.9601 | 0.4974 | 0.4344 | 0.7282 | 0.3474 | 53.6606 |
| PoinTr | 298 | 1200 | 7.8183 | 0.2447 | 0.7620 | 0.7923 | 0.7420 | 27.5525 |
| AdaPoinTr | 310 | 1200 | 6.5184 | 0.1906 | 0.8442 | 0.8901 | 0.8091 | 24.1098 |

本次测试中，AdaPoinTr 在全部六项指标（CD-L1、CD-L2、F-score、Precision、Recall、EMD）上均达到最优，其次为 PoinTr。不同指标分别反映距离误差、阈值内覆盖情况和匹配误差，不能仅用其中一个指标替代其余指标。

AdaPoinTr 结果为一次完整的 600 epoch 训练（4 张 GPU，`total_bs` 16）后，按验证 CD-L1 选出 epoch 310 的 `ckpt-best.pth` 推理得到；训练采用仓库内官方配置 `PoinTr/cfgs/PCN_models/AdaPoinTr.yaml`（与论文附录的 batch 48 / 300 epoch 配方不同）。训练时保存的 `config.yaml`、训练日志和验证历史 CSV 未随本目录归档，复现以该配置文件为准。

## 分类 CD-L1 ×1000

每类 150 个样本，越低越好。

| 类别 | taxonomy_id | PCN | FoldingNet | PoinTr | AdaPoinTr |
| --- | --- | ---: | ---: | ---: | ---: |
| 飞机 | 02691156 | 6.4847 | 8.5715 | 4.6455 | 3.5889 |
| 柜子 | 02933112 | 12.3429 | 13.1820 | 9.8871 | 8.8811 |
| 汽车 | 02958343 | 9.7284 | 11.0559 | 8.4705 | 7.4140 |
| 椅子 | 03001627 | 12.6746 | 13.1904 | 8.4675 | 6.8443 |
| 灯 | 03636649 | 12.8789 | 12.9153 | 6.7421 | 5.3292 |
| 沙发 | 04256520 | 13.6067 | 13.8239 | 10.1513 | 8.3622 |
| 桌子 | 04379243 | 10.6275 | 11.6646 | 7.1293 | 5.9811 |
| 船 | 04530566 | 10.1408 | 11.2772 | 7.0530 | 5.7461 |

## 分类 F-score@0.01

每类 150 个样本，越高越好。

| 类别 | taxonomy_id | PCN | FoldingNet | PoinTr | AdaPoinTr |
| --- | --- | ---: | ---: | ---: | ---: |
| 飞机 | 02691156 | 0.8446 | 0.6943 | 0.9231 | 0.9627 |
| 柜子 | 02933112 | 0.5124 | 0.3484 | 0.6605 | 0.7328 |
| 汽车 | 02958343 | 0.6545 | 0.4885 | 0.7218 | 0.7950 |
| 椅子 | 03001627 | 0.5109 | 0.3225 | 0.7229 | 0.8399 |
| 灯 | 03636649 | 0.5418 | 0.3623 | 0.8237 | 0.9010 |
| 沙发 | 04256520 | 0.4541 | 0.2939 | 0.6298 | 0.7575 |
| 桌子 | 04379243 | 0.6505 | 0.4893 | 0.8157 | 0.8975 |
| 船 | 04530566 | 0.6564 | 0.4759 | 0.7984 | 0.8670 |

## 测试文件与图片

每次测试归档包含原始终端日志、修正后的逐样本指标、汇总指标、案例表、逐 epoch 指标约定和 20 张 PNG。案例按本模型全测试集 CD-L1 选最好与最差各 5 个，每例各有一张 Input / Prediction / GT 三联图和一张双向误差图；不同模型的入选案例不保证是同一物体。

| 模型 | 完整日志 | 逐样本指标 | 汇总指标 | 案例清单 | 图片目录 |
| --- | --- | --- | --- | --- | --- |
| PCN | [full.log](pcn/test_pcn_vis/full.log) | [sample_metrics.csv](pcn/test_pcn_vis/artifacts/test/epoch_150/sample_metrics.csv) | [metric_summary.csv](pcn/test_pcn_vis/artifacts/test/epoch_150/metric_summary.csv) | [cases.csv](pcn/test_pcn_vis/artifacts/test/epoch_150/cases.csv) | [images/](pcn/test_pcn_vis/artifacts/test/epoch_150/images/) |
| FoldingNet | [full.log](foldingnet/test_foldingnet_best_vis/full.log) | [sample_metrics.csv](foldingnet/test_foldingnet_best_vis/artifacts/test/epoch_146/sample_metrics.csv) | [metric_summary.csv](foldingnet/test_foldingnet_best_vis/artifacts/test/epoch_146/metric_summary.csv) | [cases.csv](foldingnet/test_foldingnet_best_vis/artifacts/test/epoch_146/cases.csv) | [images/](foldingnet/test_foldingnet_best_vis/artifacts/test/epoch_146/images/) |
| PoinTr | [full.log](pointr/test_pointr_best_vis/full.log) | [sample_metrics.csv](pointr/test_pointr_best_vis/artifacts/test/epoch_298/sample_metrics.csv) | [metric_summary.csv](pointr/test_pointr_best_vis/artifacts/test/epoch_298/metric_summary.csv) | [cases.csv](pointr/test_pointr_best_vis/artifacts/test/epoch_298/cases.csv) | [images/](pointr/test_pointr_best_vis/artifacts/test/epoch_298/images/) |
| AdaPoinTr | [full.log](adapointr/test_adapointr_pcn_4gpu/full.log) | [sample_metrics.csv](adapointr/test_adapointr_pcn_4gpu/artifacts/test/epoch_310/sample_metrics.csv) | [metric_summary.csv](adapointr/test_adapointr_pcn_4gpu/artifacts/test/epoch_310/metric_summary.csv) | [cases.csv](adapointr/test_adapointr_pcn_4gpu/artifacts/test/epoch_310/cases.csv) | [images/](adapointr/test_adapointr_pcn_4gpu/artifacts/test/epoch_310/images/) |

已有训练曲线分别保留在各模型的 `curves/` 中。训练损失及学习率曲线保持原样；历史验证 CD 曲线未过滤零点，不代表当前修正后的 CD 口径。原始 `full.log` 中的 CD 也是重算前的历史值，修正后的数值以 CSV 为准。本归档沿用 PCN 的精简结构，不包含 `sample.npz`、checkpoint 或运行配置；CSV 中的 `pointcloud_path`、`checkpoint_path` 是原实验 artifacts 内部的相对路径，不代表本归档中存在对应文件。图片路径则已按本归档结构核对可用。

四个模型的完整实验目录保留在：

- [PCN 原实验](../PoinTr/experiments/PCN/visualization/test_pcn_vis/)
- [FoldingNet 原实验](../PoinTr/experiments/FoldingNet/PCN_models/test_foldingnet_best_vis/)
- [PoinTr 原实验](../PoinTr/experiments/PoinTr/PCN_models/test_pointr_best_vis/)
- [AdaPoinTr 原实验](../PoinTr/experiments/AdaPoinTr/PCN_models/test_adapointr_pcn_4gpu/)

## 重算与核对记录

- 沿用原来按未过滤验证 CD 选出的 checkpoint，仅从同一次测试保存的预测重新计算两个 CD；未重新训练、推理或选择最佳 epoch。
- 每次测试的 `artifacts/test/epoch_XXX/metric_conventions.json` 记录修正后的 CD 规则，优先于原实验根级的历史约定。
- PCN、FoldingNet、PoinTr 三个模型的归档共同步 72 个文件（每模型 3 份 CSV、1 份指标约定和 20 张图片），SHA-256 与源文件逐一一致；清理了归档中已不再入选的旧案例图片。AdaPoinTr 的 CSV、图片与日志由同一次测试产物直接拷入，未做源端 SHA-256 对照。
- 四个模型各有 1,200 条逐样本记录、8 条分类汇总、类别均值和样本均值；六项指标的逐样本均值与汇总表在绝对误差 `1e-12` 内一致。
- 四个模型各有最好、最差各 5 个案例；排名、案例 CD 与逐样本 CSV 一致，全部图片引用可用。
- 四个模型的 `(taxonomy_id, model_id, view_id)` 集合完全相同，AdaPoinTr 与 PoinTr 的逐样本 `input_count` 也完全相同，因此可以做逐样本配对比较。
- `results-backup` 中的文件保持原样；其中的 F-score、Precision、Recall、EMD 与当前结果逐单元格一致。

## PCN BatchNorm 对照与 OriginalFoldingNet

三组实验使用提交 c76dcbc 训练，按验证集 CD-L1 选取权重，在 PCN 测试集的同一批 1,200 个样本上评估。距离指标按 ×1000 展示，CSV 保存原始值。

| 实验 | checkpoint epoch | 样本数 | CD-L1 ×1000 ↓ | CD-L2 ×1000 ↓ | F-score@0.01 ↑ | Precision ↑ | Recall ↑ | EMD ×1000 ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PCN（启用 BN） | 150 | 1200 | 10.5769 | 0.4812 | 0.6471 | 0.6194 | 0.6936 | 29.2008 |
| PCN（关闭 BN） | 150 | 1200 | 9.6996 | 0.3975 | 0.6868 | 0.6955 | 0.6936 | 30.7560 |
| OriginalFoldingNet | 297 | 1200 | 13.0543 | 0.7227 | 0.4841 | 0.6333 | 0.4204 | 50.8430 |

| 实验 | GPU | 全局 batch size | 实际训练轮数 |
| --- | --- | ---: | ---: |
| PCN（启用 BN） | 1 张 RTX 3090 | 16 | 151 |
| PCN（关闭 BN） | 1 张 RTX 3090 | 16 | 151 |
| OriginalFoldingNet | 2 张 RTX 3090 | 96 | 301 |

两组 PCN 使用相同的全局 batch size，关闭 BN 的实验从第一个 checkpoint 恢复训练。OriginalFoldingNet 使用两张 GPU，全局 batch size 经显存短测由仓库默认的 16 调整为 96，Adam 学习率保持 1e-4。

| 实验 | 训练记录 | 验证汇总 | 曲线 | 逐样本指标 | 测试汇总 | 案例 | 图片 | 日志 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PCN（启用 BN） | [训练 CSV](pcn_bn/training_history.csv) | [验证 CSV](pcn_bn/validation_summary.csv) | [训练曲线](pcn_bn/curves/) | [逐样本 CSV](pcn_bn/test_formal/artifacts/test/epoch_150/sample_metrics.csv) | [汇总 CSV](pcn_bn/test_formal/artifacts/test/epoch_150/metric_summary.csv) | [案例清单](pcn_bn/test_formal/artifacts/test/epoch_150/cases.csv) | [案例图片](pcn_bn/test_formal/artifacts/test/epoch_150/images/) | [测试日志](pcn_bn/test_formal/full.log) |
| PCN（关闭 BN） | [训练 CSV](pcn_no_bn/training_history.csv) | [验证 CSV](pcn_no_bn/validation_summary.csv) | [训练曲线](pcn_no_bn/curves/) | [逐样本 CSV](pcn_no_bn/test_formal/artifacts/test/epoch_150/sample_metrics.csv) | [汇总 CSV](pcn_no_bn/test_formal/artifacts/test/epoch_150/metric_summary.csv) | [案例清单](pcn_no_bn/test_formal/artifacts/test/epoch_150/cases.csv) | [案例图片](pcn_no_bn/test_formal/artifacts/test/epoch_150/images/) | [测试日志](pcn_no_bn/test_formal/full.log) |
| OriginalFoldingNet | [训练 CSV](original_foldingnet/training_history.csv) | [验证 CSV](original_foldingnet/validation_summary.csv) | [训练曲线](original_foldingnet/curves/) | [逐样本 CSV](original_foldingnet/test_formal/artifacts/test/epoch_297/sample_metrics.csv) | [汇总 CSV](original_foldingnet/test_formal/artifacts/test/epoch_297/metric_summary.csv) | [案例清单](original_foldingnet/test_formal/artifacts/test/epoch_297/cases.csv) | [案例图片](original_foldingnet/test_formal/artifacts/test/epoch_297/images/) | [测试日志](original_foldingnet/test_formal/full.log) |

每组案例按测试 CD-L1 选取最低与最高各 5 个，图片基于当次测试保存的点云生成。案例与逐样本 CSV 中的图像路径相对于测试归档的 artifacts 目录，权重和原始点云路径对应完整实验备份。
