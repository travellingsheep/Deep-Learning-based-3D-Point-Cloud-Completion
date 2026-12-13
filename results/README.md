# 七组模型测试结果汇总

整理日期：2026-12-13。表中数据来自本目录七次实际测试的 CSV，覆盖 PCN、PCN 无 BN、PCN 有 BN、原有 FoldingNet、OriginalFoldingNet、PoinTr 和 AdaPoinTr。

七模型六指标优势案例、157张对比图和筛选记录见 [all_models](model_comparison/all_models/README.md)；此前三模型的80张推理对比图与记录保留在 [model_comparison](model_comparison/README.md)。

## 共同评估口径

- 数据划分为 PCN test：1,200个样本、8类各150个、视角均为 `00`。七组 CSV 的类别、物体、视角身份及有效输入点数逐项一致；每个模型的最终预测和 GT 均为16,384点，输入为2,048点，不足部分补零。
- CD-L1、CD-L2 对预测和 GT 均保留 `x+y+z != 0` 的点，该规则也会删除坐标和为零的非原点。F-score、Precision、Recall、EMD 和局部误差图使用完整点集。
- CD-L1 为双向欧氏最近邻距离均值的平均；CD-L2 为双向平方距离均值之和。EMD 使用当前近似匹配实现，`eps=0.005, iterations=100`，取匹配平方距离开方后的均值。表中三个距离指标均为原值乘1,000，越低越好。
- F-score、Precision、Recall 使用严格距离阈值 `< 0.01`，保持0～1，越高越好。先计算逐样本指标，再取均值；各类样本数相同，因此类别均值与样本均值一致。
- 六项均值已由逐样本 CSV 重新汇总，与各自 `metric_summary.csv` 的差异小于 `1e-12`。本次未重新训练、推理或选择 checkpoint，也未重算近似 EMD。

## 总体结果

| 模型 | checkpoint epoch | 样本数 | CD-L1 ×1000 ↓ | CD-L2 ×1000 ↓ | F-score@0.01 ↑ | Precision ↑ | Recall ↑ | EMD ×1000 ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PCN | 150 | 1200 | 11.0605 | 0.4724 | 0.6032 | 0.6036 | 0.6211 | 39.3608 |
| PCN_no_bn | 150 | 1200 | 9.6996 | 0.3975 | 0.6868 | 0.6955 | 0.6936 | 30.7560 |
| PCN_bn | 150 | 1200 | 10.5769 | 0.4812 | 0.6471 | 0.6194 | 0.6936 | 29.2008 |
| FoldingNet | 146 | 1200 | 11.9601 | 0.4974 | 0.4344 | 0.7282 | 0.3474 | 53.6606 |
| OriginalFoldingNet | 297 | 1200 | 13.0543 | 0.7227 | 0.4841 | 0.6333 | 0.4204 | 50.8430 |
| PoinTr | 298 | 1200 | 7.8183 | 0.2447 | 0.7620 | 0.7923 | 0.7420 | 27.5525 |
| AdaPoinTr | 310 | 1200 | 6.5184 | 0.1906 | 0.8442 | 0.8901 | 0.8091 | 24.1098 |

AdaPoinTr 六项总体均值均最优，其次是 PoinTr。新增 PCN 无 BN 组在 CD-L1、CD-L2、F-score、Precision 和 Recall 上优于新增有 BN 组；有 BN 组的 EMD 更低。OriginalFoldingNet 相比原有 FoldingNet 的 F-score、Recall、EMD 更好，但 CD-L1、CD-L2 和 Precision 较差。

## 实验差异

新增三组（`PCN_no_bn`、`PCN_bn`、`OriginalFoldingNet`）对应代码提交 `c76dcbc`。训练设备和过程说明来自远程提交 `5778445` 的实验记录。

- `PCN` 指原先 epoch 150 的历史基线，保留用于比较。BN 对照以本次新增的 `PCN_no_bn` 和 `PCN_bn` 为准，两组保存的配置均为 batch 16、150 epoch，除 `model.use_bn` 外训练配置相同；无 BN 组从第一个 checkpoint 恢复训练。当前各只有一次训练，结论仅针对这两次结果。
- 原有 `FoldingNet` 与 `OriginalFoldingNet` 是不同实现。后者保存的配置使用 KNN/局部协方差图编码器、512维特征、`k=16`、`cd_l1_max` 损失、batch 96、300 epoch；全局 batch size 经显存短测由仓库默认的16调整为96，Adam 学习率保持 `1e-4`。两者的分数差异不能单独归因于编码器。
- AdaPoinTr 完成600 epoch训练（4张GPU、batch 16），按验证CD-L1选出epoch 310；采用仓库官方配置，与论文附录batch 48 / 300 epoch不同。其训练配置、训练日志和验证历史未随原结果归档。

## 分类 CD-L1 ×1000

每类150个样本，越低越好。

| 类别 | taxonomy_id | PCN | PCN_no_bn | PCN_bn | FoldingNet | OriginalFoldingNet | PoinTr | AdaPoinTr |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 飞机 | 02691156 | 6.4847 | 5.7778 | 5.9821 | 8.5715 | 8.3253 | 4.6455 | 3.5889 |
| 柜子 | 02933112 | 12.3429 | 10.6076 | 11.5266 | 13.1820 | 14.2175 | 9.8871 | 8.8811 |
| 汽车 | 02958343 | 9.7284 | 9.0113 | 9.2876 | 11.0559 | 11.6321 | 8.4705 | 7.4140 |
| 椅子 | 03001627 | 12.6746 | 11.3639 | 12.3483 | 13.1904 | 15.9646 | 8.4675 | 6.8443 |
| 灯 | 03636649 | 12.8789 | 10.9155 | 12.5906 | 12.9153 | 14.2492 | 6.7421 | 5.3292 |
| 沙发 | 04256520 | 13.6067 | 11.9268 | 13.2082 | 13.8239 | 15.8376 | 10.1513 | 8.3622 |
| 桌子 | 04379243 | 10.6275 | 8.8126 | 9.8268 | 11.6646 | 12.5916 | 7.1293 | 5.9811 |
| 船 | 04530566 | 10.1408 | 9.1813 | 9.8451 | 11.2772 | 11.6168 | 7.0530 | 5.7461 |

## 分类 F-score@0.01

每类150个样本，越高越好。

| 类别 | taxonomy_id | PCN | PCN_no_bn | PCN_bn | FoldingNet | OriginalFoldingNet | PoinTr | AdaPoinTr |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 飞机 | 02691156 | 0.8446 | 0.8746 | 0.8650 | 0.6943 | 0.7430 | 0.9231 | 0.9627 |
| 柜子 | 02933112 | 0.5124 | 0.6411 | 0.5975 | 0.3484 | 0.3743 | 0.6605 | 0.7328 |
| 汽车 | 02958343 | 0.6545 | 0.7027 | 0.6939 | 0.4885 | 0.5043 | 0.7218 | 0.7950 |
| 椅子 | 03001627 | 0.5109 | 0.6024 | 0.5542 | 0.3225 | 0.3947 | 0.7229 | 0.8399 |
| 灯 | 03636649 | 0.5418 | 0.6422 | 0.5719 | 0.3623 | 0.4238 | 0.8237 | 0.9010 |
| 沙发 | 04256520 | 0.4541 | 0.5657 | 0.4991 | 0.2939 | 0.3322 | 0.6298 | 0.7575 |
| 桌子 | 04379243 | 0.6505 | 0.7545 | 0.7126 | 0.4893 | 0.5485 | 0.8157 | 0.8975 |
| 船 | 04530566 | 0.6564 | 0.7110 | 0.6824 | 0.4759 | 0.5516 | 0.7984 | 0.8670 |

## 测试文件与图片

每组按全测试集 CD-L1 选最优、最差各5个案例；每例生成 Input / Prediction / GT 三联图和双向误差图，共20张PNG。各模型入选案例可以不同。

| 模型 | 完整日志 | 逐样本指标 | 汇总指标 | 案例清单 | 图片目录 |
| --- | --- | --- | --- | --- | --- |
| PCN | [full.log](pcn/test_pcn_vis/full.log) | [sample_metrics.csv](pcn/test_pcn_vis/artifacts/test/epoch_150/sample_metrics.csv) | [metric_summary.csv](pcn/test_pcn_vis/artifacts/test/epoch_150/metric_summary.csv) | [cases.csv](pcn/test_pcn_vis/artifacts/test/epoch_150/cases.csv) | [images/](pcn/test_pcn_vis/artifacts/test/epoch_150/images/) |
| PCN_no_bn | [full.log](pcn_no_bn/test_formal/full.log) | [sample_metrics.csv](pcn_no_bn/test_formal/artifacts/test/epoch_150/sample_metrics.csv) | [metric_summary.csv](pcn_no_bn/test_formal/artifacts/test/epoch_150/metric_summary.csv) | [cases.csv](pcn_no_bn/test_formal/artifacts/test/epoch_150/cases.csv) | [images/](pcn_no_bn/test_formal/artifacts/test/epoch_150/images/) |
| PCN_bn | [full.log](pcn_bn/test_formal/full.log) | [sample_metrics.csv](pcn_bn/test_formal/artifacts/test/epoch_150/sample_metrics.csv) | [metric_summary.csv](pcn_bn/test_formal/artifacts/test/epoch_150/metric_summary.csv) | [cases.csv](pcn_bn/test_formal/artifacts/test/epoch_150/cases.csv) | [images/](pcn_bn/test_formal/artifacts/test/epoch_150/images/) |
| FoldingNet | [full.log](foldingnet/test_foldingnet_best_vis/full.log) | [sample_metrics.csv](foldingnet/test_foldingnet_best_vis/artifacts/test/epoch_146/sample_metrics.csv) | [metric_summary.csv](foldingnet/test_foldingnet_best_vis/artifacts/test/epoch_146/metric_summary.csv) | [cases.csv](foldingnet/test_foldingnet_best_vis/artifacts/test/epoch_146/cases.csv) | [images/](foldingnet/test_foldingnet_best_vis/artifacts/test/epoch_146/images/) |
| OriginalFoldingNet | [full.log](original_foldingnet/test_formal/full.log) | [sample_metrics.csv](original_foldingnet/test_formal/artifacts/test/epoch_297/sample_metrics.csv) | [metric_summary.csv](original_foldingnet/test_formal/artifacts/test/epoch_297/metric_summary.csv) | [cases.csv](original_foldingnet/test_formal/artifacts/test/epoch_297/cases.csv) | [images/](original_foldingnet/test_formal/artifacts/test/epoch_297/images/) |
| PoinTr | [full.log](pointr/test_pointr_best_vis/full.log) | [sample_metrics.csv](pointr/test_pointr_best_vis/artifacts/test/epoch_298/sample_metrics.csv) | [metric_summary.csv](pointr/test_pointr_best_vis/artifacts/test/epoch_298/metric_summary.csv) | [cases.csv](pointr/test_pointr_best_vis/artifacts/test/epoch_298/cases.csv) | [images/](pointr/test_pointr_best_vis/artifacts/test/epoch_298/images/) |
| AdaPoinTr | [full.log](adapointr/test_adapointr_pcn_4gpu/full.log) | [sample_metrics.csv](adapointr/test_adapointr_pcn_4gpu/artifacts/test/epoch_310/sample_metrics.csv) | [metric_summary.csv](adapointr/test_adapointr_pcn_4gpu/artifacts/test/epoch_310/metric_summary.csv) | [cases.csv](adapointr/test_adapointr_pcn_4gpu/artifacts/test/epoch_310/cases.csv) | [images/](adapointr/test_adapointr_pcn_4gpu/artifacts/test/epoch_310/images/) |

本目录不归档NPZ点云和checkpoint。测试CSV中的 `pointcloud_path`、`checkpoint_path` 相对于原实验的 `artifacts/`，用于追溯本地点云和权重；图片路径相对于本归档对应的 `artifacts/`。新增三组同时保存测试配置和模型元数据。

七组的训练曲线均保留在各自 `curves/` 中。原有四组的历史验证CD曲线未过滤零点；原PCN、FoldingNet、PoinTr的 `full.log` 中CD为修正前历史值，当前分数以测试CSV为准。

从提交 `5778445` 补入以下三组的训练记录、验证汇总和曲线。epoch从0开始，训练记录与验证汇总各有对应轮数的记录；验证CD-L1最低的epoch分别为150、150和297，与已归档测试使用的checkpoint一致。

| 模型 | 训练GPU | epoch范围 | 记录数（每份CSV） | 训练记录 | 验证汇总 | 曲线 |
| --- | --- | --- | ---: | --- | --- | --- |
| PCN_no_bn | 1张 RTX 3090 | 0～150 | 151 | [training_history.csv](pcn_no_bn/training_history.csv) | [validation_summary.csv](pcn_no_bn/validation_summary.csv) | [curves/](pcn_no_bn/curves/) |
| PCN_bn | 1张 RTX 3090 | 0～150 | 151 | [training_history.csv](pcn_bn/training_history.csv) | [validation_summary.csv](pcn_bn/validation_summary.csv) | [curves/](pcn_bn/curves/) |
| OriginalFoldingNet | 2张 RTX 3090 | 0～300 | 301 | [training_history.csv](original_foldingnet/training_history.csv) | [validation_summary.csv](original_foldingnet/validation_summary.csv) | [curves/](original_foldingnet/curves/) |

新增三组的本地原实验目录（相对于仓库根目录）：

- `OriginalFoldingNet`：`../original_foldingnet_c76dcbc_20261210_235000/original_foldingnet_c76dcbc_20261210_235000/test_formal/`。
- `PCN_no_bn`：`../pcn_no_bn_c76dcbc_20261210_235000/pcn_no_bn_c76dcbc_20261210_235000/test_formal/`。
- `PCN_bn`：`../pcn_bn_c76dcbc_20261210_235000/pcn_bn_c76dcbc_20261210_235000/test_formal/`。

原PCN、FoldingNet、PoinTr实验位于 `PoinTr/experiments/` 下相应目录。AdaPoinTr已补齐epoch 310的1,200份测试NPZ，放在 `PoinTr/experiments/AdaPoinTr/PCN_models/test_adapointr_pcn_4gpu/artifacts/test/epoch_310/samples/`；移动前后SHA-256逐文件一致。checkpoint和模型配置仍未补入，直接读取已有预测绘图不需要这些文件。

## 可视化与复核

新增三组使用现有 `PoinTr/tools/render_artifacts.py`，按已保存的CD-L1选择案例，使用同次测试的NPZ绘图并核对案例的CD-L1、CD-L2、F-score、Precision、Recall；不会重新计算EMD。脚本会在选中NPZ中回填局部误差数组，并在原测试CSV中回填图片路径。归档仅复制CSV、JSON、配置、日志与PNG。

三组均已完成最优、最差各5例，共30个案例、60张PNG；全部图片可解码，尺寸符合现有脚本的三联图1800×600、误差图1200×600。已核对最优/最差排名、CSV图片链接和归档文件与源文件的SHA-256，并逐模型抽查图片。

在仓库根目录、已激活 `pointr` 环境时，例如重画PCN有BN的案例：

```text
python PoinTr/tools/render_artifacts.py --artifacts_dir ../pcn_bn_c76dcbc_20261210_235000/pcn_bn_c76dcbc_20261210_235000/test_formal/artifacts --split test --epoch 150 --count_per_group 5
```

绘图结果先写回原实验目录；归档需同步对应CSV、案例表和图片。`results-backup` 保持原样。
