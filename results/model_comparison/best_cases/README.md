# 七组实验各自的最佳测试样例

读取七组正式测试的 `sample_metrics.csv`，按实验名合并为 `merged_test_metrics.csv`，再从该总表按实验、指标分别排序，每组每项取前5个。七组为 PCN、PCN_no_bn、PCN_bn、FoldingNet、OriginalFoldingNet、PoinTr、AdaPoinTr；每组1,200个样本，总表8,400行，样本身份由 `taxonomy_id + model_id + view_id` 确定。

## 筛选规则

- CDL1、CDL2、EMD 升序；FScore、Precision、Recall 降序。同分时按样本身份升序取满5个。
- 每组只按自身指标排名，不要求胜过其他实验。不同指标、不同实验可以选中同一样本。
- 全部原始列原样保留；三个距离指标的 `*_raw` 未乘1,000，F/P/R保持0～1。评估定义见[结果汇总](../../README.md)。
- `source_csv` 相对于仓库根目录；原始 `pointcloud_path`、`checkpoint_path` 相对于对应实验的原始 `artifacts/`，图片路径相对于归档CSV对应的 `artifacts/`。未生成图片的样本仍保留空图片路径。
- CSV 为 UTF-8 BOM。Excel导入时将类别、物体、视角编号设为文本，保留前导零。

## 产物

| 文件 | 行数 | 内容 |
| --- | ---: | --- |
| [merged_test_metrics.csv](merged_test_metrics.csv) | 8,400 | 七组完整测试记录，含实验名称和来源CSV |
| [best5_all_metrics.csv](best5_all_metrics.csv) | 210 | 七组、六项指标各5例，含指标、排序方向与组内名次 |
| [best5_CDL1.csv](best5_CDL1.csv) | 35 | 每组 CD-L1 最低的5例 |
| [best5_CDL2.csv](best5_CDL2.csv) | 35 | 每组 CD-L2 最低的5例 |
| [best5_FScore.csv](best5_FScore.csv) | 35 | 每组 F-score 最高的5例 |
| [best5_Precision.csv](best5_Precision.csv) | 35 | 每组 Precision 最高的5例 |
| [best5_Recall.csv](best5_Recall.csv) | 35 | 每组 Recall 最高的5例 |
| [best5_EMD.csv](best5_EMD.csv) | 35 | 每组 EMD 最低的5例 |

现有 [all_models](../all_models/README.md) 筛选的是七组之间的严格胜出案例，部分实验不足5例；上一级保留旧三模型对比。本目录为每个实验自身的最优案例，不改写这些历史结果。本次未重新推理、重算指标或生成新图片。

在仓库根目录、已激活 `pointr` 环境时运行：

```text
python PoinTr/tools/select_model_best_cases.py
```
