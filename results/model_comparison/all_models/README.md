# 七模型六指标优势案例筛选

生成日期：2026-12-13。使用同一PCN测试集的1,200个样本、8类各150个、视角 `00`，按 `taxonomy_id + model_id + view_id` 对齐七组已完成测试的CSV。总体均值见 [结果汇总](../../README.md)。

## 筛选规则

- CD-L1、CD-L2、EMD越低越好；F-score、Precision、Recall越高越好。距离列 `x1000` 为raw值乘1,000，F/P/R保持0～1；评估定义与总体汇总一致。
- 每个样本只将严格优于其余六组的模型记为胜出；最佳值并列时记为 `tie`。按最佳与次佳的分差降序排序，每模型、每指标最多取5例；不足5例时全部保留，没有胜出样本时只写表头。分差相同时按样本身份排序。
- 本次仅重新筛选历史测试评分，没有重新推理或重算EMD，也没有生成七模型同图。`selected_cases.csv` 的 `comparison_image_path` 留空。旧三模型的80张对比图与推理记录见 [原记录](../README.md)，其胜出身份属于原三模型比较。
- `*_pointcloud_path` 相对于仓库中的 `PoinTr/`，仅用于定位原实验NPZ；本目录不包含点云或checkpoint。AdaPoinTr的完整原实验未在本地找到，但已归档CSV足以完成筛选。

## 严格胜出数量

| 指标 | PCN | PCN_no_bn | PCN_bn | FoldingNet | OriginalFoldingNet | PoinTr | AdaPoinTr | 并列 | 入选数 | 筛选CSV |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| CDL1 | 1 | 15 | 2 | 3 | 1 | 59 | 1119 | 0 | 22 | [CSV](selected_cases.csv) |
| CDL2 | 2 | 32 | 6 | 8 | 1 | 115 | 1036 | 0 | 28 | [CSV](selections/CDL2/selected_cases.csv) |
| FScore | 2 | 30 | 5 | 0 | 0 | 41 | 1122 | 0 | 22 | [CSV](selections/FScore/selected_cases.csv) |
| Precision | 0 | 18 | 0 | 174 | 12 | 19 | 977 | 0 | 25 | [CSV](selections/Precision/selected_cases.csv) |
| Recall | 15 | 38 | 141 | 0 | 0 | 95 | 911 | 0 | 25 | [CSV](selections/Recall/selected_cases.csv) |
| EMD | 7 | 40 | 319 | 7 | 10 | 176 | 641 | 0 | 35 | [CSV](selections/EMD/selected_cases.csv) |

六个指标合计入选157个案例记录，跨指标允许重复选中同一样本。AdaPoinTr在六项指标上的严格胜出数量均最多；PCN有BN组在EMD和Recall上仍有较多局部优势。胜出数不等同于总体均值，也不能据此判断哪一种指标更符合视觉质量。

## 文件与复现

CD-L1结果位于本目录根级，其他指标位于 `selections/<指标>/`。每个指标包含：

- `all_sample_scores.csv`：1,200行七模型六项评分、原点云位置、当前指标最佳模型、分差及组内排名。
- `<模型小写>_wins.csv`：该模型严格胜出的完整排序清单。
- `selected_cases.csv`：每模型最多5个入选案例，保留全部七模型评分。
- `category_summary.csv`：8类的七模型六项均值、胜出数和并列数。

验证已逐项覆盖7,200次样本筛选、所有原始评分列、严格胜出条件、分差、排序、入选数量及分类汇总。CSV按UTF-8保存；Excel导入时将类别、物体、视角编号设为文本。

在仓库根目录、对应环境已激活时运行：

```text
python PoinTr/tools/compare_model_samples.py --metrics CDL1 CDL2 FScore Precision Recall EMD --top-k 5
```

补齐七模型原测试NPZ后，使用同次测试的预测点云与已有评分绘制对比图：

```text
python PoinTr/tools/compare_model_samples.py --metrics CDL1 CDL2 FScore Precision Recall EMD --top-k 5 --render-only
```

`--render-only` 会核对同一案例的输入、GT、采样索引和有效点掩码在七模型之间完全一致，再生成 `images/<指标>/` 下的图片，并回填 `selected_cases.csv` 的图片路径。它不重新推理或重算评分；图片使用归档CSV中的六项指标。当前缺少AdaPoinTr的 `artifacts/test/epoch_310/samples/`，完整七模型图片尚未生成。

默认只筛选时，脚本读取 `results/` 中七组归档CSV并更新本目录，不需要加载NPZ或checkpoint。可选的 `--infer` 需要七组完整本地实验点云、模型配置和checkpoint；当前缺少AdaPoinTr完整实验，因此本次未运行该模式。该模式的预测NPZ写入 `PoinTr/experiments/model_comparison/all_models/predictions/`，图片和评分记录写入本目录。
