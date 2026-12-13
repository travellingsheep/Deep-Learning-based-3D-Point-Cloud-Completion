# 六指标筛选与三模型推理对比

七模型的最新六指标筛选结果与157张对比图见 [all_models](all_models/README.md)。本页及现有80张图片保留原三模型比较范围。

生成日期：2026-12-11。六个指标均按 `taxonomy_id + model_id + view_id` 对齐同一批原测试评分，共1,200个样本，8类各150个，视角均为 `00`。筛选依据是历史评分；图片展示重新推理的预测。这里的“最低/最高”仅指选定指标，不表示所有方面都最好。

本目录仅归档说明、80张对比图、43份CSV和6份JSON推理记录，不包含预测点云或checkpoint。240份NPZ预测点云仍保留在本地 `PoinTr/experiments/model_comparison/predictions/`（相对于仓库根目录）。

## 共用规则

- 每个指标分别找出 PCN、FoldingNet、PoinTr 严格优于另外两者的样本。最低型指标按“第二低值减最低值”、最高型指标按“最高值减第二高值”计算 `selection_min_margin`，降序取各模型前5名。没有严格胜出样本的组留空；并列最低/最高不归入任何模型。
- CD-L1、CD-L2、EMD 越低越好，表中距离列 `x1000` 为原值乘1,000；F-score、Precision、Recall 越高越好，保持0～1。`inference_metrics.csv` 的 `*_raw` 距离未乘1,000。
- CD 保留预测与 GT 中 `x+y+z != 0` 的点；F/P/R 使用完整点集、严格距离阈值 `< 0.01`。EMD 使用完整16,384点、现有近似匹配实现，`eps=0.005, iterations=100`。
- 三模型使用原测试 checkpoint：PCN epoch 150、FoldingNet epoch 146、PoinTr epoch 298。逐个核对输入、GT、输入索引和有效点掩码相同后，统一使用 PCN 归档的缓存输入，以 `eval()` 和 `torch.inference_mode()` 推理，不重新采样或训练。
- 使用现有 `pointr` 环境、PyTorch 2.7.1+cu128、RTX 4060 Laptop GPU，随机种子为0。
- 图片内统一视角、坐标范围、颜色和点大小，按有效点掩码隐藏输入补零点。新图同时标注六项本次评分，底部标注本次推理的选定指标最优模型。
- 各指标可以选中同一样本，每个指标分别运行推理并保存结果。源点云路径和JSON中的checkpoint、来源CSV路径相对于 `PoinTr/`；`prediction_path` 相对于原实验目录 `PoinTr/experiments/model_comparison/`，仅用于追溯未归档的点云；`comparison_image_path` 相对于本目录。
- CSV 为 UTF-8。Excel 导入时将类别、物体和视角编号设为文本，保留前导零和完整编号。

## 图片与筛选清单

下表胜出数量来自全体1,200个样本；“图片数”是各模型最多5个案例的总数。

| 指标 | 方向 | PCN 胜出 | FoldingNet 胜出 | PoinTr 胜出 | 并列 | 图片数 | 图片目录 | 选中案例 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| CD-L1 | 最低 | 15 | 11 | 1174 | 0 | 15 | [CDL1](images/CDL1/) | [CSV](selected_cases.csv) |
| CD-L2 | 最低 | 45 | 33 | 1122 | 0 | 15 | [CDL2](images/CDL2/) | [CSV](selections/CDL2/selected_cases.csv) |
| F-score | 最高 | 44 | 0 | 1156 | 0 | 10 | [FScore](images/FScore/) | [CSV](selections/FScore/selected_cases.csv) |
| Precision | 最高 | 25 | 598 | 577 | 0 | 15 | [Precision](images/Precision/) | [CSV](selections/Precision/selected_cases.csv) |
| Recall | 最高 | 121 | 0 | 1078 | 1 | 10 | [Recall](images/Recall/) | [CSV](selections/Recall/selected_cases.csv) |
| EMD | 最低 | 152 | 25 | 1023 | 0 | 15 | [EMD](images/EMD/) | [CSV](selections/EMD/selected_cases.csv) |

FoldingNet 在 F-score 和 Recall 下没有严格最优样本，因此对应清单只有表头，没有生成该模型的入选案例。

五个新增指标共65组案例，完成195次模型推理；连同原 CD-L1 的15张图，共80张对比图。不同指标之间允许重复选中同一样本。

## 保存内容

原 CD-L1 的 CSV 和推理记录保存在本目录根级；15张原图保存在 `images/CDL1/`，CSV 中的图片链接已同步更新。原图保留只标注 CD-L1 的版式，原推理记录未重算 EMD。原 CD-L1 案例的15个胜出关系在重新推理后均保持。

其他五个指标分别保存在 `selections/<指标>/`。每个目录包括：

| 文件 | 内容 |
| --- | --- |
| `all_sample_scores.csv` | 1,200行三模型六项历史评分、类别与样本编号、选定指标最优模型和优势名次 |
| `category_summary.csv` | 8类的六项指标均值、选定指标下三模型胜出数及并列数 |
| `pcn_wins.csv`、`foldingnet_wins.csv`、`pointr_wins.csv` | 按选定指标优势排序的完整胜出清单 |
| `selected_cases.csv` | 实际选中的样本与图片路径 |
| `inference_metrics.csv` | 三模型本次六项评分、选定指标历史值、分差、`rerun_winner` 和 `winner_preserved` |
| `inference_run.json` | 模型配置、checkpoint、来源 CSV、环境和 EMD 参数 |

原实验目录中的 CD-L1 预测保存在 `predictions/<模型>/`，其他五个指标的预测保存在 `predictions/<指标>/<模型>/`，均未随本目录归档。NPZ 包含统一输入、GT、最终预测及 `first_output`。后者仅表示模型第一个返回值：当前 FoldingNet 的此返回值就是最终预测，不是第一次 folding 的中间结果。

## 验证与 EMD 排名变化

逐项核对了六个指标的筛选方向、严格胜出条件、优势排序和选中数量，并核对五份新增总表的六项历史评分相同。全部195份新增预测均为有限的 `(16384, 3)` 点云；同一案例的三模型输入、GT、输入索引和有效点掩码一致，全部图片及 CSV 链接有效。每个新增指标抽查了图片，并使用独立的双精度 KD-tree 核对一组三模型的距离与 F/P/R；浮点距离在0.01阈值附近出现的单点计数差已与阈值边界核对。

CD-L2、F-score、Precision、Recall 的全部50组案例保持原来的最优模型。EMD 的15组中14组保持，柜子 `02933112 / 62d67406fb239e21533276a8c0b1c862 / 00` 的排名变化如下，均为 EMD ×1000：

| 评分来源 | PCN | FoldingNet | PoinTr | 最低模型 |
| --- | ---: | ---: | ---: | --- |
| 历史 CSV | 57.9452 | 41.8691 | 56.8621 | FoldingNet |
| 本次推理 | 59.3107 | 63.2924 | 56.1682 | PoinTr |

[对应图片](images/EMD/foldingnet_04_02933112_62d67406fb239e21533276a8c0b1c862__view_00.png)保留历史筛选身份，底部明确标注本次最优为 PoinTr。

进一步固定此案例的 FoldingNet 预测点云、GT、参数并在每次调用前设置随机种子为0，重复计算3次近似 EMD：历史预测得到64.0296～69.0841，本次预测得到65.0979～65.4172，表明当前实现对同一输入重复计算也有波动。完整记录见 [emd_repeat_check.csv](selections/EMD/emd_repeat_check.csv)。历史评分与复查值之间差距的具体来源尚未完全定位，本次保留两套分数与排名。

## 如何比较指标

先检查某指标选中的最优模型，是否在形状覆盖、缺失部件、局部细节和离群点方面也更符合 GT，再对照同图中的其他五项得分。特别留意 Precision 高而 Recall 低、平均距离较低但部件缺失的案例。

这些是按指标优势选出的案例，适合检查指标与视觉判断不一致的情况；若要比较哪个指标普遍更符合人的判断，还需要在共同样本上做独立的视觉排序。不能仅从各指标的胜出数量判定指标本身最好。

## 重新运行

在 `PoinTr/` 目录、已激活对应环境时运行：

```text
python tools/compare_model_samples.py --metrics CDL1 CDL2 FScore Precision Recall EMD --top-k 5
```

脚本现已扩展为七模型，以上命令只更新 `results/model_comparison/all_models/` 的筛选CSV，不改写本页对应的历史三模型记录。加上 `--render-only` 可从已补齐的七模型测试点云绘图；单独重跑某指标时只保留对应名称，`--top-k` 调整每组数量。可选的 `--infer` 仍需要AdaPoinTr尚未补入的checkpoint和模型配置，本次未运行该模式。
