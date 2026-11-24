# 点云图片固定格式

本文件规定后续 PNG 输出的格式，不提供虚构的实验图片；图片与同目录 `sample.npz` 及评估表属于同一次评估。

<a id="triptych"></a>

## 1. triptych.png：输入—预测—GT 三联图

| 项目 | 固定格式 |
| --- | --- |
| 文件路径 | `<split>/epoch_<epoch:03d>/samples/<taxonomy_id>/<model_id>__view_<view_id>/triptych.png`。 |
| 画布 | PNG，1800 × 600 像素，白色背景，水平排列三个等宽面板。 |
| 面板与数据 | 从左到右为 `Input (2048)`、`Prediction (16384)`、`GT (16384)`，分别读取 NPZ 中 input、prediction、gt，input 只绘制 input_valid_mask 为 true 的点并注明有效点数。 |
| 坐标与视角 | 直接使用保存的 x、y、z，elevation=30°、azimuth=45°，三个面板采用相同的坐标范围和等比例坐标轴，不分别中心化。 |
| 坐标范围 | 合并有效输入、prediction、gt，取所有坐标分量的最小值和最大值，三个坐标轴共用该范围并各向外增加范围宽度的 5%。 |
| 点与颜色 | 三个面板统一使用蓝色散点，保持相同点大小，颜色不表示误差。 |
| 整图标注 | 必须包含 run_id、split、epoch、taxonomy_id、model_id、view_id、原始 CD-L1、F-score，并明确 F-score 使用 0.01 阈值。 |
| 数值显示 | CD-L1 标为 `CD-L1(raw)`，使用科学计数法；F-score 标为 `F-score@0.01`，使用 0～1 数值，不将其写为分类 accuracy。 |

粗输出已存入 NPZ，若要另画粗补全，单独导出 `coarse.png`，不要改变三联图面板顺序。

<a id="error-map"></a>

## 2. error.png：双向局部误差图（仅入选案例）

| 项目 | 固定格式 |
| --- | --- |
| 文件路径 | 与 triptych.png 同目录，文件名为 `error.png`。 |
| 画布 | PNG，1200 × 600 像素，白色背景，左右两个等宽面板。 |
| 左面板 | prediction 点云按 pred_to_gt_distance 着色，标题为 `Prediction → GT`，显示多余或位置偏离的预测点。 |
| 右面板 | gt 点云按 gt_to_pred_distance 着色，标题为 `GT → Prediction`，显示未被预测覆盖的真值区域。 |
| 坐标与视角 | 与该样本 triptych.png 相同，不再独立调整。 |
| 色标 | 两面板共享 viridis 色图和 `[0, 0.05]` 范围，颜色条标为 `Euclidean distance (raw)`，注明大于 0.05 的误差显示为上限颜色。 |
| 阈值与命中信息 | 标注阈值 0.01，以及 pred_hit_mask、gt_hit_mask 对应的未命中点数，注明距离未平方、未乘 1,000。 |
| 所需数组 | 必须基于本案例 `sample.npz` 中的 `prediction` 与 `gt` 按统一指标口径离线计算[最近邻数组](sample_arrays.md#nearest-neighbors)与[命中掩码](sample_arrays.md#hit-masks)并回写至该 `sample.npz`，不能按点序号或空间位置冒充误差着色。 |

<a id="case-review"></a>

## 3. 案例分析与图片关联

成功和失败案例使用 [cases.csv](cases.csv) 的固定字段与[筛选规则](README.md#cases)，每条案例必须能打开对应点云、三联图与误差图。

analysis 应说明可见现象，例如薄结构缺失、局部几何偏移或多余点，图片只能支持现象观察，不能将未验证的模型原因写成已证实结论。
