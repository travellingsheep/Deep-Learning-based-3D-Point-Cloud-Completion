# sample.npz 固定数组格式

本文件是二进制 NPZ 的字段样板，不是实际点云文件；后续导出采用 NumPy 压缩 NPZ，不使用对象数组或 pickle。

文件位置固定为 `<split>/epoch_<epoch:03d>/samples/<taxonomy_id>/<model_id>__view_<view_id>/sample.npz`，路径以实验 `artifacts/` 为基准，身份信息与 [sample_metrics.csv](sample_metrics.csv) 对应。

<a id="pointclouds"></a>

## 1. 必填点云数组

| 数组名 | shape | dtype | 含义 |
| --- | --- | --- | --- |
| input | `(2048, 3)` | float32 | 当次实际送入模型的点云，保留输入顺序及补零位置。 |
| coarse | `(1024, 3)` | float32 | 当前 PCN 的粗补全输出。 |
| prediction | `(16384, 3)` | float32 | 最终细补全输出，也是指标评估对象。 |
| gt | `(16384, 3)` | float32 | 与预测处于同一坐标系的完整真值。 |

四个数组均保存当次评估使用的归一化坐标，不在保存时额外中心化、缩放、重采样或排序，坐标三个分量依次为 x、y、z，不含 batch 维度。

图像读取这些数组生成，不能将后来重新推理的结果当成当次评估结果。

<a id="sampling"></a>

## 2. 必填采样与补点数组

| 数组名 | shape | dtype | 含义 |
| --- | --- | --- | --- |
| input_sample_indices | `(2048,)` | int64 | input 各位置对应原始残缺文件的零起始行号，重复采样保留重复索引，补零位置写 `-1`。 |
| input_valid_mask | `(2048,)` | bool | 真实输入点为 true，人工补零为 false，必须与 `input_sample_indices >= 0` 一致。 |

对于第 i 个真实输入点，共享变换满足 `input[i] = (loaded_partial[input_sample_indices[i]] - center) / scale`；对于补零点，直接保存 `[0,0,0]`。

有效原点也是合法真实点，不可只用坐标值判断补点，GT 按数据集原顺序保存且不添加补点。

<a id="nearest-neighbors"></a>

## 3. 双向最近邻数组（仅入选案例）

| 数组名 | shape | dtype | 含义 |
| --- | --- | --- | --- |
| pred_to_gt_distance | `(16384,)` | float64 | 每个 prediction 点到最近 GT 点的欧氏距离，未平方、未乘 1,000。 |
| gt_to_pred_distance | `(16384,)` | float64 | 每个 GT 点到最近 prediction 点的欧氏距离，未平方、未乘 1,000。 |
| pred_to_gt_index | `(16384,)` | int64 | prediction 各点匹配到的 gt 数组零起始索引。 |
| gt_to_pred_index | `(16384,)` | int64 | gt 各点匹配到的 prediction 数组零起始索引。 |

索引始终指向本 NPZ 内的完整数组，不能指向被隐式过滤或重排后的数组；距离先按实际评估精度得出，再以 float64 保存，指标与掩码从同一距离结果生成。

<a id="hit-masks"></a>

## 4. 阈值命中数组（仅入选案例）

| 数组名 | shape | dtype | 含义 |
| --- | --- | --- | --- |
| pred_hit_mask | `(16384,)` | bool | `pred_to_gt_distance < 0.01`，均值为 precision。 |
| gt_hit_mask | `(16384,)` | bool | `gt_to_pred_distance < 0.01`，均值为 recall。 |

保存阈值命中数组时同时保存第 3 节全部最近邻数组，未启用的可选数组直接省略，不能填空数组或伪造全零结果。

## 5. 保存范围

最终测试保存每个样本的必填数组；训练期验证每次保存全量指标，默认不保存验证点云（仅传入 `--save_val_pc` 时按需保存）；双向最近邻与命中掩码仅对最终入选的成功／失败案例离线计算并回写至对应 `sample.npz`，非入选样本省略这些键。
