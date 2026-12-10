# PCN 实验结果样板与保存规范

本目录规定后续实现采用的保存格式，不代表训练代码已经支持导出，也不包含实际实验结果；CSV 样板只有表头，JSON 中的 `REPLACE_*` 和待填写的 `null` 必须在正式导出时替换。

## 1. 文件组织与通用规则

将样板复制到当前实验目录的 `artifacts/`，不要直接向本目录写实验数据。

```txt
<experiment_path>/
├── ckpt-best.pth                       # 训练流程已有的权重文件
├── ckpt-last.pth
├── ckpt-epoch-<epoch:03d>.pth           # 最后两轮已有；按 save_freq 定期保存待实现
└── artifacts/                         # 以下为拟补充的导出内容
    ├── run.json
    ├── model_config.json
    ├── metric_conventions.json
    ├── training_history.csv
    ├── checkpoints/
    │   └── epoch_<epoch:03d>.pth       # 归档案例所用权重，不覆盖
    └── <split>/                       # val 或 test
        └── epoch_<epoch:03d>/
            ├── sample_metrics.csv
            ├── metric_summary.csv
            ├── cases.csv
            └── samples/
                └── <taxonomy_id>/
                    └── <model_id>__view_<view_id>/
                        ├── sample.npz
                        ├── triptych.png
                        └── error.png  # 仅入选案例
```

- 文本使用 UTF-8，CSV 第一行为固定表头，包含逗号、引号或换行的字段遵循标准 CSV 引号转义。
- 所有记录路径相对于该实验的 `artifacts/`，使用 `/`；已有 checkpoint 的路径可写为 `../ckpt-best.pth`。
- `run_id` 是实验唯一名称，`split` 为 `train`、`val` 或 `test`，`epoch` 为训练代码实际使用的从 0 开始的整数。
- `taxonomy_id`、`model_id`、`view_id` 必须按字符串读取，保留类别和视角编号的前导零；PCN 视角编号使用 `00` 至 `07`。
- 单个评估样本的唯一键为 `(run_id, split, epoch, taxonomy_id, model_id, view_id)`，同一张表中不得重复。
- 空 CSV 单元格表示未计算或未保存，不能用 `0` 冒充缺失指标；正式计算出的零分仍写 `0`，JSON 中仅可选缺失项使用 `null`。
- 指标由最终 `prediction` 与 `gt` 计算；点云、指标和图片必须来自同一次评估，不能重新随机采样后拼接。
- 指标表保存原始 CD 和 EMD，不乘以 1,000；展示时需要缩放的，应在列名或图注中注明，F-score、precision、recall 一律保存为 0～1。
- 改变数据划分、模型、预处理或指标约定时使用新的 `run_id`，避免将不同实验口径的记录混在一起。

## 2. 样板索引

| 内容 | 样板与字段说明 |
| --- | --- |
| 采样、补点与点云数组 | [sample_arrays.md](sample_arrays.md) |
| 模型与权重对应关系 | [model_config.json](model_config.json)、[字段说明](#model-config) |
| 实验信息与保存频率 | [run.json](run.json)、[字段说明](#run-record) |
| 训练历史 | [training_history.csv](training_history.csv)、[字段说明](#training-history) |
| 逐样本评估 | [sample_metrics.csv](sample_metrics.csv)、[字段说明](#sample-metrics) |
| 指标约定 | [metric_conventions.json](metric_conventions.json)、[计算定义](#metric-conventions) |
| 类别与整体汇总 | [metric_summary.csv](metric_summary.csv)、[字段说明](#metric-summary) |
| 成功与失败案例清单 | [cases.csv](cases.csv)、[固定规则与字段说明](#cases) |
| 三联图与误差图 | [visualization.md](visualization.md) |

<a id="model-config"></a>

## 3. 模型与权重对应关系

[model_config.json](model_config.json) 的 `model` 保存实际生效的全部模型配置，当前 PCN 样板包含 `NAME`、`num_pred`、`encoder_channel`，不要只保存配置源文件名。

`checkpoints` 中每项包含 `path`、`epoch`、`role`，其中 `role` 为 `best`、`last` 或 `epoch`；同一路径被覆盖时更新记录。

定期保存和最后两轮保存的独立权重均使用 `role: "epoch"`，路径可填写 `../ckpt-epoch-<epoch:03d>.pth`。将 JSON 样板中的 `REPLACE_EPOCH` 替换为实际 epoch 的 3 位补零编号，只登记实际生成的文件。

`ckpt-best.pth` 和 `ckpt-last.pth` 会被覆盖，只能作为当前模型的别名；归档完整点云或成功/失败案例时，已有对应轮次的不覆盖权重可直接登记并引用，否则将当次权重另存为 `checkpoints/epoch_<epoch:03d>.pth` 并登记，不能用后来更新的权重解释历史结果。

<a id="run-record"></a>

## 4. 实验信息与保存频率

[run.json](run.json) 固定记录实验 ID、种子、代码版本、数据根目录、模型配置路径、实际生效的完整配置、保存频率和案例选择规则。

- `effective_config` 导出完整解析后的实际配置，展开引用的基础配置，不能仅写原 YAML 文件路径。
- `effective_config.save_freq` 记录拟新增命令行参数 `--save_freq` 的实际值，样板默认值为 0，关闭定期归档；大于 0 时，每完成 `save_freq` 轮额外保存一份 `ckpt-epoch-<epoch:03d>.pth`，仅在 `save_freq > 0` 且 `(epoch + 1) % save_freq == 0` 时触发。断点续训沿用原 epoch 编号；保留现有 `best`、`last` 和最后两轮的保存行为。该参数尚未接入训练代码，保存间隔只在此字段记录。
- `code_revision` 记录 Git commit，`working_tree_dirty` 记录运行时是否有未提交修改；若为 `true`，`source_snapshot_path` 必须指向实际运行的源码快照，不能只用 commit 代表运行代码。
- `dataset_root` 是本地实际数据目录，其他结果路径仍按第 1 节以 `artifacts/` 为基准。
- `save_policy` 规定每次验证保存全量样本指标、默认不保存验证点云与验证图片（可通过 `--save_val_pc` 按需开启验证点云保存，开启时记录为 `every_validation`），最终测试保存全部测试点云和指标；最终测试完成后仅对入选案例离线计算局部误差数组并生成 `triptych.png` 与 `error.png`。
- `case_selection` 使用第 8 节的规则；样板中的数值是保存约定，未实际执行的策略不能标为已经完成。

<a id="training-history"></a>

## 5. 训练历史

[training_history.csv](training_history.csv) 每行对应一个训练 epoch；PCN 填写全部字段，其他模型的细输出权重字段留空。

| 字段 | 含义 |
| --- | --- |
| run_id、epoch | 实验与 epoch。 |
| sample_count | 本轮实际进入损失计算的训练样本数，不包含被 drop_last 丢弃的样本。 |
| coarse_loss_raw、fine_loss_raw | 按实际处理样本数加权平均的原始粗、细输出损失，均未乘损失权重，也未乘以 1,000。 |
| total_loss_raw | 每个 batch 先计算实际训练目标，再按样本数求本轮平均；PCN 为 `coarse + alpha * fine`，未乘以 1,000。 |
| learning_rate | 本轮开始时实际使用的学习率，当前 PCN 单一学习率配置使用一个数值。 |
| fine_loss_weight_start、fine_loss_weight_end | 本轮首个、末个 batch 使用的细输出权重 alpha；粗输出权重固定为 1。逐 batch 权重保存在 TensorBoard 的 `Loss/Batch/FineWeight`。 |

<a id="metric-conventions"></a>

## 6. 指标约定

[metric_conventions.json](metric_conventions.json) 规定拟采用的统一计算口径；其中的有效点规则需要后续代码实现，不能将当前错误的坐标和过滤结果标为符合该规范。

记 `d_pred` 为每个预测点到最近 GT 点的欧氏距离，`d_gt` 为反向距离，均非平方距离：

```txt
cd_l1_raw = (mean(d_pred) + mean(d_gt)) / 2
cd_l2_raw = mean(d_pred ** 2) + mean(d_gt ** 2)
precision = mean(d_pred < 0.01)
recall = mean(d_gt < 0.01)
fscore = 2 * precision * recall / (precision + recall)
```

precision 与 recall 均为零时，fscore 为零；两个方向均保留真实零坐标点，GT 和预测不补点、不按坐标和过滤，输入补零由显式掩码单独标记。

阈值采用严格小于，坐标尺度由实验配置中的预处理设置说明，不能将同一个阈值用于任意尺度后直接比较结果；原日志中的 CD 数值需除以 1,000 才能填入原始 CD 列。

`emd_raw` 为可选项，定义为近似 EMD 返回的逐点平方距离开方后的均值，启用时记录 `eps=0.005`、`iterations=100`，未计算时留空。

<a id="sample-metrics"></a>

## 7. 逐样本指标与汇总

[sample_metrics.csv](sample_metrics.csv) 每行对应一个评估样本，val 和 test 分别保存，所有指标只对应最终预测。

| 字段 | 含义与必填要求 |
| --- | --- |
| run_id、split、epoch、taxonomy_id、model_id、view_id | 样本唯一键，必填。 |
| checkpoint_path | 对应权重的固定归档路径；验证时尚未归档可留空，但必须通过 run_id 和 epoch 标识本次结果，最终测试必填。 |
| input_count、prediction_count、gt_count | 实际评估的点数，当前 PCN 分别为 2048、16384、16384。 |
| cd_l1_raw、cd_l2_raw、fscore、precision、recall | 按第 6 节计算的指标，必填。 |
| emd_raw | 可选，未计算留空。 |
| pointcloud_path、triptych_path、error_image_path | 保存时填写文件路径，未保存留空；最终测试必须填写 pointcloud_path，入选案例离线生成后必须填写 triptych_path 与 error_image_path，非入选样本图片列留空。 |

<a id="metric-summary"></a>

[metric_summary.csv](metric_summary.csv) 固定采用以下字段：

| 字段 | 含义 |
| --- | --- |
| run_id、split、epoch | 本次评估身份。 |
| aggregation | `category` 表示单类别样本平均，`category_mean` 表示先类别平均再平均，`sample_mean` 表示直接对全部样本平均。 |
| taxonomy_id | 单类别行必填，整体两种汇总行留空。 |
| sample_count、category_count | 本行涉及的物体样本数与类别数，单类别行的 category_count 为 1。 |
| cd_l1_raw、cd_l2_raw、fscore、precision、recall、emd_raw | 对逐样本指标分别取平均，不能先平均 precision/recall 再用它们重新计算整体 fscore；EMD 未全量计算时该汇总列留空。 |

<a id="cases"></a>

## 8. 成功与失败案例清单

[cases.csv](cases.csv) 记录入选案例，指标必须从同次 `sample_metrics.csv` 复制，禁止重新推理后沿用旧分数。

固定按整个评估 split 的 `cd_l1_raw` 排序，最低 5 个标为 `success`，最高 5 个标为 `failure`；同分时依次按 taxonomy_id、model_id、view_id 字符串升序确定先后，case_rank 在两组内分别从 1 开始。

这是相对表现分组，不代表存在课程规定的绝对及格阈值；若评估样本不足 10 个，每组取 `floor(样本数 / 2)` 个，避免两组重叠，少于 2 个不生成案例行。

| 字段 | 固定含义 |
| --- | --- |
| run_id、split、epoch、taxonomy_id、model_id、view_id | 关联逐样本指标的唯一键。 |
| case_type、case_rank | `success` 或 `failure`，及本组内名次。 |
| selection_metric、selection_direction、selection_scope | 分别为 `cd_l1_raw`、`asc` 或 `desc`、`split`，success 对应 asc，failure 对应 desc。 |
| cd_l1_raw、cd_l2_raw、fscore、precision、recall | 从逐样本指标表复制的实际值。 |
| checkpoint_path | 本次案例对应且不再覆盖的权重归档文件，完整案例归档时必填。 |
| pointcloud_path、triptych_path | 原始点云数组和三联图路径，必填。 |
| error_image_path | 入选案例的双向局部误差图路径，离线生成后必填。 |
| tags | 可选现象标签，多个标签用分号分隔，如 `thin_structure;missing_part`。 |
| analysis | 人工填写的可见现象与简短分析，可暂时留空，提交案例分析前必须填写，推测原因须注明是推测。 |

例如一条正式案例应能直接回答：哪个实验的哪个样本、为何入选、实际分数是多少、使用哪个模型、点云与图片在哪里、观察到了什么问题。
