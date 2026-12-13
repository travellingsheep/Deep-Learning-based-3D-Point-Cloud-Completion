# AdaPoinTr 缺失产物清单

请补充 AdaPoinTr 在 PCN 数据集上的原始训练产物，对应最终选中 epoch 310、训练到约600 epoch的那次实验。请提供实际保存的文件；未保存的项目请注明。

## 1. 逐 epoch 验证指标原始数据（最优先）

- 每次验证的 `artifacts/val/epoch_XXX/metric_summary.csv`。
- 若已合并为 `validation_summary.csv`，提供完整合并文件。
- 若有，每次验证的 `artifacts/val/epoch_XXX/sample_metrics.csv`。
- 覆盖本次训练的全部实际验证 epoch，至少包含 epoch、CD-L1、CD-L2、F-score；保留原始表头与单位说明。

## 2. TensorBoard 原始文件

- 本次实验训练、验证目录下的全部 `events.out.tfevents.*`。
- 若验证目录命名为 `test`，一并提供该目录。
- 若有断点续训，包含续训前后的全部事件文件。

## 3. 训练历史与日志

- `training_history.csv`：逐 epoch 损失、学习率等记录。
- `full.log`、带日期的训练 `.log`：包含完整训练和验证输出。

## 4. 实验配置与运行记录

- 实际使用的 `config.yaml`；若引用外部基础配置，一并提供对应文件。
- 若有，提供 `artifacts/run.json`、`metric_conventions.json`、`model_config.json`。
- 保留训练参数、数据划分、指标缩放及验证 CD 是否过滤零点的记录。

## 5. 模型权重

- `ckpt-best.pth`：对应 epoch 310。
- `ckpt-last.pth`。
- 实际保留的全部 `ckpt-epoch-XXX.pth`。

## 6. 中间验证点云（若曾保存）

- `artifacts/val/epoch_XXX/samples/` 下保存的预测 NPZ。
- 若未保存逐轮验证点云，请注明。

## 本地已有内容

- 训练损失、学习率、验证指标的曲线图片。
- epoch 310 的最终测试 CSV：1200个样本、六项指标。
- epoch 310 的1200份测试点云 NPZ，包含输入、预测与 GT。

优先补充第1项；若没有验证 CSV，请优先提供第2项。已有最终测试 CSV 和测试 NPZ 无需重复提供。
