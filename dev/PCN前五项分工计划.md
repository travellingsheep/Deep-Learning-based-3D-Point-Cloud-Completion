# PCN 项目前五项待办分工计划（两人协作）

本计划依据 [PCN项目前五项完成情况.md](dev/PCN项目前五项完成情况.md) 第三部分（实验运行与结果保存）及 [样板总说明](dev/templates/README.md) 制定，按**代码耦合最小、依赖单向、工作量约 50% / 50%** 原则拆分为同学 A 与同学 B 两路并行任务。

---

## 一、全局不变量与共享约定

以下规则适用于两人全部开发与产出，后文不再重复：

1. **目录与接口规范**：所有新增结构化产物位于 `<experiment_path>/artifacts/`，字段类型、文件名与目录层级严格遵循 [dev/templates/README.md](dev/templates/README.md)、[sample_arrays.md](dev/templates/sample_arrays.md) 与 [visualization.md](dev/templates/visualization.md)。
2. **实验目录管理**：沿用官方 `--config`、`--exp_name` 与 `experiments/<配置名>/<配置目录名>/<实验名>/` 组织方式；每次新实验使用独立目录，仅断点续训复用原目录。
3. **身份与路径约定**：
   - 评估样本唯一键为 `(run_id, split, epoch, taxonomy_id, model_id, view_id)`，其中 `taxonomy_id`、`model_id`、`view_id` 必须按字符串保存并保留前导零（PCN 视角为 `00`～`07`），`epoch` 从 `0` 开始。
   - 记录文件内的路径均相对于当前实验的 `artifacts/`，统一使用 `/` 分隔符。
4. **数值与缺失值口径**：
   - 新增 CSV 均保存**原始未缩放**的 CD/EMD（不乘 1,000）；`fscore`、`precision`、`recall` 一律保存为 `0～1`。
   - 未计算或未保存的指标/路径在 CSV 中留空，禁止写 `0` 冒充缺失；JSON 仅可选缺失项写 `null`。
   - 同一次评估的 `sample_metrics.csv`、`sample.npz`、`cases.csv`、`triptych.png`、`error.png` 必须同源，禁止重新采样或重新推理后拼接。
5. **验证集配置前置约定（基于官方仓库必改）**：
   - 官方 GitHub 仓库中 [cfgs/PCN_models/PCN.yaml](cfgs/PCN_models/PCN.yaml)（以及 `cfgs/PCN_models/` 下其余模型 YAML）默认将 `dataset.val.others.subset` 写为 `'test'`。两人开始实验与自测前，必须将其改为 `'val'`（`train` 与 `test` 保持不变，详情见 [验证集配置修改说明.md](验证集配置修改说明.md)）。
   - 官方代码原将验证期日志文案写死为 `Test[...]` / `TEST RESULTS`、TensorBoard 验证曲线目录写死为 `test/`；本轮由同学 A 与同学 B 顺手统一改为 `Val[...]` / `VAL RESULTS` 和 `val/`（`test()` 函数内真实测试日志保持 `Test[...]` / `TEST RESULTS` 不变）。
6. **点云、图片与局部误差保存策略（已确认）**：
   - 训练期验证（频率由 `val_freq` 控制）每次只保存全量指标表，**默认不保存验证点云和图片**（提供可选命令行参数 `--save_val_pc`，默认关闭，按需开启验证点云保存）。
   - 最终基准测试（`--test`）保存全部测试样本的 `sample.npz`（仅 6 个必填点云与采样数组，不存双向最近邻与命中掩码）。
   - 最终测试完成后，由离线脚本基于 `sample_metrics.csv` 筛选成功/失败案例，读取入选案例的 `sample.npz`（`prediction`、`gt`）离线计算 6 个局部误差数组并回写进对应案例的 `sample.npz`，随后生成入选案例的 `triptych.png` 与 `error.png`。
7. **代码所有权边界（防冲突）**：
   - 新增功能优先拆分为独立辅助模块，减少对原代码侵入。
   - 唯一共同涉及的核心文件 [tools/runner.py](tools/runner.py) 按函数切分：`run_net()` 归同学 A，`validate()`、`test_net()`、`test()` 归同学 B。

---

## 二、前五项当前完成情况核查

| 评分项 | 已有基础 | 当前主要缺口 | 与第三部分对应关系 |
| --- | --- | --- | --- |
| 1. 点云数据处理 | 可读取 PCN 残缺/完整点云并完成 2,048 点采样 | val/test 随机采样缺乏固定复现；`tools/inference.py` 与训练/评估采样补点方式不一致；未透传采样索引与有效点掩码 | 对应 `sample.npz` 的 `input_sample_indices`、`input_valid_mask` 与独立推理对齐 |
| 2. 网络模型实现 | PoinTr 已提供 PCN 模型与配置 | 与原论文存在 BN、CD-L2、1:1 权重差异（已确认先采用 PoinTr 现有版本统一对比） | 对应 `run.json` 与 `model_config.json` 如实记录实际生效模型配置 |
| 3. 损失函数与训练 | 可完成训练并输出部分文本日志和 TensorBoard 曲线 | 官方仓库 YAML 默认将 `val` 指向 `'test'`（按第一节共享约定改为 `'val'`）；缺少独立完整配置、完整终端日志 `full.log`、`--save_freq` 定期归档、总损失/学习率曲线、结构化 `training_history.csv` | 对应第三部分第 1～5 项 |
| 4. 指标计算 | 可计算 CD-L1、CD-L2、F-score@1% 及测试集 EMD | Chamfer 零点过滤按坐标和判断会误删真实点；缺 `precision`/`recall`；验证日志/TB 写入 EMD 占位 `0.0`；缺逐样本与分类/整体汇总 CSV | 对应第三部分第 4 项（TB 去占位）与第 6 项 |
| 5. 结果可视化 | 独立推理可导出输入和预测图（无 GT） | 缺全量 `sample.npz` 落盘、统一视角/坐标范围三联图 `triptych.png`、成功/失败案例清单 `cases.csv`、局部误差数组与 `error.png` | 对应第三部分第 7～9 项 |

---

## 三、两人分工总览与依赖关系

```text
[同学 A：实验运行与训练基建] ──(目录/配置/权重登记)──▶ [同学 B：数据元数据、指标重构与评估落盘]
                                                                 │
                                                (按 templates 固定格式输出 CSV + NPZ)
                                                                 ▼
                                                     [同学 A：离线案例筛选与可视化出图]
```

- **单向解耦**：借助 `dev/templates/` 既定 schema，两人可从第 1 天起完全并行开发——同学 A 用构造的测试用 `sample_metrics.csv` 与 `sample.npz` 即可独立完成案例筛选和全部可视化开发；同学 B 专注打通数据采样元数据、正确指标计算与 `sample.npz`/CSV 落盘。
- **分工定位**：
  - **同学 A（实验运行基建 + 离线案例、局部误差与可视化）**：负责实验配置、日志、checkpoint 定期保存与登记、训练曲线/历史，以及最终测试后的离线案例筛选、入选案例局部误差数组计算回写与 `triptych.png`/`error.png` 渲染。
  - **同学 B（数据采样元数据 + 评估指标重构 + 点云/指标落盘与推理对齐）**：负责数据集采样索引与掩码透传、修复指标计算并补全指标、导出 `metric_conventions.json` / `sample_metrics.csv` / `metric_summary.csv` / 全量 `sample.npz`（仅 6 个必填数组），以及对齐 `tools/inference.py`。

---

## 四、跨人接口契约（写死防冲突，AI 开发须严格遵守）

以下 5 条契约用于保证两人（或两个独立 AI）并行编码后可直接合并运行，不得擅自更改签名或路径约定：

1. **`PCNDataset` / `PCNv2` 返回格式契约**
   - `__getitem__` 保持外层三元组 `(taxonomy_id, model_id, data)` 不变，避免破坏 `run_net()` 与其他数据集解包。
   - `PCN` / `PCNv2` 的 `data` 固定为三元组 `(partial, gt, meta)`，其中 `meta` 为字典：`{"view_id": str（两位补零，如 "00"）, "input_sample_indices": int64 (2048,), "input_valid_mask": bool (2048,)}`。
   - `run_net()` 继续只读取 `data[0]` 与 `data[1]`，与同学 B 改动零冲突。
2. **`--test` 模式下的 `run_id`、`epoch` 与权重归档契约**
   - `run_id` 统一取 `args.exp_name`（`--test` 模式下 `utils/parser.py` 已自动添加 `test_` 前缀）。
   - `test_net()` 通过 `torch.load(args.ckpts, map_location='cpu').get('epoch', 0)` 获取 `epoch`（缺失或 `< 0` 时按 `0` 处理），不修改 `tools/builder.py` 的 `load_model()` 返回值。
   - 测试开始时将 `args.ckpts` 复制归档至 `<experiment_path>/artifacts/checkpoints/epoch_<epoch:03d>.pth`，测试期 `sample_metrics.csv` 与 `cases.csv` 的 `checkpoint_path` 统一填相对路径 `checkpoints/epoch_<epoch:03d>.pth`。
3. **跨人参数与 `Metrics` 兼容契约**
   - 同学 B 在 `validate()` 中一律使用 `getattr(args, 'save_val_pc', False)` 读取开关，确保未合并同学 A 的 `utils/parser.py` 时也能独立自测。
   - 同学 B 改造 [utils/metrics.py](utils/metrics.py) 时必须保留 `Metrics` 类的既有对外接口（`Metrics(config.consider_metric, values)`、`better_than()`、`state_dict()`、`Metrics.names()` 及 `consider_metric='CDL1'` 的兼容口径），保证 `run_net()` 的 `ckpt-best.pth` 判断与 `--resume` 断点续训不受破坏；新增原始未缩放指标（`cd_l1_raw`、`cd_l2_raw`、`precision`、`recall`、`fscore`、`emd_raw`）通过新增函数或独立结构化字典返回。
4. **确定性采样 `seed` 传递契约**
   - 同学 A 在 [main.py](main.py) 解析完 `config` 后，将 `args.seed`（`None` 时按 `0`）写入 `config.dataset.val.others.seed` 与 `config.dataset.test.others.seed`（前提为对应配置节点存在）。
   - 同学 B 在 `PCN` / `PCNv2` 中通过 `getattr(config, 'seed', 0)` 读取种子，按 `(seed, taxonomy_id, model_id, view_id)` 派生独立局部 RNG 完成 `val`/`test` 确定性抽样，无需改动 `tools/builder.py`。
5. **命名、TensorBoard、续训去重与离线脚本 CLI 契约（同学 A）**
   - 完整终端日志固定保存为 `<experiment_path>/full.log`（UTF-8）。
   - 训练期 TensorBoard 新增标量 tag 固定为：`Loss/Batch/Total`、`Loss/Epoch/Total`、`LR/Epoch`。
   - `--resume` 续训时 `artifacts/training_history.csv` 保留历史行，若出现相同 `epoch` 则覆盖该行而非重复追加。
   - 离线案例筛选、局部误差回写与出图脚本固定路径为 `tools/render_artifacts.py`，固定命令行入口：
     `python tools/render_artifacts.py --artifacts_dir <experiment_path>/artifacts --split test --epoch <epoch>`。

---

## 五、同学 A 待办清单

### 负责文件范围
- 修改：[main.py](main.py)、[utils/parser.py](utils/parser.py)、[utils/config.py](utils/config.py)、[tools/runner.py](tools/runner.py)（仅 `run_net()` 段）
- 新增：实验元数据与日志模块（建议 `utils/exp_tracker.py`）、离线案例筛选与可视化脚本（固定为 `tools/render_artifacts.py`）

### 具体待办
1. **独立完整配置导出（`run.json`、`model_config.json`）**
   - 展开 `_base_` 并将 `others` 合并覆盖，导出仅含最终生效值的 `effective_config`，不再依赖实验目录外 YAML。
   - 记录实验目录路径、模型/数据/预处理（含输入点数）/优化器/调度器/训练与评估参数、`seed`、`num_workers`、CLI 启动参数、`CUDA_VISIBLE_DEVICES`、实际 GPU 编号及进程/设备对应关系、`save_freq`、`save_val_pc`。
   - 记录 `code_revision`（Git commit）、`working_tree_dirty`；脏工作区时保存源码快照并填写 `source_snapshot_path`。
   - 按 `model_config.json` 样板导出实际生效模型配置，并同步调整 `run.json` 中的 `save_policy`。
2. **完整终端日志 `full.log`**
   - 在官方 `<timestamp>.log` 之外新增 `<experiment_path>/full.log`，统一捕获全部标准输出与标准错误（兼容 Windows 环境与异常堆栈）。
3. **checkpoint 定期保存与权重登记（`--save_freq`）**
   - 在 `utils/parser.py` 新增整数参数 `--save_freq`（默认 `0` 关闭）以及可选布尔开关 `--save_val_pc`（默认 `False`，供验证期按需开启点云保存）。
   - 在 `run_net()` 中保留现有 `ckpt-best.pth`、`ckpt-last.pth` 与最后两轮保存逻辑；当 `save_freq > 0` 且 `(epoch + 1) % save_freq == 0` 时，额外保存不覆盖的 `ckpt-epoch-<epoch:03d>.pth`，断点续训沿用原 `epoch`。
   - 实时更新 `model_config.json` 的 `checkpoints` 列表（`best`/`last`/`epoch` 及实际 3 位补零文件名），并提供案例归档权重另存至 `artifacts/checkpoints/epoch_<epoch:03d>.pth` 的辅助方法。
4. **训练期 TensorBoard 曲线与 `training_history.csv`**
   - 在 [main.py](main.py) 中将 `val_writer` 的 TensorBoard 目录名从 `'test'` 改为 `'val'`（`os.path.join(args.tfboard_path, 'val')`）。
   - 在 `run_net()` 补充写入总损失（`Loss/Batch/Total`、`Loss/Epoch/Total`）与学习率（`LR/Epoch`）标量曲线。
   - 每轮结束后向 `artifacts/training_history.csv` 写入一行（续训时同 `epoch` 覆盖更新、不重复追加）：`run_id`, `epoch`, `sample_count`（实际进入损失计算的样本数，不含 `drop_last` 丢弃样本）、按实际样本数加权平均的未缩放 `coarse_loss_raw` / `fine_loss_raw` / `total_loss_raw`、本轮开始时的 `learning_rate`。
5. **案例筛选脚本（`cases.csv`）**
   - 读取指定 `<split>/epoch_<epoch:03d>/sample_metrics.csv`，按 `cd_l1_raw` 升序取前 5 个为 `success`、降序取前 5 个为 `failure`；同分按 `taxonomy_id`、`model_id`、`view_id` 字符串升序打破平局；处理样本数 `< 10`（各取 `floor(N/2)`）与 `< 2`（不生成行）边界。
   - 复制同次指标并关联 `checkpoint_path`、`pointcloud_path`、`triptych_path`、`error_image_path`，保留 `tags` 与 `analysis` 列待人工填写。
6. **入选案例局部误差计算与出图（`triptych.png`、`error.png`）**
   - 对入选的成功/失败案例，读取对应 `sample.npz` 的 `prediction` 与 `gt`，按 `metric_conventions.json` 统一欧氏最近邻口径离线计算 6 个局部误差数组（`pred_to_gt_distance`、`gt_to_pred_distance`、`pred_to_gt_index`、`gt_to_pred_index`、`pred_hit_mask`、`gt_hit_mask`），核对所得 CD-L1 / F-score 与 `sample_metrics.csv` 一致后回写进该案例的 `sample.npz`。
   - 渲染 `triptych.png`：1800×600 白底三面板（`Input (2048)`、`Prediction (16384)`、`GT (16384)`），仅绘制 `input_valid_mask == True` 的输入点并标明有效点数；统一视角 `elevation=30°`、`azimuth=45°`，三面板共用合并坐标极值外扩 5% 的等比例坐标轴，统一蓝色散点；标题包含完整身份与 `CD-L1(raw)`（科学计数法）、`F-score@0.01`。
   - 渲染 `error.png`：1200×600 白底双面板（`Prediction → GT` 与 `GT → Prediction`），复用同一样本视角与坐标范围，共享 `viridis` 色图与 `[0, 0.05]` 范围，标注阈值 `0.01`、未命中点数及原始未平方/未缩放说明。
   - 提供命令行独立运行的离线出图与案例筛选脚本（训练与验证过程中不触发出图），在最终测试/评估结束后一次性完成案例筛选、局部误差回写、两类出图及回填 `triptych_path`/`error_image_path` 到 `sample_metrics.csv` 与 `cases.csv`。

---

## 六、同学 B 待办清单

### 负责文件范围
- 修改：[datasets/PCNDataset.py](datasets/PCNDataset.py)、[datasets/data_transforms.py](datasets/data_transforms.py)、[utils/metrics.py](utils/metrics.py)、[tools/runner.py](tools/runner.py)（仅 `validate()`、`test_net()`、`test()` 段）、[tools/inference.py](tools/inference.py)
- 新增：评估导出模块（建议 `utils/eval_artifacts.py`）

### 具体待办
1. **数据采样一致性修复与元数据透传（`view_id`、`input_sample_indices`、`input_valid_mask`）**
   - `train` 保留随机采样；将 `val` 与 `test` 改为**确定性采样**（基于固定种子与样本身份 `(taxonomy_id, model_id, view_id)` 派生局部 RNG 抽点，超 2,048 点从全部点抽样，不足 2,048 点补零），保证同一权重多次评估、不同模型对比时输入点云完全可复现。
   - 改造 `RandomSamplePoints` 与 `PCN` / `PCNv2` 数据集（保持对其他数据集与训练接口兼容），记录每个样本的 `view_id`（两位补零字符串）、`input_sample_indices`（`(2048,)` int64，补零位置填 `-1`）和 `input_valid_mask`（`(2048,)` bool，与 `input_sample_indices >= 0` 一致）。
   - 确保不以坐标值判断真实零点。
2. **指标计算重构与缺陷修复（`utils/metrics.py`、`metric_conventions.json`）**
   - 移除 Chamfer 评估中按三维坐标和是否为零过滤有效点的逻辑，保留预测与 GT 全部点（含真实原点）。
   - 统一双向最近邻欧氏距离计算流程：一次计算同时产出未缩放 `cd_l1_raw`、`cd_l2_raw`、`precision`、`recall`、`fscore`（阈值严格 `< 0.01`，范围 `0～1`）。
   - 修复验证阶段未计算 EMD 的处理：不在 `validate()` 中向 TensorBoard 写入 `Metric/EMDistance = 0.0` 占位曲线；CSV 中未计算 EMD 留空不写 `0`。
   - 导出 `artifacts/metric_conventions.json`，如实记录实际坐标归一化与有效点/EMD 约定。
3. **逐样本指标表与汇总表导出（`sample_metrics.csv`、`metric_summary.csv`）**
   - 将 `validate()` 中写死的日志文案 `Test[%d/%d]` 改为 `Val[%d/%d]`、`TEST RESULTS` 改为 `VAL RESULTS`（`test()` 中保持 `Test` / `TEST RESULTS` 不变）。
   - 在 `validate()` 与 `test()` 每次执行时导出全量 `artifacts/<split>/epoch_<epoch:03d>/sample_metrics.csv`（含 `input_count`、`prediction_count`、`gt_count`、`checkpoint_path`、`pointcloud_path` 等全部约定字段）。
   - 基于同次逐样本结果计算并导出 `metric_summary.csv`，明确区分 `category`（单类均值）、`category_mean`（先类别平均再平均）与 `sample_mean`（全样本直接平均）；各项指标独立取平均，不用平均后的 precision/recall 重算 fscore。
4. **最终测试全量点云保存与验证按需保存（`sample.npz`）**
   - `test()` 执行时保存全部测试样本的 `sample.npz`（压缩 NPZ，禁止对象数组或 pickle），仅保存 6 个必填数组：`input`、`coarse`、`prediction`、`gt`、`input_sample_indices`、`input_valid_mask`，且与当次指标计算严格使用同一份张量数据（不保存局部误差数组，由同学 A 仅对入选案例离线计算回写）。
   - `validate()` 默认不保存 `sample.npz`（对应 `sample_metrics.csv` 的 `pointcloud_path` 留空），仅在 `getattr(args, 'save_val_pc', False)` 为 `True` 时保存当次全部验证样本的 `sample.npz`。
5. **独立推理预处理统一与格式对齐（`tools/inference.py`）**
   - 替换原有的 `UpSamplePoints`（修复超 2,048 点仅截断前 2,048 点以及不足 2,048 点重复补点的不一致问题），复用与 `val`/`test` 相同的采样与补零逻辑（支持确定性种子）。
   - 接入统一 `sample.npz` 保存格式，保存 `input`、`coarse`、`prediction`、`input_sample_indices`、`input_valid_mask`，未提供 GT 时省略 `gt` 不虚构真值。

---

## 七、并行开发与联调验收流程

### 1. 并行开发期（各自独立验收）
- **同学 A 自测**：
  - 跑 2 个 epoch 的短训练（设 `--save_freq 1` 与断点续训），检查 `full.log`、`run.json`、`model_config.json`、`ckpt-epoch-000.pth`/`001.pth`、`training_history.csv`（含续训不重复行）及 TensorBoard `Loss/Batch/Total`/`Loss/Epoch/Total`/`LR/Epoch` 曲线。
  - 用脚本生成 12 条模拟 `sample_metrics.csv` 与仅含 6 个必填数组的 `sample.npz`，验证 `cases.csv`（含同分与样本不足边界）、入选案例 6 个局部误差数组的离线计算与 NPZ 回写、以及 `triptych.png`/`error.png` 的尺寸、标注与路径回填。
- **同学 B 自测**：
  - 构造含原点 `(0, 0, 0)` 的测试点云，验证不再误删有效原点，且 `cd_l1_raw`、`cd_l2_raw`、`precision`、`recall`、`fscore` 数值与手工计算一致；连续两次运行 `val`/`test` 验证同一权重同一样本的 `input_sample_indices` 与指标完全一致。
  - 在小批量验证与测试下检查 `sample.npz` 各数组 shape/dtype、`input_valid_mask == (input_sample_indices >= 0)`、`sample_metrics.csv`、`metric_summary.csv`（三类汇总齐全、未算 EMD 为空）、验证 TB 无 `Metric/EMDistance` 占位曲线，以及 `tools/inference.py` 使用超 2,048 点与不足 2,048 点输入均能正确抽样/补零并导出无 `gt` 的合法 NPZ。

### 2. 合并联调验收（共同完成）
1. 执行一次完整短跑烟雾测试（训练 2 epoch + 验证 + `--test` 测试），并在 `--test` 完成后运行 `tools/render_artifacts.py`：
   - 核对 `artifacts/` 目录树与 [dev/templates/README.md](dev/templates/README.md) 完全一致；
   - 随机抽检 3 个样本，读取其 `sample.npz` 重算 CD-L1 与 F-score@0.01，与 `sample_metrics.csv` 及 `triptych.png` 标题数值完全一致；
   - 检查 `cases.csv` 中每条记录的 `checkpoint_path`、`pointcloud_path`、`triptych_path`、`error_image_path` 均可直接打开且对应同一轮评估。

---

## 八、后续注意事项

1. **`cases.csv` 人工分析归属**：最终提交前 `cases.csv` 中 `analysis` 栏的人工现象分析建议两人按成功/失败案例平分撰写并互相复核。

---

## 九、运行完成后的标准文件树示例

以下以使用 `cfgs/PCN_models/PCN.yaml`、`--exp_name pcn_exp01`、`--save_freq 50`、`max_epoch=150`、最优权重为第 `112` 轮为例，展示完整运行三步命令后的实际目录树（方括号标注生成责任方）：

```bash
# 1. 训练
python main.py --config cfgs/PCN_models/PCN.yaml --exp_name pcn_exp01 --save_freq 50
# 2. 最终测试
python main.py --test --config cfgs/PCN_models/PCN.yaml --exp_name pcn_exp01 --ckpts experiments/PCN/PCN_models/pcn_exp01/ckpt-best.pth
# 3. 离线案例筛选、局部误差回写与出图
python tools/render_artifacts.py --artifacts_dir experiments/PCN/PCN_models/test_pcn_exp01/artifacts --split test --epoch 112
```

```txt
experiments/
└── PCN/
    └── PCN_models/
        ├── TFBoard/
        │   ├── pcn_exp01/                                 # 训练期 TensorBoard 日志
        │   │   ├── train/                                 # [官方已有+同学A] 含 Sparse/Dense/Total Loss 与 LR/Epoch
        │   │   └── val/                                   # [同学A改名+同学B去占位] 存验证曲线，无 EMDistance 占位 0.0
        │   └── test_pcn_exp01/                            # [官方已有] --test 模式自动创建的空目录（不写曲线）
        │
        ├── pcn_exp01/                                     # 第一步：训练实验目录
        │   ├── config.yaml                                # [官方已有] 原样复制的启动 YAML
        │   ├── <YYYYMMDD_HHMMSS>.log                      # [官方已有] logger 日志
        │   ├── full.log                                   # [同学A] 完整终端 stdout/stderr 输出
        │   ├── ckpt-best.pth                              # [官方已有] 验证集最优权重（覆盖更新）
        │   ├── ckpt-last.pth                              # [官方已有] 最新一轮权重（覆盖更新）
        │   ├── ckpt-epoch-049.pth                         # [同学A] --save_freq 50 触发的定期归档权重
        │   ├── ckpt-epoch-099.pth                         # [同学A] --save_freq 50 触发的定期归档权重
        │   ├── ckpt-epoch-149.pth                         # [官方已有+同学A] 定期归档/最后两轮权重
        │   ├── ckpt-epoch-150.pth                         # [官方已有] 最后两轮权重
        │   └── artifacts/
        │       ├── run.json                               # [同学A] 独立完整配置与保存策略
        │       ├── model_config.json                      # [同学A] 模型生效配置与权重登记表
        │       ├── metric_conventions.json                # [同学B] 指标口径定义
        │       ├── training_history.csv                   # [同学A] 每 epoch 训练损失与学习率表
        │       ├── source_snapshot/                       # [同学A] 仅当 working_tree_dirty=true 时生成
        │       └── val/                                   # [同学B] 训练期验证结果（按 val_freq）
        │           ├── epoch_000/
        │           │   ├── sample_metrics.csv             # 800 条验证样本指标（pointcloud_path 默认留空）
        │           │   └── metric_summary.csv             # 单类、category_mean、sample_mean 汇总
        │           ├── ...
        │           └── epoch_150/
        │               ├── sample_metrics.csv
        │               ├── metric_summary.csv
        │               └── samples/                       # 仅传入 --save_val_pc 时才会生成
        │
        └── test_pcn_exp01/                                # 第二步：最终测试实验目录（--test 自动加 test_ 前缀）
            ├── config.yaml                                # [官方已有]
            ├── <YYYYMMDD_HHMMSS>.log                      # [官方已有]
            ├── full.log                                   # [同学A]
            └── artifacts/
                ├── run.json                               # [同学A]
                ├── model_config.json                      # [同学A]
                ├── metric_conventions.json                # [同学B]
                ├── checkpoints/
                │   └── epoch_112.pth                      # [同学B] 本次测试所用权重的固定归档副本
                └── test/
                    └── epoch_112/                         # epoch 从 --ckpts 读取
                        ├── sample_metrics.csv             # [同学B写入，同学A回填入选案例图片路径] 1200 条测试指标
                        ├── metric_summary.csv             # [同学B] 8 类 + category_mean + sample_mean 汇总
                        ├── cases.csv                      # [同学A] 5 个成功 + 5 个失败案例清单（含人工分析列）
                        └── samples/
                            └── 02691156/                  # 按 taxonomy_id 分目录（共 8 类）
                                ├── <入选案例model_id>__view_00/
                                │   ├── sample.npz         # [同学B写6个必填数组，同学A回写6个局部误差数组]
                                │   ├── triptych.png       # [同学A] 1800x600 输入-预测-GT 三联图
                                │   └── error.png          # [同学A] 1200x600 双向局部误差图
                                └── <非入选样本model_id>__view_00/
                                    └── sample.npz         # [同学B] 仅含 6 个必填数组（无图片）
```
