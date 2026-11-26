# 同学B工作报告：评估指标与输出产物

> 对应 `dev/PCN前五项分工计划.md` 中"同学B负责"的第 2~5 项：采样与真实有效点、指标口径、
> 指标/点云落盘、推理对齐。全部改动位于 `PoinTr/`，并在本机（无 GPU、无 CUDA 扩展、
> 无真实 PCN 数据）用合成数据做了 CPU 冒烟与产物校验。

## 1. 结论

五项全部完成，产物与 `templates/README.md` / `sample_arrays.md` 对齐：

| 项目 | 状态 | 位置 |
| --- | --- | --- |
| 1. 采样元数据（view_id / indices / mask） | ✅ | `PoinTr/datasets/data_transforms.py:56`、`PoinTr/datasets/PCNDataset.py:114` |
| 2. 指标重构（去 ignore_zeros、一次双向最近邻） | ✅ | `PoinTr/utils/metrics.py:101` |
| 3. 逐样本/汇总 CSV + NPZ 落盘 | ✅ | `PoinTr/utils/eval_artifacts.py`、`PoinTr/tools/runner.py:307` |
| 4. test/validate 改造（日志文案、TB 去 EMD 占位、checkpoint 归档） | ✅ | `PoinTr/tools/runner.py:307`、`:465`、`:498` |
| 5. 推理对齐（复用确定性采样、5 数组 NPZ） | ✅ | `PoinTr/tools/inference.py:59` |

验证结果：单元测试 **82 项断言全过**；2 epoch CPU 冒烟训练 + 验证 + 测试通过；
离线出图生成 10 个案例（5 success + 5 failure）；产物校验脚本 **398 项全过**；
两次独立 test 运行的 CSV 逐字节相同、`input_sample_indices` 与 `input` 完全一致；
推理对 3000 点（抽样）与 500 点（补零 + 原点）均正确且可复现。

## 2. 五个文件的改动要点

### 2.1 `datasets/data_transforms.py`：确定性采样与元数据

- 新增 `derive_sample_seed(seed, taxonomy_id, model_id, view_id)`（`:56`）：
  `sha256("seed|taxonomy|model|view")` 前 8 字节转 int。用 sha256 而非内置 `hash()`，
  因为后者受 `PYTHONHASHSEED` 加盐、跨进程不可复现。
- `RandomSamplePoints`（`:67`）保留原 `__call__` 行为（其他数据集/训练接口不变），
  新增 `sample(ptcloud, rng=None)`（`:75`）返回 `(sampled, indices, valid_mask)`：
  - `n > 2048`：`rng.permutation(n)[:2048]`，无放回；
  - `n <= 2048` 且传入确定性 rng：保留原始顺序（`arange(n)`），尾部补零——不 shuffle 是为了
    "输入顺序可复现 + 与样本索引一一对应"；
  - `indices` 为 int64 全长 2048、补零位 `-1`；`valid_mask = indices >= 0`；
  - 补零行的坐标写 0，但**有效性只由 mask 判定**，不再用"坐标和是否为 0"推断。

### 2.2 `datasets/PCNDataset.py`：PCN/PCNv2 统一走 `PCNBase`

- 两个类合并为一个基类 `PCNBase`（`:21`），`PCN`/`PCNv2` 仅保留注册名，避免两套逻辑漂移。
- `__init__` 读取 `config.seed`（主程序 `inject_eval_seeds` 已写入 val/test 的 others），
  `deterministic = subset != 'train'`；采样从 `Compose` 移出，`_get_transforms` 只保留
  镜像增强（仅 train）+ `ToTensor`。
- `_prepare_sample`（`:114`）：train 仍随机选 view（`view_id = '%02d'`），val/test 固定 view 00；
  读取 partial/gt（保留原始坐标，PCN 文件已是包围盒中心 + 单位对角线，加载不再中心化/缩放）；
  采样后写 `meta = {view_id, input_sample_indices, input_valid_mask}`。
- `__getitem__`（`:142`）仍返回 `(taxonomy_id, model_id, (partial, gt, meta))`，
  `run_net` 只取 `data[0]/data[1]`，其他数据集不受影响。

### 2.3 `utils/metrics.py`：纯 torch、口径统一

- 删除 `open3d` 与 `extensions.chamfer_dist` 的评估依赖，改为分块 `torch.cdist`
  （`DISTANCE_CHUNK_SIZE = 1024`，避免 16384² 的 1 GB 中间矩阵）。
- `nearest_neighbors`（`:62`）一次返回双向最近邻距离 + argmin 索引；
  `compute_sample_metrics`（`:101`）由同一份距离同时产出
  `cd_l1_raw / cd_l2_raw / precision / recall / fscore`，阈值严格 `< 0.01`，
  `p + r == 0` 时 fscore 为 0；预测与 GT 的全部点都参与，不再按坐标和过滤，真实原点保留。
- `Metrics` 类接口保持不变（`ITEMS/names/get/state_dict/better_than`），
  `get()` 仍返回 `[fscore, cdl1*1000, cdl2*1000, emd*1000 或 0]`，
  所以 `run_net` 的 best 模型比较、`--val_freq` 流程无需改。EMD 只在 `require_emd=True`
  时惰性 import `extensions.emd`，缺失时抛 `RuntimeError`（test 分支捕获后留空）。

### 2.4 `utils/eval_artifacts.py`（新增）：CSV / NPZ / 约定文件

- 固定表头：`SAMPLE_METRICS_FIELDS`（19 列）、`METRIC_SUMMARY_FIELDS`（13 列），
  字段顺序与 `templates/README.md` 完全一致。
- `ensure_metric_conventions`（`:88`）：首次写 `metric_conventions.json`，之后不覆盖；
  如实记录欧氏距离、阈值 0.01 且严格 `<`、CD 公式、×1000 仅用于旧接口、
  "PCN 已预归一化、loader 不再处理"、indices/mask 语义。
- `write_sample_metrics_csv`（`:156`）：空值写空字符串（EMD 未算、val 未存点云时
  `pointcloud_path` 为空），浮点用 `repr`（保留 float64 精度，离线校验 1e-4 容差内一致）。
- `summarize_epoch`（`:169`）：同时产出 `category`（每个 taxonomy 一行，`category_count=1`）、
  `category_mean`（先类内平均再平均）、`sample_mean`（全样本平均）；每个指标独立平均，
  绝不用平均后的 p/r 重算 fscore；任一样本 EMD 缺失则整体 EMD 列留空。
- `save_sample_npz`（`:240`）：6 个必填数组、`np.savez_compressed`、先写 `.tmp.npz`
  再 `os.replace` 原子替换；返回相对 `artifacts/` 的 `/` 路径。

### 2.5 `tools/runner.py`：validate / test_net / test

- `validate`（`:307`）：日志改 `Val[i/n]`、`VAL RESULTS`；逐样本用 `compute_sample_metrics`
  得到原始指标，legacy 指标由同一结果换算；rank0 导出 `val/epoch_XXX/sample_metrics.csv`
  与 `metric_summary.csv`；默认不存点云（`pointcloud_path` 空），仅 `--save_val_pc`
  时存 6 数组 NPZ；TB 只写 `Loss/*` 与 `Metric/*`（跳过 `EMDistance`），不再写 0 占位。
- `test_net`（`:465`）：先 `torch.load` 读 `epoch`（缺失或 <0 按 0），rank0 用
  `ModelConfigRegistry.archive_checkpoint` 复制到 `artifacts/checkpoints/epoch_XXX.pth`，
  再把相对路径传给 `test()`；`builder.load_model` 的接口未改。
- `test`（`:498`）：全部样本存 NPZ（PCN 分支），CSV 的 `checkpoint_path` 为
  `checkpoints/epoch_XXX.pth`；EMD 依次尝试，环境缺失时只警告一次并留空；
  日志仍是 `Test[i/n]` / `TEST RESULTS`；ShapeNet/KITTI 旧分支保留并按新指标改造。

### 2.6 `tools/inference.py`：与 val/test 同一套采样

- 新增 `--seed`；`_sample_input`（`:59`）复用 `RandomSamplePoints(deterministic=True)`
  与 `derive_sample_seed`，先采样再归一化（ShapeNet 分支的 center/scale 由全量原始点云计算，
  补零行清零），因此 `input[i] = (loaded[indices[i]] - center) / scale` 严格成立。
- 保存 `fine.npy` 与 `sample.npz`（`input/coarse/prediction/input_sample_indices/input_valid_mask`，
  **无 gt 不虚构**）；同时修正了两个小问题：CPU 环境下 `--device cuda:0` 自动回退，
  以及 `--pc` 绝对路径时输出目录被拼到输入目录的问题。

## 3. 验证记录（本机 CPU）

环境：Windows + Python 3.13.12、torch 2.15.0+cpu、numpy 2.5.5、open3d 0.20.0；CUDA 扩展
（chamfer/emd/gridding/cubic）未编译，用 `dev/testsupport/stubs/` 提供 import 占位，
PCN 冒烟用纯 torch Chamfer 替身反传。完整命令见 `dev/testsupport/README.md`。

1. **单元测试**（`python ..\dev\testsupport\unit_tests.py`）：
   `ALL UNIT TESTS PASSED (82 checks)`。覆盖确定性采样、补零/原点、严格阈值、
   fscore 边界、与 numpy 暴力实现一致、CSV/NPZ 格式、summary 三种 aggregation、
   validate 导出与 TB 无 EMD。
2. **CPU 冒烟**：`run_smoke.py train` 跑 epoch 0/1/2（合成 16 类样本，num_pred=2048），
   每个 epoch 都导出 `val/epoch_00X/{sample_metrics,metric_summary}.csv` 且 EMD 列为空；
   `run_smoke.py test` 读取 `ckpt-last.pth`（epoch 2），导出 16 行测试指标，全部带
   `checkpoints/epoch_002.pth` 与 NPZ 路径。
3. **离线出图**：`tools/render_artifacts.py` 成功选取 5 success + 5 failure，
   回填 `triptych.png`/`error.png` 路径并写 `cases.csv`；未入选样本保持空路径。
4. **产物校验**（`check_artifacts.py`）：test 分割 `398 passed, 0 failed`，val 分割
   `60 passed, 0 failed`；含"重新读原始 .pcd、按 indices 复原输入、从 NPZ 重算 5 指标
   与 CSV 对齐（1e-4）"。
5. **可复现性**：连续两次 `run_smoke.py test` 的 `sample_metrics.csv` /
   `metric_summary.csv` 用 `Compare-Object` 无差异；`input_sample_indices` 与 `input`
   逐元素相同。
6. **推理**：`smoke_inference.py` 对 3000 点与 500 点云各跑两次，5 数组 NPZ 合法、
   `input == raw[indices]`、补零正确、索引唯一、两次运行完全一致。

## 4. 已知限制 / 后续

- **EMD 未实测**：本机无 `extensions.emd`，`emd_raw` 走"留空 + 警告"分支；有 GPU 的环境
  首次 `--test` 会真正计算，CSV 才写 EMD。
- **真实规模未跑**：没有 PCN 数据与 GPU，冒烟用 `num_pred=2048`、合成点云；真实
  `num_pred=16384` 的显存/耗时需在 GPU 机器上确认（指标分块已在 16384×2048 规模验证过，
  NPZ 形状按 num_pred 自适应）。
- **val 默认不产 `cases.csv`**：案例与图片依赖离线 `render_artifacts.py`，而该脚本当前对
  test 分割执行；val 只有在 `--save_val_pc` 且额外执行出图后才有 cases。
- **未端到端覆盖的分支**：`PCNv2`（仅单测数据集构造）、ShapeNet/KITTI 的 test 分支。
- **未提交**：所有改动仍在工作树（`git status` 可见 7 个修改 + 2 个新文件 + 测试脚手架），
  未创建 commit；`PoinTr/requirements.txt` 的 `open3d==0.9` 改为 `open3d` 是本机 Python 3.13
  装不上旧版所致，属环境修正。

## 5. 改动清单

修改：
`PoinTr/datasets/PCNDataset.py`、`PoinTr/datasets/data_transforms.py`、
`PoinTr/utils/metrics.py`、`PoinTr/tools/runner.py`、`PoinTr/tools/inference.py`、
`PoinTr/requirements.txt`（open3d 版本）、`.gitignore`（忽略测试脚手架与合成数据）。

新增：
`PoinTr/utils/eval_artifacts.py`；
`dev/pcn_smoke/PCN_smoke_cpu.yaml`；
`dev/testsupport/{README.md,make_smoke_data.py,run_smoke.py,unit_tests.py,smoke_inference.py,check_artifacts.py,stubs/}`。
