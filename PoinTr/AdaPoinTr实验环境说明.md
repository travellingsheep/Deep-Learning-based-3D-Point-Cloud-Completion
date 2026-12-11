# AdaPoinTr 实验环境与运行说明

本文档说明如何在**真实的 GPU 机器**和**无 GPU 的 CPU 冒烟环境**中训练/测试第四个 baseline
**AdaPoinTr**（作业九的对照模型）。AdaPoinTr 的源码来自上游 PoinTr 仓库（`PoinTr/UPSTREAM.txt`
记录 commit `4603257`），我们**没有修改任何模型/训练源码**，只新增了配置、启动脚本与测试脚手架，
因此其结果与官方论文实现一一对应。

## 1. 模型要点（写报告时可直接引用）

- **自适应查询（adaptive query）**：PoinTr 固定用 224 个 query 一次预测 16384 点；AdaPoinTr 先
  估计每个样本“缺多少”，把 query 动态分配到真正缺失的区域，再让 query 数量随缺失程度变化。
  具体地：把输入点云（经 FPS 采样的点）与 query 集合互相比较，取距离 query 最远的 M 个点作为
  “缺失区域”，将该区域的 query 搬过去，并按估计的缺失比例补充新 query（几何感知的
  query deficiency 估计）。
- **去噪分支（denoising）**：训练时对部分 query 加噪声并让网络预测其真实位置，作为辅助任务，
  提高对输入噪声与不完整观测的鲁棒性。
- **损失**：`get_loss` 同时返回 denoise 损失与重建损失；denoise 目标由 GT 上 factor 近邻插值得到，
  损失为 Chamfer-L1（`denoised_fine` vs 插值目标，系数 0.5）+ 重建（`pred_coarse`、`pred_fine` 各一项）。
- **训练配方**（`cfgs/PCN_models/AdaPoinTr.yaml`，与上游完全一致）：AdamW `lr=1e-4`,
  `weight_decay=5e-4`；LambdaLR 每 21 epoch ×0.9（最低 0.02）；`total_bs=16`；600 epoch；
  `consider_metric=CDL1`（按百分比点云 CD-L1 选最优模型）。

## 2. 工作目录与环境（GPU 机器）

```bash
cd <repo>/PoinTr

# 1) Python 依赖
python -m pip install -r requirements.txt        # 需要 timm / easydict / open3d / einops 等

# 2) 编译仓库自带的 CUDA 扩展（chamfer / gridding / cubic sampling / gridding loss）
bash install.sh
# 若 chamfer 编译失败，见上游 README 的 Issue #6 说明

# 3) AdaPoinTr 额外需要 pointnet2_ops（FPS / grouping / three_nn，编译在 CUDA 上）
python -m pip install "git+https://github.com/erikwijmans/Pointnet2_PyTorch.git#egg=pointnet2_ops&subdirectory=pointnet2_ops_lib"
```

- `extensions/emd` 可选，只在需要 EMD 指标时安装；未安装时 EMD 记 0 并打印
  `EMD is unavailable, emd_raw will stay empty`，日志与 CSV 保留空列。
- `decoder_type` 只有 `fc` 是安全的；上游 `fold` 分支的 `Fold.__init__` 里写死了
  `torch.cat(...).cuda()`（`PoinTr/models/AdaPoinTr.py:702`），在纯 CPU 机器上会直接失败。
- `tools/runner.py` 里 `nn.DataParallel(base_model).cuda()` 是无条件的，因此**官方入口
  `main.py` 只能在有 CUDA 的机器上运行**；CPU 冒烟请用 `dev/testsupport/run_adapointr_smoke.py`。

## 3. 数据

复用仓库的 PCN 数据集配置 `cfgs/dataset_configs/PCN.yaml`（无需新增配置文件）：

- `CATEGORY_FILE_PATH: data/PCN/PCN.json`，`N_POINTS: 16384`，`N_RENDERINGS: 8`；
- `PARTIAL_POINTS_PATH / COMPLETE_POINTS_PATH` 指向本地 ShapeNetCompletion（当前是
  `G:/fudan/ShapeNetCompletion/...`，换机器时只改这两个路径）；
- 硬约束：`PoinTr/datasets/PCNDataset.py` 里断言 `gt.shape[0] == self.npoints`，即 **complete
  点云必须恰好 16384 点**（不做截断），partial 点数可变（不足 2048 补零）。
- 划分沿用 PCN：train 28,974 样本、val 800、test 1,200；train 每样本 8 个视角，val/test 1 个。

## 4. 训练

本轮固定要求：**所有训练和续训命令显式使用 `--save_freq 1`，每个 epoch 保存一份独立的 `ckpt-epoch-XXX.pth`**，同时保留 best / last checkpoint。

单卡（例：一张 24 GB 显卡，`total_bs=16`，即每步 16×16384 点）：

```bash
CUDA_VISIBLE_DEVICES=0 python main.py \
  --config cfgs/PCN_models/AdaPoinTr.yaml \
  --exp_name adapointr_pcn --num_workers 8 --seed 0 --save_freq 1
```

多卡（`total_bs` 会按 `world_size` 均分，见 `main.py:50-53`；保持 16 或相应调大）：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python -m torch.distributed.launch \
  --nproc_per_node=4 --master_port 12345 main.py \
  --launcher pytorch --sync_bn \
  --config cfgs/PCN_models/AdaPoinTr.yaml \
  --exp_name adapointr_pcn_4gpu --num_workers 8 --seed 0 --save_freq 1
```

要点：

- 显存不足时把配置里的 `total_bs` 调小（同时按比例降 `lr`，例如 `total_bs: 8` 配 `lr: 5e-5`），
  或减小 `dataset.train.others.bs`。**同一组实验必须保持 `total_bs` 一致**，否则和 PCN/PoinTr 不可比。
- 规模参考：train 28,974 样本 / `total_bs=16` ≈ **1,811 iter/epoch**，600 epoch ≈ 108.7 万次迭代；
  官方在 8×V100 上训练，单卡可行但需要数天，建议 ≥2 卡并先用 `max_epoch: 5` 冒烟确认 loss 下降。
- 从头训练使用新的实验名，避免混合旧产物；只有显式指定 `--resume` 才恢复训练轮次和优化器状态。

## 5. 断点续训与测试

```bash
# 恢复同名实验的 ckpt-last.pth，继续训练轮次和优化器状态
CUDA_VISIBLE_DEVICES=0 python main.py --config cfgs/PCN_models/AdaPoinTr.yaml --exp_name adapointr_pcn \
  --resume --seed 0 --save_freq 1

# 测试：--test 时 exp_name 自动加 test_ 前缀，--ckpts 指定权重，结果写 artifacts/ 下的 CSV/NPZ
CUDA_VISIBLE_DEVICES=0 python main.py --config cfgs/PCN_models/AdaPoinTr.yaml --exp_name adapointr_pcn \
  --test --ckpts experiments/AdaPoinTr/PCN_models/adapointr_pcn/ckpt-best.pth --seed 0
```

- 实验目录规则（`PoinTr/utils/parser.py:77-83`）：
  `experiments/<配置文件名>/<配置父目录>/<exp_name>`，例如
  `experiments/AdaPoinTr/PCN_models/adapointr_pcn/`；测试目录为
  `experiments/AdaPoinTr/PCN_models/test_adapointr_pcn/`。
- 产物：`ckpt-best.pth`（按 CDL1 选出的最优）、`ckpt-last.pth`、`ckpt-epoch-XXX.pth`（`--save_freq`）、
  `full.log`；`artifacts/` 根下有 `metric_conventions.json`、`model_config.json`、`run.json`、
  `training_history.csv`、`source_snapshot/git_diff.patch`，逐样本结果在
  `artifacts/<split>/epoch_<epoch:03d>/`（`sample_metrics.csv`、`metric_summary.csv`、
  `samples/<taxonomy_id>/<model_id>__view_<view_id>/sample.npz`）。
- 指标口径与已有 baseline 共用 `utils/metrics.py`：CD-L1 ×1000、
  CD-L2 ×1000、F-Score@0.01、EMD；聚合用逐样本均值。

validation 不计算 EMD；最终 `--test` 默认尝试计算 EMD（`eps=0.005`、100 次迭代），无需额外开关。
若计算抛出 `RuntimeError`，会继续测试其他指标，CSV 的 `emd_raw` 留空；完整指标对比前须确认该列全部有值。
CD-L1/CD-L2 对预测和 GT 保留 `x+y+z != 0` 的点，F-score 和 EMD 使用完整点集。

测试正常完成后保存全量测试点云 NPZ（PCN test 为 1,200 个样本），PNG 另行离线生成。
例如实际测试的 checkpoint 为 epoch 600：

```bash
python tools/render_artifacts.py --artifacts_dir experiments/AdaPoinTr/PCN_models/test_adapointr_pcn/artifacts --split test --epoch 600
```

`600` 须替换为测试日志实际加载的 epoch。默认选 CD-L1 最好、最差各 5 例，生成三联图与误差图，
保存在该轮目录的 `images/` 下；此步骤读取已保存点云，无需重新推理。

## 6. 代码与配置改动（相对上游）

| 文件 | 状态 | 说明 |
| --- | --- | --- |
| `PoinTr/models/AdaPoinTr.py` 等全部源码 | 未改 | 与上游一致，直接作为 baseline |
| `PoinTr/cfgs/PCN_models/AdaPoinTr.yaml` | 未改 | 官方配方（512 queries、384 维、16×16384） |
| `dev/adapointr_smoke/AdaPoinTr_smoke_cpu.yaml` | 新增 | CPU 冒烟用的小配置（2048 点、32 queries、128 维、1 epoch） |
| `dev/testsupport/run_adapointr_smoke.py` | 新增 | CPU 冒烟驱动（保留原生 `get_loss`） |
| `dev/testsupport/test_adapointr.py` | 新增 | 14 个单元测试（配置/前向/损失/梯度/shim） |
| `dev/testsupport/stubs/chamfer.py` | 改写 | 由 import-only 改为可微实现，backward 严格对齐 CUDA kernel 语义 |
| `dev/testsupport/stubs/pointnet2_ops/pointnet2_utils.py` | 改写 | FPS / gather / grouping / three_nn / three_interpolate 的纯 PyTorch 实现 |
| `dev/testsupport/make_smoke_data.py` | 改 | 增加 `--category_file/--output_root/--num_points`，默认行为不变 |

## 7. 验证状态

### 7.1 单元测试（通过：14/14）

```powershell
# 仓库根
$repo = "C:\...\Deep-Learning-based-3D-Point-Cloud-Completion"
$env:PYTHONPATH = "$repo;$repo\dev\_testdeps;$repo\dev\testsupport\stubs"
python dev\testsupport\test_adapointr.py
```

覆盖：官方配方（num_query 512 / num_points 16384 / center_num [512,256] / embed 384 / depth 6,8 /
heads 6 / 首块 `attn-graph`）、优化器与调度参数、数据集划分、`num_points % num_query == 0`、
小模型前向输出形状（train 返回 4 元组、eval 返回 2 元组）、`factor == decode_head.step`、
`get_loss` 与手工实现的逐项一致性、反向后 `decode_head`/`base_model` 梯度有限、
chamfer shim 的前向/反向公式、three_nn 与 three_interpolate、FPS 确定性。

### 7.2 CPU 端到端冒烟（通过）

```powershell
# 1) 仓库根：生成 1024 点的合成 GT（PCNDataset 断言 gt 点数 == N_POINTS，不能复用 PCN 的 16384 份数据）
python dev\testsupport\make_smoke_data.py --output_root dev\adapointr_smoke_data --num_points 1024

# 2) PoinTr/
$repo = "C:\...\Deep-Learning-based-3D-Point-Cloud-Completion"
$env:PYTHONPATH = "$PWD;$repo\dev\_testdeps;$repo\dev\testsupport\stubs"
python ..\dev\testsupport\run_adapointr_smoke.py train
python ..\dev\testsupport\run_adapointr_smoke.py test
```

合成数据（8 类 × 2 model、complete 1024 点、partial 96~1023 点）上跑通
train → validate → test → artifacts 全流程，产物在
`experiments/AdaPoinTr_smoke_cpu/adapointr_smoke/adapointr_smoke/`。最近一次结果（仅供流水线验证，
数值无意义）：

```
[Validation] EPOCH: 1  Metrics = ['0.0003', '130.5821', '40.1498', '0.0000']
[TEST]       Metrics = ['0.0005', '126.2583', '37.7217', '0.0000']
```

（顺序：F-Score / CD-L1 / CD-L2 / EMD，CD 类指标 ×1000 展示。）

## 8. 已知限制与差异

1. **CPU 环境不是官方实现的等价物**：shim 用纯 PyTorch 的 `cdist`/`topk`/贪心 FPS 代替 CUDA kernel，
   数值等价但慢得多；冒烟只验证形状、损失可算、可反传、可保存/加载，不代表精度。
2. **chamfer backward 语义**：`chamfer.cu` 的 `chamfer_cuda_backward` 分两次调用，`xyz1` 只接收
   `2*(x1-x2[idx1])*grad_dist1`、`xyz2` 只接收 `2*(x2-x1[idx2])*grad_dist2`，**不含交叉项**；
   shim 刻意照此实现，所以它的结果与“autograd 计算 `d1.mean()+d2.mean()`”不同，不要拿 autograd 当基准。
3. **EMD 指标缺失**：未编译 `extensions/emd` 时 EMD 恒为 0，只影响该列，不影响 CD-L1 选模。
4. **`decoder_type: fold` 不可用于 CPU**：`Fold.__init__` 里写死 `.cuda()`；官方 PCN 配置用 `fc`，
   不影响复现。
5. **验证集划分**：我们的 `dataset.val.others.subset` 用 `val`（800 样本）；上游部分配置用 `test`。
   AdaPoinTr.yaml 采用 `val`，与 PCN 对齐工作保持一致，报告的 test 指标只来自 1,200 样本的 test split。
6. **`get_loss` 的两个返回值**在 `tools/runner.py` 中按顺序记为 `loss_sparse`/`loss_dense`
   （仓库里这两个日志名是历史命名），不是真稀疏/稠密损失，解读日志时注意。

## 9. 复现清单（交报告时附）

```bash
# 0) 环境
pip install -r requirements.txt && bash install.sh
pip install "git+https://github.com/erikwijmans/Pointnet2_PyTorch.git#egg=pointnet2_ops&subdirectory=pointnet2_ops_lib"

# 1) 训练（4 卡示例，600 epoch）
python -m torch.distributed.launch --nproc_per_node=4 --master_port 12345 main.py \
  --launcher pytorch --sync_bn --config cfgs/PCN_models/AdaPoinTr.yaml \
  --exp_name adapointr_pcn_4gpu --num_workers 8 --seed 0 --save_freq 1

# 2) 测试
python main.py --config cfgs/PCN_models/AdaPoinTr.yaml --exp_name adapointr_pcn_4gpu \
  --test --ckpts experiments/AdaPoinTr/PCN_models/adapointr_pcn_4gpu/ckpt-best.pth --seed 0

# 3) 抽取指标（与 PCN/PoinTr 相同的口径）
#    逐类目 + 总体均值都在 summary CSV 里；600 替换为实际 checkpoint epoch
cat experiments/AdaPoinTr/PCN_models/test_adapointr_pcn_4gpu/artifacts/test/epoch_600/metric_summary.csv
```
