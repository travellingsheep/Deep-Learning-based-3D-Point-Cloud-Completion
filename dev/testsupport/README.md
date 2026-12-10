# 本地测试脚手架（同学B）

本目录提供在**无 GPU、无 CUDA 编译扩展、无真实 PCN 数据集**的机器上验证同学B五项改动的工具。
所有脚本只依赖：Python 3.13、torch 2.15.0+cpu、numpy、scipy、open3d、matplotlib、
easydict、h5py、transforms3d、tensorboardX、timm（后几项可用 `dev/_testdeps` 提供）。

`dev/_testdeps/`、`dev/_tmp/`、`dev/pcn_smoke_data/`、`dev/adapointr_smoke_data/` 已在仓库根
`.gitignore` 中忽略。

## 0. 环境

依赖安装（工作区内，避免污染全局环境）：

```powershell
# 仓库根
python -m pip install --target dev\_testdeps torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install --target dev\_testdeps numpy h5py easydict transforms3d tensorboardX timm
```

沙箱环境下 pip 创建临时目录可能因 ACL 失败，可用 `dev/_tmp/pyshim/sitecustomize.py`
（把 `os.mkdir` 的 mode 放宽为 0o777）并把该目录放到 `PYTHONPATH` 最前面。

下面的命令统一以 `PoinTr/` 为工作目录，并设置：

```powershell
$repo = 'C:\...\Deep-Learning-based-3D-Point-Cloud-Completion'
$env:PYTHONPATH = "$PWD;$repo\dev\_testdeps;$repo\dev\testsupport\stubs"
```

`stubs/` 中的 `chamfer.py`、`gridding.py`、`gridding_distance.py`、`cubic_feature_sampling.py`、
`pointnet2_ops/` 让 `models/__init__.py` 能在没有 CUDA 扩展时 import。其中 `chamfer.py` 与
`pointnet2_ops/pointnet2_utils.py` 已实现为纯 PyTorch 的可微版本，供 AdaPoinTr 冒烟使用（见第 6 节）；
`gridding*`、`cubic_feature_sampling` 仍只是 import 占位，PCN 冒烟不使用它们。
`run_smoke.py` / `smoke_inference.py` 还会把 `Tensor.cuda`/`Module.cuda` 打成恒等，
以绕过 `models/PCN.py:46` 写死的 `.cuda()`。

## 1. 生成合成 PCN 数据

```powershell
# 仓库根
python dev\testsupport\make_smoke_data.py
```

生成 `dev/pcn_smoke_data/{train,val,test}/`：8 类 × 2 model；GT 16384 点；partial 283~2047 点
（全部 < 2048，覆盖补零分支）；每类第一个模型的 partial[0] 是真实原点 `(0,0,0)`。
输入采样保留真实原点；评估 CD 按官方坐标和规则过滤，F-score 使用完整点集。
train 每个 model 有 8 个 view，val/test 各 1 个。

## 2. 单元测试（采样 / 指标 / CSV+NPZ / 确定性 / validate 导出）

```powershell
# PoinTr/
python ..\dev\testsupport\unit_tests.py
```

覆盖：确定性采样与补零、`derive_sample_seed` 稳定、CD 过滤与 F-score 保留原点、严格 `<0.01`、
`p+r==0`、与 numpy 暴力实现一致、`Metrics.get` 的 ×1000 口径、CSV 表头/空 EMD、
三种 aggregation、NPZ 六数组与 dtype、两实例同样本完全一致、validate 导出与 TB 无 EMD 占位。

项目根目录执行 `python dev/testsupport/test_cd_filter.py`，检查在线/离线 CD、官方 CUDA 扩展对照、
重算只修改两个 CD、NPZ 不变、逐 epoch 指标约定，以及重新选图后旧图片引用的清理。

## 3. CPU 冒烟：训练 + 验证 + 测试

```powershell
# PoinTr/
python ..\dev\testsupport\run_smoke.py train    # 3 个 epoch（max_epoch=2 含首尾）
python ..\dev\testsupport\run_smoke.py test     # 读取 ckpt-last.pth，epoch 从文件读取
```

使用 `dev/pcn_smoke/PCN_smoke_cpu.yaml`：`num_pred=2048`（真实配置 16384）、2 epoch、
数据路径 `../dev/pcn_smoke_data/...`。产物在
`experiments/PCN_smoke_cpu/pcn_smoke/{smoke,test_smoke}/artifacts/`。

## 4. 离线出图与产物校验

```powershell
# PoinTr/
python tools\render_artifacts.py --artifacts_dir experiments\PCN_smoke_cpu\pcn_smoke\test_smoke\artifacts --split test --epoch 2
python ..\dev\testsupport\check_artifacts.py --artifacts_dir experiments\PCN_smoke_cpu\pcn_smoke\test_smoke\artifacts --split test --epoch 2
# 验证集没有 --save_val_pc 时不写 npz：
python ..\dev\testsupport\check_artifacts.py --artifacts_dir experiments\PCN_smoke_cpu\pcn_smoke\smoke\artifacts --split val --epoch 2 --allow_missing_npz
```

`check_artifacts.py` 会重新读原始 .pcd，校验 `input == raw[indices]`、mask 一致性、
从 NPZ 重算 5 项指标与 CSV 一致（1e-4）、summary 三种 aggregation、cases.csv 的 5+5 选取与路径。

## 5. 推理对齐

```powershell
# PoinTr/
python ..\dev\testsupport\smoke_inference.py
```

构造 3000 点与 500 点（含原点）两个点云，各跑两次推理，校验 5 数组 NPZ（无 gt）、
`input[i] == raw[indices[i]]`、补零、索引唯一、两次运行索引完全一致。

## 6. AdaPoinTr（第四个 baseline）的 CPU 冒烟

AdaPoinTr 真的会调用 FPS / grouping / three_nn 和 `chamfer.backward`，所以 `stubs/` 里这两个模块
已从 import-only 升级为可微实现（`chamfer.py`、`pointnet2_ops/pointnet2_utils.py`）；
`gridding*`、`cubic_feature_sampling` 仍只是占位（PCN/AdaPoinTr 的 PCN 配置不用它们）。
反向语义照抄 `extensions/chamfer_dist/chamfer.cu`（不含交叉项），不能用 autograd 当基准。

```powershell
# 仓库根：生成 1024 点的合成 GT（PCNDataset 断言 gt 点数 == N_POINTS，故不能复用 16384 那份）
python dev\testsupport\make_smoke_data.py --output_root dev\adapointr_smoke_data --num_points 1024

# PoinTr/：CPU 上跑通 train -> validate -> test -> artifacts
python ..\dev\testsupport\run_adapointr_smoke.py train
python ..\dev\testsupport\run_adapointr_smoke.py test

# 仓库根：14 个单元测试
python dev\testsupport\test_adapointr.py
```

配置 `dev/adapointr_smoke/AdaPoinTr_smoke_cpu.yaml`（1024 点、32 queries、128 维、1 epoch），
产物在 `experiments/AdaPoinTr_smoke_cpu/adapointr_smoke/adapointr_smoke/`。GPU 上的正式训练见
`PoinTr/AdaPoinTr实验环境说明.md`。
