# PCN 原版损失训练与产物说明

本说明对应本仓库恢复原版 PCN-CD 损失后的实现：粗、细输出均使用 CD-L1，总损失为 `coarse + alpha * fine`。BatchNorm 由下述开关控制，数据处理和其他训练参数沿用当前实现。

## 1. 工作目录与环境

从工作区根目录 `github_repo` 执行：

```powershell
cd Deep-Learning-based-3D-Point-Cloud-Completion/PoinTr
conda activate pointr
python -c "import sys; print(sys.executable)"
```

解释器应为 `E:\miniconda3\envs\pointr\python.exe`。下文命令均在 `PoinTr/` 中执行，路径也相对于此目录。

数据目录为 `G:\fudan\ShapeNetCompletion`，由 `cfgs/dataset_configs/PCN.yaml` 指定。两份训练配置见下表，除 `model.use_bn` 外完全相同。

| 配置 | BN 设置 | 实验名 |
| --- | --- | --- |
| [PCN_bn.yaml](PoinTr/cfgs/PCN_models/PCN_bn.yaml) | `use_bn: true` | `pcn_cd_l1_alpha_bn` |
| [PCN_no_bn.yaml](PoinTr/cfgs/PCN_models/PCN_no_bn.yaml) | `use_bn: false` | `pcn_cd_l1_alpha_no_bn` |

原有 `cfgs/PCN_models/PCN.yaml` 保留，默认开启 BN。

## 2. 训练与续训

### BatchNorm 开关

在训练 YAML 的 `model` 中设置布尔值 `use_bn`：

```yaml
model: {
  NAME: PCN, num_pred: 16384, encoder_channel: 1024, use_bn: true}
```

`true` 启用当前 PCN 的四处 `BatchNorm1d`，保持已有默认行为；`false` 将它们替换为 `Identity`，直接传递特征。开关控制 `first_conv`、`second_conv` 各一处和 `final_conv` 两处，位置均在卷积后、ReLU 前。旧配置省略该字段时默认开启。该参数随模型配置写入 `run.json` 和 `model_config.json`。

原版 `bn=None` 是工具函数预留的归一化接口，未创建实际 BN 层；它与这里的 BN 属于同一种归一化机制，并不是模型中存在两套独立 BN。原版接口还覆盖全连接 `mlp` 的隐藏层，本开关仅控制上述四个卷积位置。

续训、测试时的 `use_bn` 必须与 checkpoint 训练时一致。切换开关后使用新实验名从头训练。

### 从头训练

开启 BN：

```powershell
python main.py --config cfgs/PCN_models/PCN_bn.yaml --exp_name pcn_cd_l1_alpha_bn --seed 0
```

关闭 BN：

```powershell
python main.py --config cfgs/PCN_models/PCN_no_bn.yaml --exp_name pcn_cd_l1_alpha_no_bn --seed 0
```

选择需要的配置运行。两条命令均从随机初始化开始，种子均为 `0`，产物分别保存。若实验名已用于其他训练，换一个新的 `--exp_name`，避免混合产物。

### Linux 服务器指定 GPU

在服务器上激活项目环境并进入 `PoinTr/` 后，通过环境变量 `CUDA_VISIBLE_DEVICES` 指定训练进程可见的 GPU，无需修改 YAML 或增加 Python 参数。GPU 编号从 `0` 开始，8 张卡通常为 `0～7`。

例如开启 BN 的实验使用 GPU 3：

```bash
CUDA_VISIBLE_DEVICES=3 python main.py --config cfgs/PCN_models/PCN_bn.yaml --exp_name pcn_cd_l1_alpha_bn --seed 0
```

关闭 BN 的实验使用 GPU 4：

```bash
CUDA_VISIBLE_DEVICES=4 python main.py --config cfgs/PCN_models/PCN_no_bn.yaml --exp_name pcn_cd_l1_alpha_no_bn --seed 0
```

上述命令可分别在两个终端运行。只暴露一张卡时，该卡在进程内部编号为 `cuda:0`，因此代码中的 `.cuda()` 使用的就是所选 GPU。当前默认训练入口使用 `DataParallel`，未限制可见 GPU 时会使用全部可见卡；单卡训练时填写单个编号。续训命令也在前面加同样的环境变量，并在末尾追加 `--resume`。

GPU 设置不会改变第 4 节的产物路径，并会记录到 `run.json` 的实际配置硬件信息中。服务器训练前，将数据 YAML 中的点云路径改为服务器实际路径；仓库当前配置仍指向 Windows 的 `G:` 盘。以上单卡命令已按入口代码核对，尚未在 8 卡服务器实跑。

环境变量说明：[PyTorch CUDA 环境变量](https://docs.pytorch.org/docs/stable/cuda_environment_variables.html)。

当前配置为 Adam、初始学习率 `0.0001`、batch size `32`、每个 batch 更新一次参数，学习率每 50 个 epoch 乘以 `0.5`。`max_epoch=150`，当前循环包含 epoch `0～150`，共 151 轮。默认每轮验证一次，根据验证集 CD-L1 选择最佳权重。

细输出权重按优化器累计更新步数变化。令 `s` 为计算当前损失前已完成的更新次数：

| 步数范围 | alpha |
| --- | ---: |
| `0 <= s <= 10000` | 0.01 |
| `10000 < s <= 20000` | 0.1 |
| `20000 < s <= 50000` | 0.5 |
| `s > 50000` | 1.0 |

### 中断后续训

开启 BN 的实验：

```powershell
python main.py --config cfgs/PCN_models/PCN_bn.yaml --exp_name pcn_cd_l1_alpha_bn --seed 0 --resume
```

关闭 BN 的实验：

```powershell
python main.py --config cfgs/PCN_models/PCN_no_bn.yaml --exp_name pcn_cd_l1_alpha_no_bn --seed 0 --resume
```

续训读取同名实验的 `ckpt-last.pth` 和 `config.yaml`，恢复模型、优化器，并从上次保存 epoch 的下一轮开始。当前实现通过已完成 epoch 数和每轮更新次数恢复权重调度步数，因此续训时须保持数据集、batch size、GPU 数和 `step_per_update` 一致。

若此前已按原 `PCN.yaml` 和实验名 `pcn_cd_l1_alpha` 启动训练，继续使用原路径：

```powershell
python main.py --config cfgs/PCN_models/PCN.yaml --exp_name pcn_cd_l1_alpha --seed 0 --resume
```

### 按需增加保存内容

在训练命令末尾追加以下参数：

| 参数 | 行为 |
| --- | --- |
| `--save_freq 10` | 每完成 10 轮额外保存独立 checkpoint；默认 `0`，关闭周期保存。 |
| `--save_val_pc` | 每次验证额外保存逐样本点云 `sample.npz`；默认仅保存验证指标。 |

## 3. 训练数据记录

`artifacts/training_history.csv` 每行对应一个 epoch。三个损失字段按本轮实际处理的样本数求平均，均未乘以 1,000。

| 字段 | 含义 |
| --- | --- |
| `run_id` | 实验名，即 `--exp_name`。 |
| `epoch` | 从 0 开始的 epoch 编号。 |
| `sample_count` | 本轮参与损失计算的训练样本数，不含 `drop_last` 丢弃的样本。 |
| `coarse_loss_raw` | 原始粗输出 CD-L1，未乘损失权重；粗输出权重固定为 1。 |
| `fine_loss_raw` | 原始细输出 CD-L1，未乘 alpha。 |
| `total_loss_raw` | 每个 batch 先计算 `coarse + alpha * fine`，再求本轮平均。 |
| `learning_rate` | 本轮开始时的学习率。 |
| `fine_loss_weight_start` | 本轮第一个 batch 使用的 alpha。 |
| `fine_loss_weight_end` | 本轮最后一个 batch 使用的 alpha。 |

两个分项保存的是加权前损失，未单独保存 `alpha * fine`。如果本轮跨过权重切换点，首尾 alpha 不同，也不能用某一个 alpha 乘本轮 `fine_loss_raw` 来重建总损失。续训时，同一个 epoch 的 CSV 记录会替换，不会重复追加。

TensorBoard 记录：

| 标签 | 内容 |
| --- | --- |
| `Loss/Batch/Sparse`、`Loss/Batch/Dense` | 每批原始粗、细输出损失，显示值乘以 1,000。 |
| `Loss/Batch/Total` | 每批加权总损失，显示值乘以 1,000。 |
| `Loss/Batch/FineWeight` | 每批实际使用的 alpha，不缩放。 |
| `Loss/Epoch/Sparse`、`Loss/Epoch/Dense`、`Loss/Epoch/Total` | 对应损失的本轮平均值，显示值乘以 1,000。 |
| `Loss/Epoch/FineWeightStart`、`Loss/Epoch/FineWeightEnd` | 本轮首尾 alpha，不缩放。 |
| `LR/Epoch` | 本轮开始时的学习率。 |

终端及日志的训练 batch 输出中，`Losses` 是原始粗、细损失，`Total` 是加权总损失，三者均乘以 1,000；`alpha` 为未缩放的权重。

## 4. 产物保存位置

保存路径由 YAML 文件名（不含扩展名）和实验名共同决定：

| 模式 | 实验目录 | TensorBoard 目录 |
| --- | --- | --- |
| 开启 BN | `experiments/PCN_bn/PCN_models/pcn_cd_l1_alpha_bn/` | `experiments/PCN_bn/PCN_models/TFBoard/pcn_cd_l1_alpha_bn/` |
| 关闭 BN | `experiments/PCN_no_bn/PCN_models/pcn_cd_l1_alpha_no_bn/` | `experiments/PCN_no_bn/PCN_models/TFBoard/pcn_cd_l1_alpha_no_bn/` |

两种模式的目录内容相同，通用结构如下。`<配置名>` 对应 `PCN_bn` 或 `PCN_no_bn`，`<实验名>` 对应上表实验名。

```text
experiments/<配置名>/PCN_models/
├── <实验名>/
│   ├── config.yaml                  # 训练配置副本
│   ├── ckpt-best.pth                # 当前验证集 CD-L1 最佳权重
│   ├── ckpt-last.pth                # 最近完成一轮的权重和优化器状态
│   ├── ckpt-epoch-<epoch:03d>.pth   # 周期保存或最后两轮的独立 checkpoint
│   ├── full.log                     # 完整标准输出、错误输出和异常
│   ├── <timestamp>.log              # 本次启动的结构化运行日志
│   └── artifacts/
│       ├── training_history.csv
│       ├── run.json                 # 种子、完整配置、代码版本及保存策略
│       ├── model_config.json        # 模型配置及 checkpoint 路径、epoch
│       ├── source_snapshot/         # 代码有未提交修改等情况下保存的源码快照
│       ├── metric_conventions.json  # 验证指标计算约定
│       └── val/
│           └── epoch_<epoch:03d>/
│               ├── sample_metrics.csv
│               ├── metric_summary.csv
│               ├── metric_conventions.json
│               └── samples/        # 仅开启 --save_val_pc 时生成
│                   └── <类别>/<模型>__view_<视角>/sample.npz
└── TFBoard/
    └── <实验名>/
        ├── train/                  # 训练损失、权重、学习率
        └── val/                    # 验证损失与指标
```

`ckpt-best.pth` 和 `ckpt-last.pth` 随训练更新；独立 checkpoint 按 epoch 命名。当前配置的最后两轮为 epoch `149`、`150`。

验证 CSV 保存 CD-L1、CD-L2、F-score、precision、recall 等指标；原始 CD 不乘以 1,000，验证时未计算的 EMD 留空。`sample_metrics.csv` 是逐样本结果，`metric_summary.csv` 是汇总结果。

验证点云包含输入、粗输出、最终预测、GT、输入采样索引和有效点掩码。训练命令不自动执行最终测试，也不自动生成三联图和误差图。

## 5. 代码与配置改动

| 文件 | 改动 |
| --- | --- |
| [PCN.py](PoinTr/models/PCN.py) | 粗、细损失改为 CD-L1；提供原版 alpha 调度；新增 `use_bn` 布尔开关，统一控制四处卷积后 BN，关闭时使用 `Identity`。 |
| [runner.py](PoinTr/tools/runner.py) | 仅对 PCN 按优化器更新步数加权细损失，恢复续训步数，记录原始分项、加权总损失和权重。 |
| [exp_tracker.py](PoinTr/utils/exp_tracker.py) | 训练 CSV 新增首尾细损失权重；模型配置继续记录 `use_bn`。 |
| [PCN_bn.yaml](PoinTr/cfgs/PCN_models/PCN_bn.yaml)、[PCN_no_bn.yaml](PoinTr/cfgs/PCN_models/PCN_no_bn.yaml) | 分别开启、关闭 BN，其余训练设置相同；原 `PCN.yaml` 保持默认开启。 |
| [CSV 样板](dev/templates/training_history.csv)、[字段说明](dev/templates/README.md) | 同步训练记录字段与加权含义。 |
| [test_pcn_loss.py](dev/testsupport/test_pcn_loss.py) | 覆盖损失、BN 开关、权重边界、续训、日志和旧 CSV 兼容。 |

## 6. 验证状态

本次代码修改已通过 8 项检查：CD-L1 数值与梯度、BN 开启和关闭时 16,384 点输出的 CUDA 前向反向传播及参数更新、BN 数量与配置记录及默认开启时旧权重兼容、权重切换边界、checkpoint 续训后的权重与日志、梯度累积下的更新步数、其他模型等权损失、旧版 CSV 的兼容与去重。

两份新增 YAML 已通过项目配置加载器与命令行参数解析器检查：布尔值正确、其他配置一致、实验目录与 TensorBoard 目录与上表一致；检查未创建训练目录或启动训练。

可在当前工作目录复查：

```powershell
python ../dev/testsupport/test_pcn_loss.py
```

检查使用已知点云、随机点云和受控训练循环；本次尚未执行完整数据集训练，也没有新的完整训练成绩。
