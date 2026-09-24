# 数据说明

存放 **PCN / ShapeNetCompletion** 数据集。数据不入库，仅本文件被跟踪（见 `.gitignore`）。

## 目录结构

```
data/ShapeNetCompletion/
├── train/
│   ├── partial/<category_id>/<model_id>/<view>.pcd   # 8 视角：00~07
│   └── complete/<category_id>/<model_id>.pcd
├── val/
│   ├── partial/<category_id>/<model_id>/00.pcd       # 1 视角
│   └── complete/<category_id>/<model_id>.pcd
└── test/                                             # 同 val
```

- `<model_id>`：32 位十六进制哈希，partial 与 complete 一一对应（三个 split 均无错配）
- partial 路径为 4 层，complete 路径为 3 层
- 同一模型的 8 个视角点数互不相同（实测 200 个模型全部如此）

## 规模

计数单位为 **(category_id, model_id) 对**，即 complete 文件数：

| split | (类别, 模型) 对 | 唯一 model_id | partial | complete | 视角/模型 |
| --- | ---: | ---: | ---: | ---: | ---: |
| train | 28,974 | 28,844 | 231,792 | 28,974 | 8 |
| val | 800 | 797 | 800 | 800 | 1 |
| test | 1,200 | 1,200 | 1,200 | 1,200 | 1 |
| **合计** | **30,974** | — | **233,792** | **30,974** | — |

- 文件总数 264,766 个，全部为 `.pcd`；无其他格式，无隐藏文件，无符号链接
- 总体积 26 GB；单文件体积 partial ≈ 54 KB，complete ≈ 610 KB
- 单个模型的 8 个视角合计约 5,200 ~ 12,400 点（中位数约 7,900）

**model_id 重复**

- 同一 split 内：train 的 130 个重复 id 各出现 2 次且分属不同类别——chair+sofa 116、chair+table 7、cabinet+table 5、airplane+watercraft 1、lamp+table 1；val 的 3 个重复 id 为 chair+table 与 chair+sofa（2 个）
- 跨 split：train∩val 有 3 个相同 id，train∩test 有 10 个，val∩test 为 0；重复项在两个 split 中所属的类别均不同

## 文件格式：PCD v0.7 ASCII

11 行头部 + N 行数据，无 BOM，末尾换行。

```
# .PCD v0.7 - Point Cloud Data file format
VERSION 0.7
FIELDS x y z
SIZE 4 4 4
TYPE F F F
COUNT 1 1 1
WIDTH 1414
HEIGHT 1
VIEWPOINT 0 0 0 1 0 0 0
POINTS 1414
DATA ascii
```

- `WIDTH` = `POINTS` = 点数 N，仅这两行随样本变化
- 数据段每行 3 个空格分隔的浮点数 `x y z`（float32）
- 总行数 = 11 + N（partial 1425 = 11 + 1414，complete 16395 = 11 + 16384）

## 点数

| 类型 | 点数 |
| --- | --- |
| complete | 恒定 16,384 |
| partial | 可变，实测 209 ~ 2,043 |

partial 抽样统计（每 split 300 个，共 900 个）：

| split | 最小 | 中位数 | 最大 | 均值 |
| --- | ---: | ---: | ---: | ---: |
| train | 209 | 873 | 2,041 | 973.9 |
| val | 347 | 920 | 2,038 | 1,027.4 |
| test | 488 | 976 | 2,043 | 1,116.2 |

## 坐标范围

坐标围绕原点分布。实测 200 个文件的最大绝对值：

| | 最大 \|坐标\| | 最大 \|\|p\|\| |
| --- | ---: | ---: |
| complete | 0.488 | 0.4999 |
| partial | 0.500 | 0.542 |

## 类别

| category_id | 类别 | train | val | test |
| --- | --- | ---: | ---: | ---: |
| 02691156 | airplane | 3,795 | 100 | 150 |
| 02933112 | cabinet | 1,322 | 100 | 150 |
| 02958343 | car | 5,677 | 100 | 150 |
| 03001627 | chair | 5,750 | 100 | 150 |
| 03636649 | lamp | 2,068 | 100 | 150 |
| 04256520 | sofa | 2,923 | 100 | 150 |
| 04379243 | table | 5,750 | 100 | 150 |
| 04530566 | watercraft | 1,689 | 100 | 150 |
