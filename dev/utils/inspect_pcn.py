"""只读抽样 PCN 原始点云，保存统计、原始数组和同尺度预览。"""

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree


def read_pcd(path):
    """仅读取本数据集已确认使用的 ASCII XYZ PCD，不修改坐标。"""
    header = {}
    with path.open("r", encoding="ascii") as stream:
        for line in stream:
            if line.startswith("#") or not line.strip():
                continue
            key, *values = line.split()
            header[key] = values
            if key == "DATA":
                break
        assert header["FIELDS"] == ["x", "y", "z"], path
        assert header["SIZE"] == ["4", "4", "4"], path
        assert header["TYPE"] == ["F", "F", "F"], path
        assert header["COUNT"] == ["1", "1", "1"], path
        assert header["DATA"] == ["ascii"], path
        points = np.loadtxt(stream, dtype=np.float32, ndmin=2)
    assert points.shape == (int(header["POINTS"][0]), 3), path
    assert np.isfinite(points).all(), path
    return points


def describe(points):
    """同时检查多种中心与尺度，避免把不同归一化定义混为一谈。"""
    xyz = points.astype(np.float64)
    low, high = xyz.min(axis=0), xyz.max(axis=0)
    centroid = xyz.mean(axis=0)
    center = (low + high) / 2
    extent = high - low
    result = {
        "count": len(points),
        "zero_count": int(np.all(points == 0, axis=1).sum()),
        "bbox_longest_edge": float(extent.max()),
        "bbox_diagonal": float(np.linalg.norm(extent)),
        "bbox_center_norm": float(np.linalg.norm(center)),
        "centroid_norm": float(np.linalg.norm(centroid)),
        "radius_origin": float(np.linalg.norm(xyz, axis=1).max()),
        "radius_centroid": float(np.linalg.norm(xyz - centroid, axis=1).max()),
    }
    # 三个轴采用相同规则展开，便于直接在 CSV 中查看。
    for label, vector in (("min", low), ("max", high), ("mean", centroid),
                          ("bbox_center", center), ("extent", extent)):
        for axis, value in zip("xyz", vector):
            result[f"{label}_{axis}"] = float(value)
    return result


def save_csv(path, rows):
    # 使用 UTF-8 BOM，方便在 Windows 表格软件中查看。
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    """聚合本次抽样的范围；不将抽样结果写成全量数据结论。"""
    keys = ("count", "zero_count", "bbox_longest_edge", "bbox_diagonal",
            "bbox_center_norm", "centroid_norm", "radius_origin", "radius_centroid")
    result = {}
    for kind in ("complete", "partial"):
        group = [row for row in rows if row["kind"] == kind]
        result[kind] = {"files": len(group)}
        for key in keys:
            values = np.array([row[key] for row in group])
            result[kind][key] = {
                "min": float(values.min()), "median": float(np.median(values)),
                "max": float(values.max()),
            }
        result[kind]["coordinate_range"] = [
            min(row[f"min_{axis}"] for row in group for axis in "xyz"),
            max(row[f"max_{axis}"] for row in group for axis in "xyz"),
        ]
    return result


def plot_examples(examples, output):
    """八类各一对点云，所有面板使用相同视角与坐标尺度。"""
    fig = plt.figure(figsize=(16, 15))
    limit = max(float(np.abs(points).max()) for item in examples
                for points in (item["partial"], item["gt"]))
    limit = float(np.ceil(limit * 10) / 10 + 0.05)
    for index, item in enumerate(examples):
        row, pair_column = divmod(index, 2)
        for offset, (key, title) in enumerate((("partial", "Partial"), ("gt", "GT"))):
            ax = fig.add_subplot(4, 4, row * 4 + pair_column * 2 + offset + 1,
                                 projection="3d")
            points = item[key]
            # 仅绘图时均匀取最多 4096 个点；NPZ 和统计均保留全部原始点。
            shown = points[np.linspace(0, len(points) - 1, min(len(points), 4096), dtype=int)]
            # 将 Y 轴画为竖直方向，并明确标注原始坐标轴名称。
            ax.scatter(shown[:, 0], shown[:, 2], shown[:, 1], c=shown[:, 1],
                       cmap="viridis", vmin=-limit, vmax=limit, s=0.5, rasterized=True)
            ax.set(xlim=(-limit, limit), ylim=(-limit, limit), zlim=(-limit, limit),
                   xlabel="X", ylabel="Z", zlabel="Y",
                   title=f"{item['category']} | {title} ({len(points):,})")
            ax.set_box_aspect((1, 1, 1))
            ax.view_init(elev=20, azim=-60)
            ax.tick_params(labelsize=6)
    fig.suptitle("PCN raw coordinates | val, view 00 | shared axes | no normalization", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True,
                        help="包含 train、val、test 的 ShapeNetCompletion 目录")
    args = parser.parse_args()
    root = args.data_root.resolve()
    project = Path(__file__).resolve().parents[2]
    output = Path(__file__).resolve().parent / "pcn_observation"
    output.mkdir(exist_ok=True)
    samples_dir = output / "samples"
    samples_dir.mkdir(exist_ok=True)
    categories = json.loads((project / "data/PCN/PCN.json").read_text(encoding="utf-8"))
    rng = np.random.default_rng(20261015)
    rows, pairs, inventory, examples = [], [], [], []

    for split in ("train", "val", "test"):
        for category in categories:
            taxonomy = category["taxonomy_id"]
            name = category["taxonomy_name"]
            files = sorted((root / split / "complete" / taxonomy).glob("*.pcd"))
            # 固定种子并在排序后的文件列表上无放回抽样，每组恰好三个模型。
            selected = sorted(rng.choice(len(files), size=3, replace=False).tolist())
            inventory.append({"split": split, "taxonomy_id": taxonomy,
                              "category": name, "complete_models": len(files)})
            for position, index in enumerate(selected):
                gt_path = files[index]
                gt = read_pcd(gt_path)
                identity = {"split": split, "taxonomy_id": taxonomy,
                            "category": name, "model_id": gt_path.stem}
                rows.append({**identity, "kind": "complete", "view_id": "",
                             "source_path": gt_path.relative_to(root).as_posix(),
                             **describe(gt)})
                tree = cKDTree(gt)
                partial_dir = root / split / "partial" / taxonomy / gt_path.stem
                partial_paths = sorted(partial_dir.glob("*.pcd"))
                expected_views = [f"{view:02d}" for view in range(8 if split == "train" else 1)]
                assert [path.stem for path in partial_paths] == expected_views, partial_dir
                for partial_path in partial_paths:
                    partial = read_pcd(partial_path)
                    rows.append({**identity, "kind": "partial", "view_id": partial_path.stem,
                                 "source_path": partial_path.relative_to(root).as_posix(),
                                 **describe(partial)})
                    # 独立表面采样不要求逐点相等；最近邻距离只用于观察对齐情况。
                    distances = tree.query(partial)[0]
                    pairs.append({**identity, "view_id": partial_path.stem,
                                  "partial_count": len(partial), "gt_count": len(gt),
                                  "partial_to_gt_nn_mean": float(distances.mean()),
                                  "partial_to_gt_nn_p95": float(np.quantile(distances, 0.95)),
                                  "partial_to_gt_nn_max": float(distances.max())})
                    if split == "val" and position == 0 and partial_path.stem == "00":
                        stem = f"{taxonomy}_{gt_path.stem}__view_00"
                        np.savez_compressed(samples_dir / f"{stem}.npz", partial=partial, gt=gt)
                        examples.append({**identity, "view_id": "00", "partial": partial, "gt": gt})
                print(f"{split}/{name}/{gt_path.stem}: GT={len(gt)}, views={len(partial_paths)}",
                      flush=True)

    save_csv(output / "pointcloud_stats.csv", rows)
    save_csv(output / "pair_stats.csv", pairs)
    save_csv(output / "inventory.csv", inventory)
    summary = {
        "dataset_root": str(root), "python_executable": sys.executable,
        "numpy_version": np.__version__, "seed": 20261015,
        "models_per_category_per_split": 3, "sampled_models": sum(r["kind"] == "complete" for r in rows),
        "sampled_partial_views": len(pairs), "pcd_format": "ASCII XYZ float32",
        "coordinate_transform": "none; raw file coordinates preserved",
        "statistics": summarize(rows),
        "preview_samples": [{k: v for k, v in item.items() if k not in ("partial", "gt")}
                            for item in examples],
        "first_example_first_five_points": {
            key: examples[0][key][:5].tolist() for key in ("partial", "gt")},
        "pair_nn_mean_range": [min(r["partial_to_gt_nn_mean"] for r in pairs),
                               max(r["partial_to_gt_nn_mean"] for r in pairs)],
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
                                        encoding="utf-8")
    plot_examples(examples, output / "preview.png")
    print(json.dumps({k: v for k, v in summary.items()
                      if k not in ("preview_samples", "first_example_first_five_points")}, indent=2))


if __name__ == "__main__":
    main()
