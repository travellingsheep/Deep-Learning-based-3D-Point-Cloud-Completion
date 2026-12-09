"""Offline case selection, local error array computation/backfill, and rendering.

CLI contract (fixed in dev/PCN前五项分工计划.md):
    python tools/render_artifacts.py --artifacts_dir <experiment_path>/artifacts --split test --epoch <epoch>

Outputs under <artifacts_dir>/<split>/epoch_<epoch:03d>/:
- cases.csv
- Selected case sample.npz updated in-place (atomically) with 6 local error arrays
- Selected case PNGs in images/, named
  <case_type>_<rank:02d>_<taxonomy_id>_<model_id>__view_<view_id>_{triptych,error}.png
  (1800x600 for triptych, 1200x600 for error)
- sample_metrics.csv updated with triptych_path and error_image_path for selected cases
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.chamfer import CHAMFER_ZERO_FILTER, filter_chamfer_points


REQUIRED_NPZ_KEYS = (
    "input",
    "coarse",
    "prediction",
    "gt",
    "input_sample_indices",
    "input_valid_mask",
)

CASES_FIELDS = [
    "run_id",
    "split",
    "epoch",
    "taxonomy_id",
    "model_id",
    "view_id",
    "case_type",
    "case_rank",
    "selection_metric",
    "selection_direction",
    "selection_scope",
    "cd_l1_raw",
    "cd_l2_raw",
    "fscore",
    "precision",
    "recall",
    "checkpoint_path",
    "pointcloud_path",
    "triptych_path",
    "error_image_path",
    "tags",
    "analysis",
]

SAMPLE_METRICS_DEFAULT_FIELDS = [
    "run_id",
    "split",
    "epoch",
    "taxonomy_id",
    "model_id",
    "view_id",
    "checkpoint_path",
    "input_count",
    "prediction_count",
    "gt_count",
    "cd_l1_raw",
    "cd_l2_raw",
    "fscore",
    "precision",
    "recall",
    "emd_raw",
    "pointcloud_path",
    "triptych_path",
    "error_image_path",
]

DEFAULT_ELEV = 30.0
DEFAULT_AZIM = 45.0
ERROR_VMIN = 0.0
ERROR_VMAX = 0.05
TRIPTYCH_BLUE = "#1f77b4"


SampleKey = Tuple[str, str, str, str, str, str]


def _make_sample_key(row: Mapping[str, str]) -> SampleKey:
    return (
        str(row["run_id"]),
        str(row["split"]),
        str(row["epoch"]),
        str(row["taxonomy_id"]),
        str(row["model_id"]),
        str(row["view_id"]),
    )


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp_path, "w", encoding="utf-8", newline="") as f:
        f.write(text)
    os.replace(tmp_path, path)


def _to_posix_relpath(target_path: Path, artifacts_dir: Path) -> str:
    rel = os.path.relpath(os.path.abspath(str(target_path)), os.path.abspath(str(artifacts_dir)))
    return rel.replace("\\", "/")


def load_metric_conventions(artifacts_dir: Path, eval_dir: Optional[Path] = None) -> Dict[str, Any]:
    path = (eval_dir or artifacts_dir) / "metric_conventions.json"
    if not path.exists():
        path = artifacts_dir / "metric_conventions.json"
    if not path.exists():
        return {"fscore_threshold": 0.01, "threshold_comparison": "strict_less_than"}
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        return {"fscore_threshold": 0.01, "threshold_comparison": "strict_less_than"}
    return data


def read_sample_metrics(csv_path: Path) -> Tuple[List[str], List[Dict[str, str]]]:
    if not csv_path.exists():
        raise FileNotFoundError(f"sample_metrics.csv not found: {csv_path}")
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"sample_metrics.csv has no header: {csv_path}")
        fieldnames = list(reader.fieldnames)
        rows: List[Dict[str, str]] = []
        seen: set[SampleKey] = set()
        for row in reader:
            if not row or not any(str(v).strip() for v in row.values() if v is not None):
                continue
            normalized = {k: ("" if row.get(k) is None else str(row[k])) for k in fieldnames}
            key = _make_sample_key(normalized)
            if key in seen:
                raise ValueError(f"Duplicate sample key in {csv_path}: {key}")
            seen.add(key)
            rows.append(normalized)
    return fieldnames, rows


def _read_existing_case_annotations(cases_csv_path: Path) -> Dict[SampleKey, Tuple[str, str]]:
    """Preserve manually authored tags/analysis if cases.csv already exists."""
    if not cases_csv_path.exists():
        return {}
    annotations: Dict[SampleKey, Tuple[str, str]] = {}
    try:
        with open(cases_csv_path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if not row or not row.get("model_id"):
                    continue
                key = _make_sample_key(row)
                annotations[key] = (
                    "" if row.get("tags") is None else str(row["tags"]),
                    "" if row.get("analysis") is None else str(row["analysis"]),
                )
    except Exception:
        return {}
    return annotations


def select_cases(
    rows: Sequence[Mapping[str, str]],
    count_per_group: int = 5,
) -> List[Tuple[str, int, Mapping[str, str]]]:
    """Select top-k success (lowest cd_l1_raw) and failure (highest cd_l1_raw) cases.

    Rules (dev/templates/README.md #8):
    - Tie-break on (taxonomy_id, model_id, view_id) ascending as strings.
    - If len(rows) < 2: return no cases.
    - If len(rows) < 2 * count_per_group: k = floor(len(rows) / 2) so groups never overlap.
    """
    n_total = len(rows)
    if n_total < 2 or count_per_group <= 0:
        return []
    k = min(int(count_per_group), n_total // 2)
    if k <= 0:
        return []

    def _cd_val(row: Mapping[str, str]) -> float:
        raw = row.get("cd_l1_raw", "")
        if raw == "":
            raise ValueError(f"Missing cd_l1_raw for sample {_make_sample_key(row)}")
        return float(raw)

    success_sorted = sorted(
        rows,
        key=lambda r: (_cd_val(r), str(r["taxonomy_id"]), str(r["model_id"]), str(r["view_id"])),
    )
    failure_sorted = sorted(
        rows,
        key=lambda r: (-_cd_val(r), str(r["taxonomy_id"]), str(r["model_id"]), str(r["view_id"])),
    )

    selected: List[Tuple[str, int, Mapping[str, str]]] = []
    for rank, row in enumerate(success_sorted[:k], start=1):
        selected.append(("success", rank, row))
    for rank, row in enumerate(failure_sorted[:k], start=1):
        selected.append(("failure", rank, row))
    return selected


def compute_chamfer_metrics(prediction: np.ndarray, gt: np.ndarray) -> Dict[str, float]:
    """Compute evaluation CD with the official float32 coordinate-sum mask."""
    prediction = filter_chamfer_points(np.asarray(prediction, dtype=np.float32)).astype(np.float64)
    gt = filter_chamfer_points(np.asarray(gt, dtype=np.float32)).astype(np.float64)
    pred_to_gt = cKDTree(gt).query(prediction, k=1)[0]
    gt_to_pred = cKDTree(prediction).query(gt, k=1)[0]
    return {
        "cd_l1_raw": float((pred_to_gt.mean() + gt_to_pred.mean()) / 2.0),
        "cd_l2_raw": float((pred_to_gt ** 2).mean() + (gt_to_pred ** 2).mean()),
    }


def compute_local_error_arrays(
    prediction: np.ndarray,
    gt: np.ndarray,
    threshold: float = 0.01,
) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
    """Compute bidirectional nearest-neighbor Euclidean distances, indices, hit masks, and metrics."""
    pred_f64 = np.asarray(prediction, dtype=np.float64)
    gt_f64 = np.asarray(gt, dtype=np.float64)
    if pred_f64.ndim != 2 or pred_f64.shape[1] != 3:
        raise ValueError(f"Expected prediction shape (M, 3), got {pred_f64.shape}")
    if gt_f64.ndim != 2 or gt_f64.shape[1] != 3:
        raise ValueError(f"Expected gt shape (M, 3), got {gt_f64.shape}")

    gt_tree = cKDTree(gt_f64)
    pred_tree = cKDTree(pred_f64)

    pred_to_gt_distance, pred_to_gt_index = gt_tree.query(pred_f64, k=1)
    gt_to_pred_distance, gt_to_pred_index = pred_tree.query(gt_f64, k=1)

    pred_to_gt_distance = np.asarray(pred_to_gt_distance, dtype=np.float64)
    gt_to_pred_distance = np.asarray(gt_to_pred_distance, dtype=np.float64)
    pred_to_gt_index = np.asarray(pred_to_gt_index, dtype=np.int64)
    gt_to_pred_index = np.asarray(gt_to_pred_index, dtype=np.int64)

    pred_hit_mask = (pred_to_gt_distance < float(threshold)).astype(np.bool_)
    gt_hit_mask = (gt_to_pred_distance < float(threshold)).astype(np.bool_)

    cd_metrics = compute_chamfer_metrics(prediction, gt)
    precision = float(pred_hit_mask.mean())
    recall = float(gt_hit_mask.mean())
    fscore = (
        float(2.0 * precision * recall / (precision + recall))
        if (precision + recall) > 0.0
        else 0.0
    )

    arrays = {
        "pred_to_gt_distance": pred_to_gt_distance,
        "gt_to_pred_distance": gt_to_pred_distance,
        "pred_to_gt_index": pred_to_gt_index,
        "gt_to_pred_index": gt_to_pred_index,
        "pred_hit_mask": pred_hit_mask,
        "gt_hit_mask": gt_hit_mask,
    }
    metrics = {
        **cd_metrics,
        "precision": precision,
        "recall": recall,
        "fscore": fscore,
    }
    return arrays, metrics


def load_and_validate_sample_npz(npz_path: Path) -> Dict[str, np.ndarray]:
    if not npz_path.exists():
        raise FileNotFoundError(f"sample.npz not found: {npz_path}")
    data: Dict[str, np.ndarray] = {}
    with np.load(npz_path, allow_pickle=False) as npz:
        for key in npz.files:
            arr = np.asarray(npz[key])
            if arr.dtype == object:
                raise ValueError(f"Object array not allowed in {npz_path}: key={key}")
            data[key] = arr

    missing = [k for k in REQUIRED_NPZ_KEYS if k not in data]
    if missing:
        raise ValueError(f"Missing required arrays {missing} in {npz_path}")

    indices = data["input_sample_indices"]
    valid_mask = data["input_valid_mask"]
    if valid_mask.dtype != np.bool_:
        raise ValueError(f"input_valid_mask must be bool in {npz_path}, got {valid_mask.dtype}")
    if indices.shape != valid_mask.shape:
        raise ValueError(
            f"Shape mismatch between input_sample_indices {indices.shape} and input_valid_mask {valid_mask.shape}"
        )
    if not np.array_equal(valid_mask, indices >= 0):
        raise ValueError(f"input_valid_mask does not match (input_sample_indices >= 0) in {npz_path}")
    return data


def save_sample_npz_atomic(npz_path: Path, arrays: Mapping[str, np.ndarray]) -> None:
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    # Keep .npz suffix so np.savez_compressed does not append a second .npz.
    tmp_path = npz_path.with_name(f".{npz_path.stem}.{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp_path, **arrays)
    os.replace(tmp_path, npz_path)


def verify_metrics_match(
    computed: Mapping[str, float],
    row: Mapping[str, str],
    tol: float,
    sample_label: str,
) -> None:
    for metric_name in ("cd_l1_raw", "fscore", "precision", "recall", "cd_l2_raw"):
        raw = row.get(metric_name, "")
        if raw == "":
            continue
        expected = float(raw)
        actual = float(computed[metric_name])
        diff = abs(actual - expected)
        if diff > tol:
            raise ValueError(
                f"Metric mismatch for {sample_label} [{metric_name}]: "
                f"CSV={expected:.8g} vs NPZ recomputed={actual:.8g} (diff={diff:.3e} > tol={tol:.3e})"
            )


def compute_shared_axis_bounds(
    valid_input: np.ndarray,
    prediction: np.ndarray,
    gt: np.ndarray,
) -> Tuple[float, float]:
    """Compute a single shared [lo, hi] across all 3 axes with 5% padding."""
    chunks = [arr for arr in (valid_input, prediction, gt) if arr.size > 0]
    merged = np.concatenate(chunks, axis=0)
    cmin = float(np.min(merged))
    cmax = float(np.max(merged))
    span = cmax - cmin
    if span <= 0.0:
        return cmin - 0.5, cmax + 0.5
    pad = 0.05 * span
    return cmin - pad, cmax + pad


def _configure_3d_axis(ax: Any, lo: float, hi: float) -> None:
    ax.view_init(elev=DEFAULT_ELEV, azim=DEFAULT_AZIM)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_zlim(lo, hi)
    try:
        ax.set_box_aspect((1.0, 1.0, 1.0))
    except Exception:
        pass
    ax.set_xlabel("X", fontsize=8, labelpad=2)
    ax.set_ylabel("Y", fontsize=8, labelpad=2)
    ax.set_zlabel("Z", fontsize=8, labelpad=2)
    ax.tick_params(labelsize=7, pad=1)
    ax.set_facecolor("white")
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        try:
            axis.pane.fill = False
            axis.pane.set_edgecolor("#e0e0e0")
        except Exception:
            pass


def render_triptych(
    out_path: Path,
    valid_input: np.ndarray,
    total_input_count: int,
    prediction: np.ndarray,
    gt: np.ndarray,
    bounds: Tuple[float, float],
    row: Mapping[str, str],
    threshold: float,
) -> None:
    """Render 1800x600 white-background Input / Prediction / GT triptych PNG."""
    lo, hi = bounds
    fig = plt.figure(figsize=(18, 6), dpi=100, facecolor="white")

    panels = [
        (
            f"Input ({total_input_count}) [valid: {len(valid_input)}]",
            valid_input,
        ),
        (
            f"Prediction ({len(prediction)})",
            prediction,
        ),
        (
            f"GT ({len(gt)})",
            gt,
        ),
    ]

    for idx, (title, pts) in enumerate(panels, start=1):
        ax = fig.add_subplot(1, 3, idx, projection="3d")
        if pts.size > 0:
            ax.scatter(
                pts[:, 0],
                pts[:, 1],
                pts[:, 2],
                c=TRIPTYCH_BLUE,
                s=1.8,
                alpha=0.85,
                linewidths=0,
                depthshade=False,
            )
        _configure_3d_axis(ax, lo, hi)
        ax.set_title(title, fontsize=11, pad=6)

    cd_l1_val = float(row["cd_l1_raw"])
    fscore_val = float(row["fscore"])
    header = (
        f"run_id={row['run_id']} | split={row['split']} | epoch={row['epoch']} | "
        f"taxonomy_id={row['taxonomy_id']} | model_id={row['model_id']} | view_id={row['view_id']}\n"
        f"CD-L1(raw)={cd_l1_val:.4e} | F-score@{threshold:g}={fscore_val:.4f} "
        f"(threshold={threshold:g}, elev={DEFAULT_ELEV:g}°, azim={DEFAULT_AZIM:g}°)"
    )
    fig.suptitle(header, fontsize=11, y=0.97)
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.04, top=0.84, wspace=0.06)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.stem}.{os.getpid()}.tmp.png")
    fig.savefig(tmp_path, dpi=100, facecolor="white")
    plt.close(fig)
    os.replace(tmp_path, out_path)


def render_error_map(
    out_path: Path,
    prediction: np.ndarray,
    gt: np.ndarray,
    pred_to_gt_distance: np.ndarray,
    gt_to_pred_distance: np.ndarray,
    pred_hit_mask: np.ndarray,
    gt_hit_mask: np.ndarray,
    bounds: Tuple[float, float],
    row: Mapping[str, str],
    threshold: float,
) -> None:
    """Render 1200x600 white-background bidirectional local error map PNG."""
    lo, hi = bounds
    fig = plt.figure(figsize=(12, 6), dpi=100, facecolor="white")
    norm = Normalize(vmin=ERROR_VMIN, vmax=ERROR_VMAX, clip=True)

    pred_miss = int(np.sum(~pred_hit_mask))
    gt_miss = int(np.sum(~gt_hit_mask))

    ax_left = fig.add_subplot(1, 2, 1, projection="3d")
    sc_left = ax_left.scatter(
        prediction[:, 0],
        prediction[:, 1],
        prediction[:, 2],
        c=pred_to_gt_distance,
        cmap="viridis",
        norm=norm,
        s=1.8,
        alpha=0.9,
        linewidths=0,
        depthshade=False,
    )
    _configure_3d_axis(ax_left, lo, hi)
    ax_left.set_title(
        f"Prediction → GT\nmiss (d >= {threshold:g}): {pred_miss} / {len(prediction)}",
        fontsize=10,
        pad=6,
    )

    ax_right = fig.add_subplot(1, 2, 2, projection="3d")
    ax_right.scatter(
        gt[:, 0],
        gt[:, 1],
        gt[:, 2],
        c=gt_to_pred_distance,
        cmap="viridis",
        norm=norm,
        s=1.8,
        alpha=0.9,
        linewidths=0,
        depthshade=False,
    )
    _configure_3d_axis(ax_right, lo, hi)
    ax_right.set_title(
        f"GT → Prediction\nmiss (d >= {threshold:g}): {gt_miss} / {len(gt)}",
        fontsize=10,
        pad=6,
    )

    cd_l1_val = float(row["cd_l1_raw"])
    fscore_val = float(row["fscore"])
    header = (
        f"run_id={row['run_id']} | split={row['split']} | epoch={row['epoch']} | "
        f"taxonomy_id={row['taxonomy_id']} | model_id={row['model_id']} | view_id={row['view_id']}\n"
        f"CD-L1(raw)={cd_l1_val:.4e} | F-score@{threshold:g}={fscore_val:.4f} | "
        f"miss: pred={pred_miss}, gt={gt_miss} (threshold={threshold:g})"
    )
    fig.suptitle(header, fontsize=10.5, y=0.97)
    fig.text(
        0.46,
        0.02,
        f"Raw unsquared, unscaled Euclidean distance (not x1000); values > {ERROR_VMAX:g} are clipped to upper viridis color.",
        ha="center",
        va="bottom",
        fontsize=8.5,
        color="#333333",
    )

    fig.subplots_adjust(left=0.02, right=0.88, bottom=0.08, top=0.80, wspace=0.06)
    cbar_ax = fig.add_axes([0.90, 0.14, 0.022, 0.64])
    cbar = fig.colorbar(sc_left, cax=cbar_ax, extend="max")
    cbar.set_label("Euclidean distance (raw)", fontsize=9.5)
    cbar.ax.tick_params(labelsize=8)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.stem}.{os.getpid()}.tmp.png")
    fig.savefig(tmp_path, dpi=100, facecolor="white")
    plt.close(fig)
    os.replace(tmp_path, out_path)


def _resolve_sample_npz_path(
    artifacts_dir: Path,
    eval_dir: Path,
    row: Mapping[str, str],
) -> Path:
    rel = row.get("pointcloud_path", "").strip()
    if rel:
        return artifacts_dir / Path(rel)
    return (
        eval_dir
        / "samples"
        / str(row["taxonomy_id"])
        / f"{row['model_id']}__view_{row['view_id']}"
        / "sample.npz"
    )


def _write_csv_atomic(csv_path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping[str, str]]) -> None:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: row.get(k, "") for k in fieldnames})
    _atomic_write_text(csv_path, buf.getvalue())


def render_artifacts(
    artifacts_dir: str | Path,
    split: str,
    epoch: int,
    count_per_group: int = 5,
    fscore_threshold: Optional[float] = None,
    verify_tol: float = 1e-4,
    overwrite_cases_annotations: bool = False,
) -> Dict[str, Any]:
    """Run case selection, local error backfill, image rendering, and CSV path backfill."""
    artifacts_path = Path(artifacts_dir).resolve()
    eval_dir = artifacts_path / str(split) / f"epoch_{int(epoch):03d}"
    images_dir = eval_dir / "images"
    sample_metrics_path = eval_dir / "sample_metrics.csv"
    cases_csv_path = eval_dir / "cases.csv"

    conventions = load_metric_conventions(artifacts_path, eval_dir)
    if conventions.get("chamfer_zero_filter") != CHAMFER_ZERO_FILTER:
        raise ValueError("CD filtering is not recorded for this epoch; run tools/recompute_cd.py first.")
    threshold = (
        float(fscore_threshold)
        if fscore_threshold is not None
        else float(conventions.get("fscore_threshold", 0.01))
    )

    fieldnames, sample_rows = read_sample_metrics(sample_metrics_path)
    for col in ("triptych_path", "error_image_path"):
        if col not in fieldnames:
            fieldnames.append(col)

    existing_annotations = (
        {} if overwrite_cases_annotations else _read_existing_case_annotations(cases_csv_path)
    )
    previous_images = {
        row.get(col, "") for row in sample_rows
        for col in ("triptych_path", "error_image_path") if row.get(col)
    }
    if cases_csv_path.exists():
        with cases_csv_path.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                previous_images.update(row.get(col, "") for col in
                                       ("triptych_path", "error_image_path") if row.get(col))
    for row in sample_rows:
        row["triptych_path"] = ""
        row["error_image_path"] = ""
    selected = select_cases(sample_rows, count_per_group=count_per_group)

    row_by_key: Dict[SampleKey, Dict[str, str]] = {_make_sample_key(r): r for r in sample_rows}
    case_rows: List[Dict[str, str]] = []

    for case_type, case_rank, row in selected:
        key = _make_sample_key(row)
        sample_label = f"{row['taxonomy_id']}/{row['model_id']}__view_{row['view_id']}"
        npz_path = _resolve_sample_npz_path(artifacts_path, eval_dir, row)
        npz_arrays = load_and_validate_sample_npz(npz_path)

        error_arrays, recomputed_metrics = compute_local_error_arrays(
            prediction=npz_arrays["prediction"],
            gt=npz_arrays["gt"],
            threshold=threshold,
        )
        verify_metrics_match(recomputed_metrics, row, tol=verify_tol, sample_label=sample_label)

        # Backfill 6 local error arrays into this selected case's sample.npz.
        merged_arrays = dict(npz_arrays)
        merged_arrays.update(error_arrays)
        save_sample_npz_atomic(npz_path, merged_arrays)

        input_pts = np.asarray(merged_arrays["input"], dtype=np.float32)
        valid_mask = np.asarray(merged_arrays["input_valid_mask"], dtype=np.bool_)
        valid_input = input_pts[valid_mask]
        prediction = np.asarray(merged_arrays["prediction"], dtype=np.float32)
        gt = np.asarray(merged_arrays["gt"], dtype=np.float32)

        bounds = compute_shared_axis_bounds(valid_input, prediction, gt)
        image_stem = (
            f"{case_type}_{case_rank:02d}_{row['taxonomy_id']}_"
            f"{row['model_id']}__view_{row['view_id']}"
        )
        triptych_abs = images_dir / f"{image_stem}_triptych.png"
        error_abs = images_dir / f"{image_stem}_error.png"

        render_triptych(
            out_path=triptych_abs,
            valid_input=valid_input,
            total_input_count=len(input_pts),
            prediction=prediction,
            gt=gt,
            bounds=bounds,
            row=row,
            threshold=threshold,
        )
        render_error_map(
            out_path=error_abs,
            prediction=prediction,
            gt=gt,
            pred_to_gt_distance=error_arrays["pred_to_gt_distance"],
            gt_to_pred_distance=error_arrays["gt_to_pred_distance"],
            pred_hit_mask=error_arrays["pred_hit_mask"],
            gt_hit_mask=error_arrays["gt_hit_mask"],
            bounds=bounds,
            row=row,
            threshold=threshold,
        )

        pointcloud_rel = _to_posix_relpath(npz_path, artifacts_path)
        triptych_rel = _to_posix_relpath(triptych_abs, artifacts_path)
        error_rel = _to_posix_relpath(error_abs, artifacts_path)

        # Backfill image paths into sample_metrics.csv for this selected case.
        row_by_key[key]["pointcloud_path"] = pointcloud_rel
        row_by_key[key]["triptych_path"] = triptych_rel
        row_by_key[key]["error_image_path"] = error_rel

        tags_val, analysis_val = existing_annotations.get(key, ("", ""))
        case_rows.append(
            {
                "run_id": row["run_id"],
                "split": row["split"],
                "epoch": row["epoch"],
                "taxonomy_id": row["taxonomy_id"],
                "model_id": row["model_id"],
                "view_id": row["view_id"],
                "case_type": case_type,
                "case_rank": str(case_rank),
                "selection_metric": "cd_l1_raw",
                "selection_direction": "asc" if case_type == "success" else "desc",
                "selection_scope": "split",
                "cd_l1_raw": row["cd_l1_raw"],
                "cd_l2_raw": row["cd_l2_raw"],
                "fscore": row["fscore"],
                "precision": row["precision"],
                "recall": row["recall"],
                "checkpoint_path": row.get("checkpoint_path", ""),
                "pointcloud_path": pointcloud_rel,
                "triptych_path": triptych_rel,
                "error_image_path": error_rel,
                "tags": tags_val,
                "analysis": analysis_val,
            }
        )

    _write_csv_atomic(cases_csv_path, CASES_FIELDS, case_rows)
    _write_csv_atomic(sample_metrics_path, fieldnames, sample_rows)

    current_images = {
        row[col] for row in case_rows for col in ("triptych_path", "error_image_path")
    }
    for relative in previous_images - current_images:
        path = (artifacts_path / relative).resolve()
        if path.parent == images_dir.resolve() and path.name.endswith(("_triptych.png", "_error.png")):
            path.unlink(missing_ok=True)

    return {
        "eval_dir": str(eval_dir),
        "total_samples": len(sample_rows),
        "selected_cases": len(case_rows),
        "cases_csv": str(cases_csv_path),
        "sample_metrics_csv": str(sample_metrics_path),
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Select success/failure cases, backfill local error arrays, and render triptych/error PNGs."
    )
    parser.add_argument(
        "--artifacts_dir",
        type=str,
        required=True,
        help="Path to <experiment_path>/artifacts directory",
    )
    parser.add_argument(
        "--split",
        type=str,
        required=True,
        choices=["train", "val", "test"],
        help="Evaluation split name (typically 'test')",
    )
    parser.add_argument(
        "--epoch",
        type=int,
        required=True,
        help="Zero-based epoch number matching epoch_<epoch:03d>",
    )
    parser.add_argument(
        "--count_per_group",
        type=int,
        default=5,
        help="Number of success and failure cases to select per group (default: 5)",
    )
    parser.add_argument(
        "--fscore_threshold",
        type=float,
        default=None,
        help="Override distance threshold for hit masks (default: read from metric_conventions.json or 0.01)",
    )
    parser.add_argument(
        "--verify_tol",
        type=float,
        default=1e-4,
        help="Maximum allowed absolute difference between CSV metrics and recomputed NPZ metrics",
    )
    parser.add_argument(
        "--overwrite_cases_annotations",
        action="store_true",
        default=False,
        help="Clear existing manual tags/analysis in cases.csv instead of preserving them",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    summary = render_artifacts(
        artifacts_dir=args.artifacts_dir,
        split=args.split,
        epoch=args.epoch,
        count_per_group=args.count_per_group,
        fscore_threshold=args.fscore_threshold,
        verify_tol=args.verify_tol,
        overwrite_cases_annotations=args.overwrite_cases_annotations,
    )
    print(
        f"[render_artifacts] Completed: split={args.split}, epoch={args.epoch}, "
        f"total_samples={summary['total_samples']}, selected_cases={summary['selected_cases']}, "
        f"cases_csv={summary['cases_csv']}"
    )


if __name__ == "__main__":
    main()
