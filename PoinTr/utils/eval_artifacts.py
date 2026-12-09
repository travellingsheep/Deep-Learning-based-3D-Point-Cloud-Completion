# -*- coding: utf-8 -*-
"""Helpers that write the per-sample / per-epoch evaluation artifacts.

Everything produced here follows ``templates/README.md``:

* ``artifacts/metric_conventions.json``
* ``artifacts/<split>/epoch_<epoch:03d>/sample_metrics.csv``
* ``artifacts/<split>/epoch_<epoch:03d>/metric_summary.csv``
* ``artifacts/<split>/epoch_<epoch:03d>/samples/<taxonomy_id>/<model_id>__view_<view_id>/sample.npz``

Only raw (unscaled) metric values are written.  Empty cells are used for
"not computed"/"not saved" values, never ``0``.
"""

import csv
import json
import os

import numpy as np

from .chamfer import CHAMFER_ZERO_FILTER

METRIC_CONVENTIONS_FILENAME = 'metric_conventions.json'
EVALUATION_VALID_POINTS = (
    'CD-L1/CD-L2 keep x+y+z != 0 in prediction and ground truth. '
    'Precision, recall, F-score, EMD and local error arrays use all points. '
    'input_valid_mask excludes padding only from the displayed input cloud.'
)

SAMPLE_METRICS_FIELDS = [
    'run_id', 'split', 'epoch', 'taxonomy_id', 'model_id', 'view_id',
    'checkpoint_path', 'input_count', 'prediction_count', 'gt_count',
    'cd_l1_raw', 'cd_l2_raw', 'fscore', 'precision', 'recall', 'emd_raw',
    'pointcloud_path', 'triptych_path', 'error_image_path',
]

METRIC_SUMMARY_FIELDS = [
    'run_id', 'split', 'epoch', 'aggregation', 'taxonomy_id', 'sample_count',
    'category_count', 'cd_l1_raw', 'cd_l2_raw', 'fscore', 'precision',
    'recall', 'emd_raw',
]

SAMPLE_METRIC_VALUES = ['cd_l1_raw', 'cd_l2_raw', 'fscore', 'precision', 'recall', 'emd_raw']

REQUIRED_SAMPLE_NPZ_KEYS = [
    'input', 'coarse', 'prediction', 'gt',
    'input_sample_indices', 'input_valid_mask',
]


def artifacts_dir(args):
    return os.path.join(args.experiment_path, 'artifacts')


def epoch_dir(artifacts_root, split, epoch):
    return os.path.join(artifacts_root, split, 'epoch_%03d' % epoch)


def to_posix_relpath(path):
    return path.replace(os.sep, '/')


def sample_relpath(split, epoch, taxonomy_id, model_id, view_id):
    return to_posix_relpath(os.path.join(
        split, 'epoch_%03d' % epoch, 'samples', str(taxonomy_id),
        '%s__view_%s' % (str(model_id), str(view_id)), 'sample.npz'))


def format_metric(value):
    """Format a metric for CSV output; ``None`` becomes an empty cell."""
    if value is None:
        return ''
    return repr(float(value))


def _atomic_write_text(path, writer):
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    tmp_path = path + '.tmp'
    with open(tmp_path, 'w', encoding='utf-8', newline='') as handle:
        writer(handle)
    os.replace(tmp_path, path)


def write_csv(path, fields, rows):
    def _writer(handle):
        csv_writer = csv.writer(handle, lineterminator='\n')
        csv_writer.writerow(fields)
        for row in rows:
            csv_writer.writerow([row.get(field, '') for field in fields])

    _atomic_write_text(path, _writer)


def ensure_metric_conventions(artifacts_root, fscore_threshold=0.01):
    """Write ``metric_conventions.json`` once, without clobbering richer data."""
    path = os.path.join(artifacts_root, METRIC_CONVENTIONS_FILENAME)
    if os.path.exists(path):
        return path

    conventions = {
        'schema_version': 2,
        'chamfer_zero_filter': CHAMFER_ZERO_FILTER,
        'distance_metric': 'euclidean',
        'fscore_threshold': float(fscore_threshold),
        'fscore_threshold_comparison': '<',
        'cd_l1_raw': '(mean(d_pred) + mean(d_gt)) / 2',
        'cd_l2_raw': 'mean(d_pred ** 2) + mean(d_gt ** 2)',
        'precision': 'mean(d_pred < fscore_threshold)',
        'recall': 'mean(d_gt < fscore_threshold)',
        'fscore': '2 * precision * recall / (precision + recall), 0 when precision + recall == 0',
        'emd_raw': 'mean(sqrt(approx_emd_sq)), eps=0.005, iterations=100; null when not computed',
        'legacy_scaling': {
            'CDL1': 1000.0,
            'CDL2': 1000.0,
            'EMDistance': 1000.0,
        },
        'valid_points': EVALUATION_VALID_POINTS,
        'input_normalization': {
            'center': [0.0, 0.0, 0.0],
            'scale': 1.0,
            'rule': (
                'PCN point cloud files are already centred on their bounding box and '
                'normalized to unit diagonal; the loader keeps those raw coordinates and '
                'applies no additional centering or scaling.'
            ),
        },
        'input_sample_indices': 'int64 (2048,), -1 marks a zero-padding row',
        'input_valid_mask': 'bool (2048,), identical to input_sample_indices >= 0',
    }
    _atomic_write_text(path, lambda handle: handle.write(
        json.dumps(conventions, indent=2, ensure_ascii=False) + '\n'))
    return path


def write_epoch_metric_conventions(artifacts_root, split, epoch):
    """Record the current epoch's CD rule without relabelling historical epochs."""
    root_path = ensure_metric_conventions(artifacts_root)
    with open(root_path, 'r', encoding='utf-8') as handle:
        conventions = json.load(handle)
    conventions.update({
        'schema_version': 2,
        'chamfer_zero_filter': CHAMFER_ZERO_FILTER,
        'valid_points': EVALUATION_VALID_POINTS,
    })
    path = os.path.join(epoch_dir(artifacts_root, split, epoch), METRIC_CONVENTIONS_FILENAME)
    _atomic_write_text(path, lambda handle: handle.write(
        json.dumps(conventions, indent=2, ensure_ascii=False) + '\n'))
    return path


def build_sample_row(run_id, split, epoch, taxonomy_id, model_id, view_id,
                     checkpoint_path, input_count, prediction_count, gt_count,
                     metrics, pointcloud_path='', triptych_path='',
                     error_image_path=''):
    row = {
        'run_id': run_id,
        'split': split,
        'epoch': int(epoch),
        'taxonomy_id': str(taxonomy_id),
        'model_id': str(model_id),
        'view_id': str(view_id),
        'checkpoint_path': checkpoint_path or '',
        'input_count': int(input_count),
        'prediction_count': int(prediction_count),
        'gt_count': int(gt_count),
        'pointcloud_path': pointcloud_path or '',
        'triptych_path': triptych_path or '',
        'error_image_path': error_image_path or '',
    }
    for name in SAMPLE_METRIC_VALUES:
        row[name] = metrics.get(name)
    return row


def write_sample_metrics_csv(artifacts_root, split, epoch, rows):
    path = os.path.join(epoch_dir(artifacts_root, split, epoch), 'sample_metrics.csv')
    write_csv(path, SAMPLE_METRICS_FIELDS, rows)
    return path


def _mean(values):
    values = list(values)
    if not values:
        return None
    return float(sum(values) / len(values))


def summarize_epoch(rows, run_id, split, epoch):
    """Build ``category``, ``category_mean`` and ``sample_mean`` rows.

    Each metric is averaged independently; the F-score is never recomputed
    from averaged precision / recall values. If any sample is missing the
    optional EMD value, every summary EMD cell stays empty.
    """
    categories = []
    grouped = {}
    for row in rows:
        taxonomy_id = row['taxonomy_id']
        if taxonomy_id not in grouped:
            grouped[taxonomy_id] = []
            categories.append(taxonomy_id)
        grouped[taxonomy_id].append(row)

    has_all_emd = bool(rows) and all(row.get('emd_raw') is not None for row in rows)
    summary_rows = []

    for taxonomy_id in sorted(categories):
        category_rows = grouped[taxonomy_id]
        summary_row = {
            'run_id': run_id,
            'split': split,
            'epoch': int(epoch),
            'aggregation': 'category',
            'taxonomy_id': taxonomy_id,
            'sample_count': len(category_rows),
            'category_count': 1,
        }
        for name in SAMPLE_METRIC_VALUES:
            if name == 'emd_raw' and not has_all_emd:
                summary_row[name] = None
            else:
                summary_row[name] = _mean(row.get(name) for row in category_rows)
        summary_rows.append(summary_row)

    for aggregation in ('category_mean', 'sample_mean'):
        summary_row = {
            'run_id': run_id,
            'split': split,
            'epoch': int(epoch),
            'aggregation': aggregation,
            'taxonomy_id': '',
            'sample_count': len(rows),
            'category_count': len(categories),
        }
        for name in SAMPLE_METRIC_VALUES:
            if name == 'emd_raw' and not has_all_emd:
                summary_row[name] = None
                continue
            if aggregation == 'sample_mean':
                summary_row[name] = _mean(row.get(name) for row in rows)
            else:
                per_category = [
                    _mean(row.get(name) for row in grouped[taxonomy_id])
                    for taxonomy_id in categories
                ]
                summary_row[name] = _mean(per_category)
        summary_rows.append(summary_row)

    return summary_rows


def write_metric_summary_csv(artifacts_root, split, epoch, rows, run_id):
    summary_rows = summarize_epoch(rows, run_id=run_id, split=split, epoch=epoch)
    path = os.path.join(epoch_dir(artifacts_root, split, epoch), 'metric_summary.csv')
    write_csv(path, METRIC_SUMMARY_FIELDS, summary_rows)
    return path


def save_sample_npz(artifacts_root, split, epoch, taxonomy_id, model_id, view_id, arrays):
    """Atomically store the six mandatory arrays and return the relative path."""
    missing = [key for key in REQUIRED_SAMPLE_NPZ_KEYS if key not in arrays]
    if missing:
        raise ValueError('sample.npz is missing arrays: %s' % ', '.join(missing))

    relpath = sample_relpath(split, epoch, taxonomy_id, model_id, view_id)
    path = os.path.join(artifacts_root, relpath.replace('/', os.sep))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = path + '.tmp.npz'
    np.savez_compressed(tmp_path, **{key: arrays[key] for key in REQUIRED_SAMPLE_NPZ_KEYS})
    os.replace(tmp_path, path)
    return relpath


def to_numpy(tensor):
    if hasattr(tensor, 'detach'):
        return tensor.detach().cpu().numpy()
    return np.asarray(tensor)
