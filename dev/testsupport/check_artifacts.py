"""End-to-end checker for the student-B evaluation artifacts.

Validates one ``<split>/epoch_<NNN>`` directory produced by
``tools/runner.py`` against ``templates/README.md`` / ``sample_arrays.md``:

* CSV headers, unique sample keys, summary aggregations;
* ``sample.npz`` keys / dtypes / shapes and ``input == raw[indices]``;
* metrics recomputed from the stored arrays match the CSV (tolerance 1e-4);
* ``cases.csv`` selection (5 success + 5 failure, ordering, metric copy);
* ``metric_conventions.json`` exists and matches the evaluation threshold.

Run from ``PoinTr/``:

    python ../dev/testsupport/check_artifacts.py \
        --artifacts_dir experiments/.../artifacts --split test --epoch 2
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_ROOT = os.path.join(REPO_ROOT, 'dev', 'pcn_smoke_data')

SAMPLE_FIELDS = [
    'run_id', 'split', 'epoch', 'taxonomy_id', 'model_id', 'view_id',
    'checkpoint_path', 'input_count', 'prediction_count', 'gt_count',
    'cd_l1_raw', 'cd_l2_raw', 'fscore', 'precision', 'recall', 'emd_raw',
    'pointcloud_path', 'triptych_path', 'error_image_path',
]
SUMMARY_FIELDS = [
    'run_id', 'split', 'epoch', 'aggregation', 'taxonomy_id', 'sample_count',
    'category_count', 'cd_l1_raw', 'cd_l2_raw', 'fscore', 'precision',
    'recall', 'emd_raw',
]
CASE_FIELDS = [
    'run_id', 'split', 'epoch', 'taxonomy_id', 'model_id', 'view_id',
    'case_type', 'case_rank', 'selection_metric', 'selection_direction',
    'selection_scope', 'cd_l1_raw', 'cd_l2_raw', 'fscore', 'precision',
    'recall', 'checkpoint_path', 'pointcloud_path', 'triptych_path',
    'error_image_path', 'tags', 'analysis',
]
NPZ_KEYS = ['input', 'coarse', 'prediction', 'gt', 'input_sample_indices',
            'input_valid_mask']

checks = []


def check(name, condition, detail=''):
    checks.append((name, bool(condition), detail))
    if not condition:
        print('FAILED: %s %s' % (name, detail))


def read_csv(path):
    with open(path, 'r', encoding='utf-8', newline='') as handle:
        reader = csv.DictReader(handle)
        return reader.fieldnames, list(reader)


def numeric(row, key):
    value = row.get(key, '')
    return None if value == '' else float(value)


def metrics_of(arrays):
    pred = arrays['prediction'].astype(np.float64)
    gt = arrays['gt'].astype(np.float64)
    d_pred = cKDTree(gt).query(pred, k=1)[0]
    d_gt = cKDTree(pred).query(gt, k=1)[0]
    precision = float((d_pred < 0.01).mean())
    recall = float((d_gt < 0.01).mean())
    fscore = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    pred = arrays['prediction'][arrays['prediction'].sum(axis=1) != 0].astype(np.float64)
    gt = arrays['gt'][arrays['gt'].sum(axis=1) != 0].astype(np.float64)
    d_pred = cKDTree(gt).query(pred, k=1)[0]
    d_gt = cKDTree(pred).query(gt, k=1)[0]
    return {
        'cd_l1_raw': float((d_pred.mean() + d_gt.mean()) / 2),
        'cd_l2_raw': float((d_pred ** 2).mean() + (d_gt ** 2).mean()),
        'fscore': fscore,
        'precision': precision,
        'recall': recall,
    }


def raw_partial(split, taxonomy_id, model_id, view_id):
    path = os.path.join(DATA_ROOT, split, 'partial', taxonomy_id, model_id, '%s.pcd' % view_id)
    return np.asarray(o3d.io.read_point_cloud(path).points, dtype=np.float64)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--artifacts_dir', required=True)
    parser.add_argument('--split', default='test')
    parser.add_argument('--epoch', type=int, required=True)
    parser.add_argument('--tolerance', type=float, default=1e-4)
    parser.add_argument('--allow_missing_npz', action='store_true',
                        help='validation runs only save npz with --save_val_pc')
    args = parser.parse_args()

    artifacts = os.path.abspath(args.artifacts_dir)
    epoch_dir = os.path.join(artifacts, args.split, 'epoch_%03d' % args.epoch)
    sample_path = os.path.join(epoch_dir, 'sample_metrics.csv')
    summary_path = os.path.join(epoch_dir, 'metric_summary.csv')
    cases_path = os.path.join(epoch_dir, 'cases.csv')

    with open(os.path.join(artifacts, 'metric_conventions.json'), 'r', encoding='utf-8') as handle:
        conventions = json.load(handle)
    check('conventions_threshold', conventions.get('fscore_threshold') == 0.01,
          conventions.get('fscore_threshold'))
    check('conventions_strict_lt', conventions.get('fscore_threshold_comparison') == '<')

    with open(os.path.join(artifacts, 'model_config.json'), 'r', encoding='utf-8') as handle:
        model_config = json.load(handle)
    num_pred = int(model_config['model']['num_pred'])
    expected_shapes = {
        'input': (2048, 3),
        'coarse': (num_pred // 16, 3),
        'prediction': (num_pred, 3),
        'gt': (16384, 3),
        'input_sample_indices': (2048,),
        'input_valid_mask': (2048,),
    }

    fields, rows = read_csv(sample_path)
    check('sample_fields', fields == SAMPLE_FIELDS, fields)
    check('sample_nonempty', len(rows) > 0, len(rows))
    keys = set()
    for row in rows:
        keys.add((row['run_id'], row['split'], row['epoch'], row['taxonomy_id'],
                  row['model_id'], row['view_id']))
        check('view_id_two_digits_%s' % row['model_id'], len(row['view_id']) == 2, row['view_id'])
        check('emd_empty_%s' % row['model_id'], row['emd_raw'] == '', row['emd_raw'])
    check('sample_keys_unique', len(keys) == len(rows), (len(keys), len(rows)))

    by_metric = {name: [] for name in ['cd_l1_raw', 'cd_l2_raw', 'fscore', 'precision', 'recall']}
    for row in rows:
        rel = row['pointcloud_path']
        if args.allow_missing_npz and not rel:
            for name in by_metric:
                by_metric[name].append(numeric(row, name))
            continue
        check('npz_path_relative_%s' % row['model_id'], rel and not os.path.isabs(rel) and '\\' not in rel, rel)
        npz_path = os.path.join(artifacts, rel)
        check('npz_exists_%s' % row['model_id'], os.path.isfile(npz_path), npz_path)
        if not os.path.isfile(npz_path):
            continue
        with np.load(npz_path) as npz:
            arrays = {key: npz[key] for key in NPZ_KEYS if key in npz}
        check('npz_keys_%s' % row['model_id'], set(arrays) == set(NPZ_KEYS), sorted(arrays))
        for key in NPZ_KEYS:
            if key in arrays:
                check('npz_shape_%s_%s' % (row['model_id'], key),
                      arrays[key].shape == expected_shapes[key],
                      arrays[key].shape)
        indices = arrays['input_sample_indices']
        mask = arrays['input_valid_mask']
        check('npz_mask_%s' % row['model_id'], np.array_equal(mask, indices >= 0))
        check('npz_dtype_%s' % row['model_id'],
              indices.dtype == np.int64 and mask.dtype == np.bool_ and arrays['input'].dtype == np.float32)
        partial = raw_partial(args.split, row['taxonomy_id'], row['model_id'], row['view_id'])
        valid = indices[indices >= 0]
        check('npz_input_eq_raw_%s' % row['model_id'],
              np.allclose(arrays['input'][:len(valid)], partial[valid], atol=1e-6),
              float(np.abs(arrays['input'][:len(valid)] - partial[valid]).max()))
        check('npz_padding_zero_%s' % row['model_id'], np.all(arrays['input'][len(valid):] == 0))
        recomputed = metrics_of(arrays)
        for name in by_metric:
            check('metric_%s_%s' % (name, row['model_id']),
                  abs(recomputed[name] - numeric(row, name)) <= args.tolerance,
                  (recomputed[name], numeric(row, name)))
            by_metric[name].append(numeric(row, name))
        check('input_count_%s' % row['model_id'],
              int(row['input_count']) == int(mask.sum()), row['input_count'])

    sfields, srows = read_csv(summary_path)
    check('summary_fields', sfields == SUMMARY_FIELDS, sfields)
    aggregations = {}
    for row in srows:
        aggregations.setdefault(row['aggregation'], []).append(row)
    check('summary_category', len(aggregations.get('category', [])) == len({r['taxonomy_id'] for r in rows}))
    for row in aggregations.get('category', []):
        check('category_count_one', row['category_count'] == '1', row['category_count'])
    check('summary_category_mean', len(aggregations.get('category_mean', [])) == 1)
    check('summary_sample_mean', len(aggregations.get('sample_mean', [])) == 1)
    overall = aggregations['sample_mean'][0]
    for name, values in by_metric.items():
        check('summary_sample_mean_%s' % name,
              abs(float(overall[name]) - float(np.mean(values))) <= args.tolerance)
        per_category = {}
        for row in rows:
            per_category.setdefault(row['taxonomy_id'], []).append(numeric(row, name))
        expected = float(np.mean([np.mean(v) for v in per_category.values()]))
        if name == 'fscore':
            # fscore is averaged as a metric, never recomputed from mean p/r
            pass
        check('summary_category_mean_%s' % name,
              abs(float(aggregations['category_mean'][0][name]) - expected) <= args.tolerance,
              (aggregations['category_mean'][0][name], expected))
    check('summary_emd_empty', all(row['emd_raw'] == '' for row in srows))

    if os.path.isfile(cases_path):
        cfields, crows = read_csv(cases_path)
        check('case_fields', cfields == CASE_FIELDS, cfields)
        success = [r for r in crows if r['case_type'] == 'success']
        failure = [r for r in crows if r['case_type'] == 'failure']
        check('case_counts', len(success) == len(failure) == min(5, len(rows) // 2),
              (len(success), len(failure), len(rows)))
        ordered = sorted(crows, key=lambda r: (r['case_type'], int(r['case_rank'])))
        metric_bysample = {(r['taxonomy_id'], r['model_id'], r['view_id']): r for r in rows}
        for case in ordered:
            key = (case['taxonomy_id'], case['model_id'], case['view_id'])
            check('case_metric_copy_%s' % '_'.join(key),
                  metric_bysample[key]['cd_l1_raw'] == case['cd_l1_raw'])
            check('case_paths_%s' % '_'.join(key),
                  case['triptych_path'] and case['error_image_path'] and case['pointcloud_path'])
            check('case_files_%s' % '_'.join(key),
                  os.path.isfile(os.path.join(artifacts, case['triptych_path'])) and
                  os.path.isfile(os.path.join(artifacts, case['error_image_path'])))
        check('case_success_sorted', [r['case_rank'] for r in success] == [str(i + 1) for i in range(len(success))])
        check('case_failure_sorted', [r['case_rank'] for r in failure] == [str(i + 1) for i in range(len(failure))])

    failed = [name for name, ok, _ in checks if not ok]
    print('artifacts checks: %d passed, %d failed' % (len(checks) - len(failed), len(failed)))
    if failed:
        print('FAILED:', failed)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
