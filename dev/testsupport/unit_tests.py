"""Unit tests for the Student B parts (sampling / metrics / artifacts / validate).

Run from the ``PoinTr`` directory so that the relative smoke-data paths resolve::

    set PYTHONPATH=<repo>\\dev\\_testdeps;<repo>\\dev\\testsupport\\stubs;.
    python ..\\dev\\testsupport\\unit_tests.py
"""

import csv
import json
import os
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TMP_ROOT = os.path.join(REPO_ROOT, 'dev', '_tmp', 'unit_tests')

from datasets.data_transforms import RandomSamplePoints, derive_sample_seed  # noqa: E402
from utils.metrics import (  # noqa: E402
    Metrics, compute_sample_metrics, nearest_neighbors, _min_euclidean_distances,
)
from utils import eval_artifacts  # noqa: E402

PASSED = []


def check(name, condition, detail=''):
    if not condition:
        raise AssertionError('FAILED: %s %s' % (name, detail))
    PASSED.append(name)


def close(a, b, tol=1e-6):
    # torch computes in float32, so allow a tiny relative error on top of the
    # absolute tolerance (150.0 squared distances differ by ~1.5e-5).
    return abs(float(a) - float(b)) <= tol + 1e-5 * abs(float(b))


def _brute_force_metrics(pred, gt, threshold):
    pred = np.asarray(pred, dtype=np.float64)
    gt = np.asarray(gt, dtype=np.float64)
    d_pred = np.sqrt(((pred[:, None, :] - gt[None, :, :]) ** 2).sum(axis=2)).min(axis=1)
    d_gt = np.sqrt(((gt[:, None, :] - pred[None, :, :]) ** 2).sum(axis=2)).min(axis=1)
    precision = float((d_pred < threshold).mean())
    recall = float((d_gt < threshold).mean())
    pred = pred[pred.sum(axis=1) != 0]
    gt = gt[gt.sum(axis=1) != 0]
    cd_pred = np.linalg.norm(pred[:, None, :] - gt[None, :, :], axis=2).min(axis=1)
    cd_gt = np.linalg.norm(gt[:, None, :] - pred[None, :, :], axis=2).min(axis=1)
    return {
        'cd_l1_raw': float((cd_pred.mean() + cd_gt.mean()) / 2.0),
        'cd_l2_raw': float((cd_pred ** 2).mean() + (cd_gt ** 2).mean()),
        'precision': precision,
        'recall': recall,
        'fscore': 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall),
    }


# ---------------------------------------------------------------------------
# 1. deterministic / padded sampling
# ---------------------------------------------------------------------------
def test_sampling():
    rng = np.random.default_rng(0)
    many = rng.normal(size=(3000, 3)).astype(np.float32)
    sampler = RandomSamplePoints({'n_points': 2048, 'deterministic': True})

    sampled, indices, mask = sampler.sample(many, rng=np.random.default_rng(1))
    check('sample_many_shape', sampled.shape == (2048, 3))
    check('sample_many_unique', len(np.unique(indices)) == 2048)
    check('sample_many_no_padding', bool(mask.all()) and indices.min() >= 0)
    check('sample_many_values', np.allclose(sampled, many[indices]))
    check('sample_many_dtype', sampled.dtype == np.float32)

    few = rng.normal(size=(1800, 3)).astype(np.float32)
    few[0] = 0.0  # a real point at the origin
    sampled, indices, mask = sampler.sample(few, rng=np.random.default_rng(2))
    check('sample_few_shape', sampled.shape == (2048, 3))
    check('sample_few_valid_count', int(mask.sum()) == 1800)
    check('sample_few_padding', int(indices[1800]) == -1 and np.all(sampled[1800:] == 0))
    check('sample_few_origin_kept', bool(mask[0]) and np.all(sampled[0] == 0))

    # same identity -> identical indices; different seed/view -> different order
    first = derive_sample_seed(0, '02691156', 'model_a', '00')
    second = derive_sample_seed(0, '02691156', 'model_a', '00')
    other = derive_sample_seed(0, '02691156', 'model_a', '01')
    check('seed_stable', first == second)
    check('seed_view_dependent', first != other)

    sample_a = sampler.sample(many, rng=np.random.default_rng(first))[1]
    sample_b = sampler.sample(many, rng=np.random.default_rng(second))[1]
    sample_c = sampler.sample(many, rng=np.random.default_rng(other))[1]
    check('sampling_deterministic', np.array_equal(sample_a, sample_b))
    check('sampling_identity_changes_order', not np.array_equal(sample_a, sample_c))

    # legacy call style still returns the sampled cloud only
    legacy = RandomSamplePoints({'n_points': 2048})
    check('legacy_call_shape', legacy(many).shape == (2048, 3))


# ---------------------------------------------------------------------------
# 2. metrics: filtered CD, unfiltered F-score, strict threshold
# ---------------------------------------------------------------------------
def test_metrics():
    origin_pred = torch.tensor([[[0.0, 0.0, 0.0], [10.0, 10.0, 10.0]]])
    origin_gt = torch.tensor([[[0.0, 0.0, 0.0], [10.0, 10.0, 9.0]]])
    metrics = compute_sample_metrics(origin_pred, origin_gt)
    expected = _brute_force_metrics(
        origin_pred[0].numpy(), origin_gt[0].numpy(), 0.01)
    for name in ('cd_l1_raw', 'cd_l2_raw', 'precision', 'recall', 'fscore'):
        check('origin_%s' % name, close(metrics[name], expected[name], 1e-6),
              '%r vs %r' % (metrics[name], expected[name]))
    check('origin_dropped_only_for_cd', close(metrics['cd_l1_raw'], 1.0), metrics)
    check('origin_retained_for_fscore', close(metrics['fscore'], 0.5), metrics)

    pred = torch.tensor([[[1.0099, 0.0, 0.0], [1.0100001, 0.0, 0.0], [1.02, 0.0, 0.0]]])
    gt = torch.tensor([[[1.0, 0.0, 0.0]]])
    metrics = compute_sample_metrics(pred, gt)
    check('strict_threshold', close(metrics['precision'], 1.0 / 3.0, 1e-6), metrics['precision'])

    zero = compute_sample_metrics(torch.tensor([[[10.0, 0.0, 0.0]]]),
                                  torch.tensor([[[-10.0, 0.0, 0.0]]]))
    check('fscore_zero_when_p_r_zero', zero['fscore'] == 0.0)

    rng = np.random.default_rng(3)
    pred_np = rng.normal(size=(400, 3)).astype(np.float32)
    gt_np = rng.normal(size=(500, 3)).astype(np.float32)
    reference = _brute_force_metrics(pred_np, gt_np, 0.01)
    got = compute_sample_metrics(torch.from_numpy(pred_np), torch.from_numpy(gt_np))
    for name in reference:
        check('random_%s' % name, close(got[name], reference[name], 1e-5),
              '%r vs %r' % (got[name], reference[name]))

    # chunking must not change the numbers
    d1 = _min_euclidean_distances(torch.from_numpy(pred_np), torch.from_numpy(gt_np), chunk_size=7)
    d2 = _min_euclidean_distances(torch.from_numpy(pred_np), torch.from_numpy(gt_np))
    check('chunk_equivalence', torch.allclose(d1, d2, atol=1e-6))

    distance, index = nearest_neighbors(torch.from_numpy(pred_np), torch.from_numpy(gt_np))
    check('nearest_index_valid', bool((index >= 0).all() and (index < 500).all()))
    check('nearest_distance_matches', torch.allclose(distance, d2, atol=1e-6))

    # legacy API keeps the [F-Score, CDL1, CDL2, EMD] order and x1000 scaling
    legacy = Metrics.get(origin_pred, origin_gt)
    check('metrics_get_length', len(legacy) == 4)
    check('metrics_get_fscore', close(legacy[0].item(), expected['fscore'], 1e-6))
    check('metrics_get_cdl1_scaled', close(legacy[1].item(), expected['cd_l1_raw'] * 1000, 1e-3))
    check('metrics_get_emd_placeholder', legacy[3].item() == 0.0)
    check('metrics_names', Metrics.names() == ['F-Score', 'CDL1', 'CDL2', 'EMDistance'])

    with patch.dict(sys.modules, {'extensions.emd': None}):
        raised = False
        try:
            compute_sample_metrics(origin_pred, origin_gt, require_emd=True)
        except RuntimeError:
            raised = True
        check('emd_unavailable_raises', raised)

    def fake_emd(prediction, target, eps, iterations):
        check('emd_prediction_has_batch_dimension', prediction.shape == (1, 2, 3))
        check('emd_target_has_batch_dimension', target.shape == (1, 2, 3))
        return prediction.new_tensor([[1.0, 9.0]]), None

    fake_extension = SimpleNamespace(emd_module=SimpleNamespace(emdModule=lambda: fake_emd))
    with patch.dict(sys.modules, {'extensions.emd': fake_extension}):
        emd_metrics = compute_sample_metrics(origin_pred, origin_pred[0], require_emd=True)
    check('emd_raw_mean_euclidean', close(emd_metrics['emd_raw'], 2.0))


# ---------------------------------------------------------------------------
# 3. artifact writers: CSV headers, aggregation rules, npz payload
# ---------------------------------------------------------------------------
def _row(taxonomy, model, view, metrics):
    return eval_artifacts.build_sample_row(
        run_id='run', split='test', epoch=3, taxonomy_id=taxonomy, model_id=model,
        view_id=view, checkpoint_path='checkpoints/epoch_003.pth',
        input_count=2048, prediction_count=2048, gt_count=16384,
        metrics=metrics, pointcloud_path='test/epoch_003/samples/x/sample.npz')


def test_artifacts():
    os.makedirs(TMP_ROOT, exist_ok=True)
    root = os.path.join(TMP_ROOT, 'artifacts')
    conventions_path = eval_artifacts.ensure_metric_conventions(root)
    with open(conventions_path, 'r', encoding='utf-8') as handle:
        conventions = json.load(handle)
    check('conventions_threshold', conventions['fscore_threshold'] == 0.01)
    check('conventions_strict', conventions['fscore_threshold_comparison'] == '<')
    check('conventions_no_center_shift', conventions['input_normalization']['center'] == [0.0, 0.0, 0.0])
    check('conventions_indices', 'int64' in conventions['input_sample_indices'])
    first_text = open(conventions_path, 'r', encoding='utf-8').read()
    eval_artifacts.ensure_metric_conventions(root, fscore_threshold=0.5)
    check('conventions_not_clobbered',
          open(conventions_path, 'r', encoding='utf-8').read() == first_text)

    values = {
        'cd_l1_raw': 0.25, 'cd_l2_raw': 0.5, 'fscore': 0.6,
        'precision': 0.5, 'recall': 0.75, 'emd_raw': None,
    }
    rows = [
        _row('A', 'm1', '00', values),
        _row('A', 'm2', '00', dict(values, cd_l1_raw=0.15, fscore=0.8)),
        _row('B', 'm1', '00', dict(values, cd_l1_raw=0.05, fscore=0.4)),
        _row('B', 'm2', '00', dict(values, cd_l1_raw=0.35, fscore=1.0)),
    ]
    sample_csv = eval_artifacts.write_sample_metrics_csv(root, 'test', 3, rows)
    with open(sample_csv, 'r', encoding='utf-8', newline='') as handle:
        reader = csv.DictReader(handle)
        header = reader.fieldnames
        parsed = list(reader)
    check('sample_header', header == eval_artifacts.SAMPLE_METRICS_FIELDS)
    check('sample_row_count', len(parsed) == 4)
    check('sample_emd_empty', parsed[0]['emd_raw'] == '')
    check('sample_checkpoint', parsed[0]['checkpoint_path'] == 'checkpoints/epoch_003.pth')

    summary = eval_artifacts.summarize_epoch(rows, 'run', 'test', 3)
    categories = [r for r in summary if r['aggregation'] == 'category']
    category_mean = [r for r in summary if r['aggregation'] == 'category_mean'][0]
    sample_mean = [r for r in summary if r['aggregation'] == 'sample_mean'][0]
    check('summary_category_rows', len(categories) == 2)
    check('summary_category_count', all(r['category_count'] == 1 for r in categories))
    check('summary_taxonomy_sorted', [r['taxonomy_id'] for r in categories] == ['A', 'B'])
    check('summary_emd_blank', category_mean['emd_raw'] is None and sample_mean['emd_raw'] is None)
    check('sample_mean_cdl1', close(sample_mean['cd_l1_raw'], (0.25 + 0.15 + 0.05 + 0.35) / 4))
    check('category_mean_cdl1', close(category_mean['cd_l1_raw'], ((0.25 + 0.15) / 2 + (0.05 + 0.35) / 2) / 2))
    check('category_mean_fscore_is_mean',
          close(category_mean['fscore'], ((0.6 + 0.8) / 2 + (0.4 + 1.0) / 2) / 2))
    check('sample_mean_category_count', sample_mean['category_count'] == 2)

    arrays = {
        'input': np.zeros((2048, 3), dtype=np.float32),
        'coarse': np.zeros((128, 3), dtype=np.float32),
        'prediction': np.zeros((2048, 3), dtype=np.float32),
        'gt': np.zeros((16384, 3), dtype=np.float32),
        'input_sample_indices': np.concatenate([np.arange(1800, dtype=np.int64),
                                                -np.ones(248, dtype=np.int64)]),
        'input_valid_mask': np.concatenate([np.ones(1800, dtype=bool), np.zeros(248, dtype=bool)]),
    }
    relpath = eval_artifacts.save_sample_npz(root, 'test', 3, 'A', 'm1', '00', arrays)
    check('npz_relpath', relpath == 'test/epoch_003/samples/A/m1__view_00/sample.npz')
    loaded = np.load(os.path.join(root, relpath.replace('/', os.sep)))
    check('npz_keys', sorted(loaded.files) == sorted(eval_artifacts.REQUIRED_SAMPLE_NPZ_KEYS))
    check('npz_mask_matches', np.array_equal(
        loaded['input_valid_mask'], loaded['input_sample_indices'] >= 0))
    check('npz_shapes', loaded['input'].shape == (2048, 3) and loaded['gt'].shape == (16384, 3))
    check('npz_dtypes', loaded['input'].dtype == np.float32 and
          loaded['input_sample_indices'].dtype == np.int64)
    check('format_none_empty', eval_artifacts.format_metric(None) == '')
    check('format_float', eval_artifacts.format_metric(0.5) == '0.5')


# ---------------------------------------------------------------------------
# 4. dataset determinism + validate() exports (requires generated smoke data)
# ---------------------------------------------------------------------------
def _dataset_config(subset):
    from easydict import EasyDict
    return EasyDict({
        'NAME': 'PCN',
        'CATEGORY_FILE_PATH': os.path.join('..', 'dev', 'pcn_smoke', 'PCN.json'),
        'N_POINTS': 16384,
        'N_RENDERINGS': 8,
        'CARS': False,
        'subset': subset,
        'seed': 0,
        'PARTIAL_POINTS_PATH': os.path.join('..', 'dev', 'pcn_smoke_data', '%s', 'partial', '%s', '%s', '%02d.pcd'),
        'COMPLETE_POINTS_PATH': os.path.join('..', 'dev', 'pcn_smoke_data', '%s', 'complete', '%s', '%s.pcd'),
    })


def test_dataset():
    if not os.path.exists(os.path.join('..', 'dev', 'pcn_smoke_data', 'val')):
        print('SKIP dataset test: run make_smoke_data.py first')
        return
    from datasets.PCNDataset import PCN
    first = PCN(_dataset_config('val'))
    second = PCN(_dataset_config('val'))
    for index in (0, 1):
        tax_a, model_a, (partial_a, gt_a, meta_a) = first[index]
        tax_b, model_b, (partial_b, gt_b, meta_b) = second[index]
        check('dataset_same_ids', (tax_a, model_a) == (tax_b, model_b))
        check('dataset_view_id', meta_a['view_id'] == '00')
        check('dataset_indices_equal', np.array_equal(
            meta_a['input_sample_indices'], meta_b['input_sample_indices']))
        check('dataset_partial_equal', np.array_equal(partial_a.numpy(), partial_b.numpy()))
        indices = meta_a['input_sample_indices']
        mask = meta_a['input_valid_mask']
        check('dataset_mask_matches', np.array_equal(mask, indices >= 0))
        check('dataset_shape', partial_a.shape == (2048, 3) and gt_a.shape == (16384, 3))

        from datasets.io import IO
        sample = first.file_list[index]
        raw = IO.get(sample['partial_path'][0]).astype(np.float32)
        valid = indices >= 0
        check('dataset_input_identity', np.allclose(partial_a.numpy()[valid], raw[indices[valid]]))

    train = PCN(_dataset_config('train'))
    _, _, (_, _, meta) = train[0]
    check('train_view_id_range', meta['view_id'] in ['%02d' % i for i in range(8)])


class _StubModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, partial):
        batch = partial.size(0)
        coarse = torch.full((batch, 128, 3), 0.1) + self.dummy * 0
        dense = torch.full((batch, 2048, 3), 0.2) + self.dummy * 0
        return (coarse, dense)


class _RecordingWriter(object):
    def __init__(self):
        self.scalars = []

    def add_scalar(self, tag, value, step):
        self.scalars.append((tag, float(value), int(step)))


def test_validate_exports():
    if not os.path.exists(os.path.join('..', 'dev', 'pcn_smoke_data', 'val')):
        print('SKIP validate test: run make_smoke_data.py first')
        return
    from easydict import EasyDict
    from tools import runner
    from datasets.PCNDataset import PCN
    from utils.metrics import ChamferDistanceL1, ChamferDistanceL2

    dataset = PCN(_dataset_config('val'))
    loader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    experiment_path = os.path.join(TMP_ROOT, 'exp')
    os.makedirs(experiment_path, exist_ok=True)
    args = type('Args', (), {})()
    args.experiment_path = experiment_path
    args.exp_name = 'unit_test_run'
    args.local_rank = 0
    args.use_gpu = False
    args.distributed = False
    args.save_val_pc = True
    config = EasyDict({'dataset': {'val': {'_base_': {
        'NAME': 'PCN', 'N_POINTS': 16384}}}, 'consider_metric': 'CDL1'})

    writer = _RecordingWriter()
    metrics = runner.validate(_StubModel(), loader, 0, ChamferDistanceL1(),
                              ChamferDistanceL2(), writer, args, config, logger=None)
    check('validate_returns_metrics', isinstance(metrics, Metrics))

    epoch_dir = os.path.join(experiment_path, 'artifacts', 'val', 'epoch_000')
    with open(os.path.join(epoch_dir, 'sample_metrics.csv'), 'r', encoding='utf-8', newline='') as handle:
        rows = list(csv.DictReader(handle))
    check('validate_rows', len(rows) == len(dataset))
    check('validate_npz_saved', all(row['pointcloud_path'] for row in rows))
    check('validate_emd_empty', all(row['emd_raw'] == '' for row in rows))
    tags = [tag for tag, _, _ in writer.scalars]
    check('validate_no_emd_curve', 'Metric/EMDistance' not in tags, tags)
    check('validate_has_fscore_curve', 'Metric/F-Score' in tags)

    with open(os.path.join(epoch_dir, 'metric_summary.csv'), 'r', encoding='utf-8', newline='') as handle:
        summary = list(csv.DictReader(handle))
    check('validate_summary_aggregations',
          sorted(set(row['aggregation'] for row in summary)) == ['category', 'category_mean', 'sample_mean'])


def main():
    torch.manual_seed(0)
    test_sampling()
    test_metrics()
    test_artifacts()
    test_dataset()
    test_validate_exports()
    print('\nALL UNIT TESTS PASSED (%d checks)' % len(PASSED))


if __name__ == '__main__':
    main()
