"""Regression tests for filtered CD and unchanged full-cloud metrics.

Run from the project root: python dev/testsupport/test_cd_filter.py
"""

import csv
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / 'PoinTr'))
sys.path.insert(0, str(PROJECT / 'PoinTr/tools'))
from utils import eval_artifacts
from utils.metrics import Metrics, compute_sample_metrics
from render_artifacts import compute_local_error_arrays, render_artifacts
from recompute_cd import recompute_cd


def reference(prediction, gt, filtered_cd=True):
    prediction = np.asarray(prediction, dtype=np.float32)
    gt = np.asarray(gt, dtype=np.float32)
    distances = np.linalg.norm(prediction[:, None, :].astype(np.float64) - gt[None, :, :], axis=2)
    pred_distance, gt_distance = distances.min(axis=1), distances.min(axis=0)
    precision = float((pred_distance < 0.01).mean())
    recall = float((gt_distance < 0.01).mean())
    if filtered_cd:
        distances = distances[prediction.sum(axis=1) != 0][:, gt.sum(axis=1) != 0]
    return {
        'cd_l1_raw': float((distances.min(axis=1).mean() + distances.min(axis=0).mean()) / 2),
        'cd_l2_raw': float((distances.min(axis=1) ** 2).mean() + (distances.min(axis=0) ** 2).mean()),
        'precision': precision,
        'recall': recall,
        'fscore': 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
    }


def read_csv(path):
    with path.open(encoding='utf-8', newline='') as handle:
        return list(csv.DictReader(handle))


class TestCDFilter(unittest.TestCase):
    def setUp(self):
        self.prediction = np.array([[0, 0, 0], [1, -1, 0], [1, 1, 1], [2, 1, 1]], np.float32)
        self.gt = np.array([[0, 0, 0], [2, -2, 0], [1, 1, 1], [3, 1, 1]], np.float32)

    def test_online_offline_match_independent_reference(self):
        expected = reference(self.prediction, self.gt)
        online = compute_sample_metrics(torch.from_numpy(self.prediction), torch.from_numpy(self.gt))
        arrays, offline = compute_local_error_arrays(self.prediction, self.gt)
        for field, value in expected.items():
            self.assertAlmostEqual(online[field], value, places=6)
            self.assertAlmostEqual(offline[field], value, places=10)
        self.assertEqual(len(arrays['pred_to_gt_distance']), 4)
        self.assertEqual(len(arrays['gt_to_pred_distance']), 4)
        self.assertEqual(arrays['pred_to_gt_distance'][0], 0.0)
        self.assertTrue(arrays['pred_hit_mask'][0])
        self.assertNotEqual(expected['cd_l2_raw'], reference(self.prediction, self.gt, False)['cd_l2_raw'])

    def test_batch_and_emd_keep_original_points(self):
        pred = torch.from_numpy(np.stack([self.prediction, self.prediction]))
        gt = torch.from_numpy(np.stack([self.gt, self.gt]))
        values = Metrics.get(pred, gt)
        expected = reference(self.prediction, self.gt)
        self.assertAlmostEqual(values[1].item(), expected['cd_l1_raw'] * 1000, places=4)
        with patch('utils.metrics.compute_emd_raw', return_value=0.123) as emd:
            metrics = compute_sample_metrics(pred[0], gt[0], require_emd=True)
            self.assertEqual(metrics['emd_raw'], 0.123)
            self.assertTrue(torch.equal(emd.call_args.args[0], pred[0]))
            self.assertTrue(torch.equal(emd.call_args.args[1], gt[0]))

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA is unavailable')
    def test_official_cuda_chamfer(self):
        from extensions.chamfer_dist import ChamferDistanceL1, ChamferDistanceL2
        pred = torch.from_numpy(self.prediction).unsqueeze(0).cuda()
        gt = torch.from_numpy(self.gt).unsqueeze(0).cuda()
        ours = compute_sample_metrics(pred, gt)
        self.assertAlmostEqual(ours['cd_l1_raw'], ChamferDistanceL1(ignore_zeros=True)(pred, gt).item(), places=6)
        self.assertAlmostEqual(ours['cd_l2_raw'], ChamferDistanceL2(ignore_zeros=True)(pred, gt).item(), places=6)

    def test_recompute_and_reselect_without_changing_other_values(self):
        scratch = PROJECT / 'dev/_tmp'
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as directory:
            root = Path(directory)
            old_conventions = {'schema_version': 1, 'fscore_threshold': 0.01, 'custom': 'preserve'}
            conventions_path = root / 'metric_conventions.json'
            conventions_path.write_text(json.dumps(old_conventions), encoding='utf-8')
            original_conventions = conventions_path.read_bytes()
            rows = []
            hashes = {}
            for index in range(4):
                prediction = self.prediction.copy()
                prediction[-1, 0] += index / 10
                old_metrics = reference(prediction, self.gt, False)
                old_metrics['emd_raw'] = 0.123 + index / 10
                arrays = dict(input=prediction[:2], coarse=prediction, prediction=prediction,
                              gt=self.gt, input_sample_indices=np.arange(2, dtype=np.int64),
                              input_valid_mask=np.ones(2, dtype=bool))
                relative = eval_artifacts.save_sample_npz(str(root), 'test', 3, 'A', str(index), '00', arrays)
                hashes[relative] = hashlib.sha256((root / relative).read_bytes()).hexdigest()
                rows.append(eval_artifacts.build_sample_row(
                    'run', 'test', 3, 'A', str(index), '00', 'weight.pth', 2, 4, 4,
                    old_metrics, pointcloud_path=relative))
            eval_artifacts.write_sample_metrics_csv(str(root), 'test', 3, rows)
            eval_artifacts.write_metric_summary_csv(str(root), 'test', 3, rows, 'run')
            eval_dir = root / 'test/epoch_003'
            sample_path = eval_dir / 'sample_metrics.csv'
            before = read_csv(sample_path)
            summary_path = eval_dir / 'metric_summary.csv'
            before_summary = read_csv(summary_path)
            recompute_cd(root, 'test', 3)
            after = read_csv(sample_path)
            for old, new in zip(before, after):
                for field in old:
                    if field not in ('cd_l1_raw', 'cd_l2_raw'):
                        self.assertEqual(old[field], new[field])
            after_summary = read_csv(summary_path)
            for old, new in zip(before_summary, after_summary):
                for field in old:
                    if field not in ('cd_l1_raw', 'cd_l2_raw'):
                        self.assertEqual(old[field], new[field])
            self.assertEqual(conventions_path.read_bytes(), original_conventions)
            self.assertEqual(json.loads((eval_dir / 'metric_conventions.json').read_text())['custom'], 'preserve')
            for relative, digest in hashes.items():
                self.assertEqual(hashlib.sha256((root / relative).read_bytes()).hexdigest(), digest)
            render_artifacts(root, 'test', 3, count_per_group=1)
            self.assertEqual(len(list((eval_dir / 'images').glob('*.png'))), 4)
            # Reverse the ranking to exercise stale image references and cleanup.
            latest = read_csv(sample_path)
            latest[1]['cd_l1_raw'] = '-1'
            eval_artifacts.write_csv(str(sample_path), list(latest[0]), latest)
            with patch('render_artifacts.verify_metrics_match'):
                render_artifacts(root, 'test', 3, count_per_group=1)
            final = read_csv(sample_path)
            self.assertEqual(sum(bool(row['triptych_path']) for row in final), 2)
            self.assertEqual(len(list((eval_dir / 'images').glob('*.png'))), 4)


if __name__ == '__main__':
    unittest.main()
