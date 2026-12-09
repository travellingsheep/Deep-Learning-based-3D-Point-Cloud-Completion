# -*- coding: utf-8 -*-
# @Author: Haozhe Xie
# @Date:   2019-08-08 14:31:30
# @Last Modified by:   Haozhe Xie
# @Last Modified time: 2020-05-25 09:13:32
# @Email:  cshzxie@gmail.com

"""Evaluation metrics for point cloud completion.

The public ``Metrics`` interface is kept backwards compatible with the
training loop (``Metrics.names()``, ``Metrics.get()``, ``better_than`` ...),
with the following evaluation conventions:

* Chamfer distances are Euclidean (not squared) for L1 and squared for L2,
  taking the bidirectional average for L1 and sum for L2.
* Precision / recall / F-score use a strict ``d < threshold`` comparison.
* CD-L1/CD-L2 keep only points with x+y+z != 0 in prediction and GT,
  matching the official PoinTr evaluation rule.
* Precision, recall, F-score and EMD use the complete point sets.
* Differentiable training losses in ``extensions/chamfer_dist`` are unchanged.

Distances are evaluated in row chunks with ``torch.cdist`` so a 16384 x 16384
distance matrix (1 GB in float32) is never materialised.
"""

import logging
import torch

from .chamfer import filter_chamfer_points

DEFAULT_FSCORE_THRESHOLD = 0.01
DEFAULT_EMD_EPS = 0.005
DEFAULT_EMD_ITERATIONS = 100
DISTANCE_CHUNK_SIZE = 1024

RAW_METRIC_NAMES = ['cd_l1_raw', 'cd_l2_raw', 'fscore', 'precision', 'recall']


def _as_point_cloud(points):
    """Normalise a prediction to a contiguous (N, 3) float tensor."""
    if points.dim() == 3:
        if points.size(0) != 1:
            raise ValueError('Expected a single point cloud, got batch size %d' % points.size(0))
        points = points[0]
    if points.dim() != 2 or points.size(1) < 3:
        raise ValueError('Expected a (N, 3) point cloud, got %s' % (tuple(points.shape),))
    return points[:, :3].detach().float().contiguous()


def _min_euclidean_distances(query, reference, chunk_size=DISTANCE_CHUNK_SIZE):
    """For every point in ``query`` return the Euclidean distance to its
    nearest neighbour in ``reference``."""
    num_query = query.size(0)
    distances = torch.empty(num_query, dtype=torch.float32, device=query.device)
    for start in range(0, num_query, chunk_size):
        end = min(start + chunk_size, num_query)
        chunk = torch.cdist(query[start:end], reference, p=2)
        distances[start:end] = chunk.min(dim=1).values
    return distances


def nearest_neighbors(query, reference, chunk_size=DISTANCE_CHUNK_SIZE):
    """Return the nearest neighbour distance and index for each query point.

    The indices are returned as int64 indices into ``reference``; this is the
    same correspondence used by ``tools/render_artifacts.py`` when it draws
    the error maps, so both sides agree by construction.
    """
    num_query = query.size(0)
    distances = torch.empty(num_query, dtype=torch.float32, device=query.device)
    indices = torch.empty(num_query, dtype=torch.int64, device=query.device)
    for start in range(0, num_query, chunk_size):
        end = min(start + chunk_size, num_query)
        chunk = torch.cdist(query[start:end], reference, p=2)
        values, argmin = chunk.min(dim=1)
        distances[start:end] = values
        indices[start:end] = argmin
    return distances, indices


def compute_emd_raw(prediction, gt, eps=DEFAULT_EMD_EPS, iterations=DEFAULT_EMD_ITERATIONS):
    """Optional Earth Mover's distance, kept unavailable unless requested.

    The CUDA extension is imported lazily so the rest of the evaluation code
    runs on machines without the compiled extension.
    """
    try:
        from extensions.emd import emd_module as emd
    except ImportError as exc:  # pragma: no cover - depends on the local build
        raise RuntimeError(
            'EMD was requested but extensions.emd is not available in this '
            'environment: %s' % exc
        )
    # The CUDA extension expects a batch, even for a single point cloud.
    prediction = _as_point_cloud(prediction).unsqueeze(0)
    gt = _as_point_cloud(gt).unsqueeze(0)
    with torch.no_grad():
        distance, _ = emd.emdModule()(prediction, gt, eps, iterations)
        return float(torch.mean(torch.sqrt(distance)).item())


def _chamfer_values(pred_to_gt, gt_to_pred):
    return {
        'cd_l1_raw': float((pred_to_gt.mean() + gt_to_pred.mean()).item() / 2.0),
        'cd_l2_raw': float((pred_to_gt.pow(2).mean() + gt_to_pred.pow(2).mean()).item()),
    }


def compute_chamfer_metrics(prediction, gt):
    """Compute only the two raw CD metrics with the official zero filter."""
    prediction = filter_chamfer_points(_as_point_cloud(prediction))
    gt = filter_chamfer_points(_as_point_cloud(gt))
    return _chamfer_values(
        _min_euclidean_distances(prediction, gt),
        _min_euclidean_distances(gt, prediction))


def compute_sample_metrics(prediction, gt, threshold=DEFAULT_FSCORE_THRESHOLD, require_emd=False):
    """Compute the raw (unscaled) metrics for a single sample pair.

    Returns a dict with ``cd_l1_raw``, ``cd_l2_raw``, ``fscore``,
    ``precision``, ``recall`` and, when ``require_emd`` is true,
    ``emd_raw``. All values are plain Python floats.
    """
    prediction = _as_point_cloud(prediction)
    gt = _as_point_cloud(gt)
    if prediction.numel() == 0 or gt.numel() == 0:
        raise ValueError('Cannot evaluate empty point clouds.')

    pred_to_gt = _min_euclidean_distances(prediction, gt)
    gt_to_pred = _min_euclidean_distances(gt, prediction)

    cd_prediction = filter_chamfer_points(prediction)
    cd_gt = filter_chamfer_points(gt)
    if len(cd_prediction) == len(prediction) and len(cd_gt) == len(gt):
        cd_metrics = _chamfer_values(pred_to_gt, gt_to_pred)
    else:
        cd_metrics = _chamfer_values(
            _min_euclidean_distances(cd_prediction, cd_gt),
            _min_euclidean_distances(cd_gt, cd_prediction))

    precision = (pred_to_gt < threshold).float().mean().item()
    recall = (gt_to_pred < threshold).float().mean().item()
    if precision + recall > 0:
        fscore = 2.0 * precision * recall / (precision + recall)
    else:
        fscore = 0.0

    metrics = {
        **cd_metrics,
        'fscore': float(fscore),
        'precision': float(precision),
        'recall': float(recall),
    }
    if require_emd:
        metrics['emd_raw'] = compute_emd_raw(prediction, gt)
    return metrics


class _ChamferBase(object):
    """Torch-only replacement for the CUDA chamfer extensions.

    Only the forward value is needed for evaluation; training still uses the
    differentiable extension through ``models/*.get_loss``.
    """

    def __call__(self, prediction, gt):
        prediction = prediction.detach().float()
        gt = gt.detach().float()
        values = [self._sample_value(prediction[i], gt[i]) for i in range(prediction.size(0))]
        return torch.tensor(sum(values) / len(values), device=prediction.device)

    def _sample_value(self, prediction, gt):
        raise NotImplementedError


class ChamferDistanceL1(_ChamferBase):
    def _sample_value(self, prediction, gt):
        return _chamfer_values(
            _min_euclidean_distances(prediction, gt),
            _min_euclidean_distances(gt, prediction))['cd_l1_raw']


class ChamferDistanceL2(_ChamferBase):
    def _sample_value(self, prediction, gt):
        return _chamfer_values(
            _min_euclidean_distances(prediction, gt),
            _min_euclidean_distances(gt, prediction))['cd_l2_raw']


class Metrics(object):
    ITEMS = [{
        'name': 'F-Score',
        'enabled': True,
        'eval_func': 'cls._get_f_score',
        'is_greater_better': True,
        'init_value': 0
    }, {
        'name': 'CDL1',
        'enabled': True,
        'eval_func': 'cls._get_chamfer_distancel1',
        'is_greater_better': False,
        'init_value': 32767
    }, {
        'name': 'CDL2',
        'enabled': True,
        'eval_func': 'cls._get_chamfer_distancel2',
        'is_greater_better': False,
        'init_value': 32767
    }, {
        'name': 'EMDistance',
        'enabled': True,
        'eval_func': 'cls._get_emd_distance',
        'is_greater_better': False,
        'init_value': 32767
    }]

    @classmethod
    def get(cls, pred, gt, require_emd=False, threshold=DEFAULT_FSCORE_THRESHOLD):
        """Return the legacy scaled metric values as a list of tensors.

        Order matches ``Metrics.names()``: [F-Score, CDL1, CDL2, EMDisance].
        CDL1/CDL2/EMD are multiplied by 1000 for display compatibility only;
        the artifacts always use the raw values from
        :func:`compute_sample_metrics`.
        """
        pred = pred.detach().float()
        gt = gt.detach().float()
        if pred.dim() == 2:
            pred = pred.unsqueeze(0)
        if gt.dim() == 2:
            gt = gt.unsqueeze(0)
        if pred.size(0) != gt.size(0):
            raise ValueError('prediction and gt batch sizes differ: %d vs %d' % (pred.size(0), gt.size(0)))
        f_score, cdl1, cdl2, emd = [], [], [], []
        for idx in range(pred.size(0)):
            sample_metrics = compute_sample_metrics(
                pred[idx], gt[idx], threshold=threshold, require_emd=require_emd)
            f_score.append(sample_metrics['fscore'])
            cdl1.append(sample_metrics['cd_l1_raw'])
            cdl2.append(sample_metrics['cd_l2_raw'])
            if require_emd:
                emd.append(sample_metrics['emd_raw'])
        device = gt.device
        values = [
            torch.tensor(sum(f_score) / len(f_score), device=device),
            torch.tensor(sum(cdl1) / len(cdl1) * 1000.0, device=device),
            torch.tensor(sum(cdl2) / len(cdl2) * 1000.0, device=device),
        ]
        if require_emd:
            values.append(torch.tensor(sum(emd) / len(emd) * 1000.0, device=device))
        else:
            values.append(torch.tensor(0., device=device))
        return values

    @classmethod
    def items(cls):
        return [i for i in cls.ITEMS if i['enabled']]

    @classmethod
    def names(cls):
        _items = cls.items()
        return [i['name'] for i in _items]

    @classmethod
    def _get_f_score(cls, pred, gt, th=DEFAULT_FSCORE_THRESHOLD):
        sample_metrics = compute_sample_metrics(pred, gt, threshold=th)
        return torch.tensor(sample_metrics['fscore'], device=gt.device)

    @classmethod
    def _get_chamfer_distancel1(cls, pred, gt):
        return torch.tensor(compute_chamfer_metrics(pred, gt)['cd_l1_raw'] * 1000,
                            device=gt.device)

    @classmethod
    def _get_chamfer_distancel2(cls, pred, gt):
        return torch.tensor(compute_chamfer_metrics(pred, gt)['cd_l2_raw'] * 1000,
                            device=gt.device)

    @classmethod
    def _get_emd_distance(cls, pred, gt, eps=DEFAULT_EMD_EPS, iterations=DEFAULT_EMD_ITERATIONS):
        return torch.tensor(compute_emd_raw(pred, gt, eps, iterations) * 1000, device=gt.device)

    def __init__(self, metric_name, values):
        self._items = Metrics.items()
        self._values = [item['init_value'] for item in self._items]
        self.metric_name = metric_name

        if type(values).__name__ == 'list':
            self._values = values
        elif type(values).__name__ == 'dict':
            metric_indexes = {}
            for idx, item in enumerate(self._items):
                item_name = item['name']
                metric_indexes[item_name] = idx
            for k, v in values.items():
                if k not in metric_indexes:
                    logging.warn('Ignore Metric[Name=%s] due to disability.' % k)
                    continue
                self._values[metric_indexes[k]] = v
        else:
            raise Exception('Unsupported value type: %s' % type(values))

    def state_dict(self):
        _dict = dict()
        for i in range(len(self._items)):
            item = self._items[i]['name']
            value = self._values[i]
            _dict[item] = value

        return _dict

    def __repr__(self):
        return str(self.state_dict())

    def better_than(self, other):
        if other is None:
            return True

        _index = -1
        for i, _item in enumerate(self._items):
            if _item['name'] == self.metric_name:
                _index = i
                break
        if _index == -1:
            raise Exception('Invalid metric name to compare.')

        _metric = self._items[_index]
        _value = self._values[_index]
        other_value = other._values[_index]
        return _value > other_value if _metric['is_greater_better'] else _value < other_value
