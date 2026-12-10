"""Pure-PyTorch stand-in for the compiled ``pointnet2_ops`` extension.

``utils/misc.py`` and ``models/Transformer_utils.py`` import this at module load
time, and AdaPoinTr's FPS sampling / graph KNN actually *call* it, so on a
CPU-only machine the functions that AdaPoinTr needs are implemented here:

- ``furthest_point_sample(xyz, npoint) -> idx`` (greedy, deterministic)
- ``gather_operation(features, idx) -> gathered``
- ``three_nn(xyz, new_xyz)`` / ``three_interpolate(features, idx, weight)``
- ``grouping_operation(features, idx)``

Everything else (``ball_query``, ``query_ball_point`` ...) exists only so that
modules importing it (SnowFlakeNet, GRNet) can be imported; calling such a
function raises ``NotImplementedError``.

Note: the CUDA FPS seeds its loop differently; this implementation starts from
index 0 of every sample. It is only used for CPU smoke tests and unit tests.
"""

import torch

__all__ = [
    'furthest_point_sample',
    'gather_operation',
    'grouping_operation',
    'three_nn',
    'three_interpolate',
    'ball_query',
    'query_ball_point',
]


def furthest_point_sample(points, npoint):
    """Greedy farthest-point sampling, returning indices of shape [B, npoint]."""
    if points.dim() != 3:
        raise ValueError('points must be [B, N, 3]')
    batch_size, num_points, _ = points.shape
    if npoint > num_points:
        raise ValueError('npoint exceeds the number of input points')
    device = points.device
    centroids = torch.zeros(batch_size, npoint, dtype=torch.long, device=device)
    distance = torch.full((batch_size, num_points), 1e10, device=device)
    farthest = torch.zeros(batch_size, dtype=torch.long, device=device)
    batch_indices = torch.arange(batch_size, dtype=torch.long, device=device)
    for i in range(npoint):
        centroids[:, i] = farthest
        centroid = points[batch_indices, farthest, :].view(batch_size, 1, 3)
        dist = torch.sum((points - centroid) ** 2, dim=-1)
        mask = dist < distance
        distance[mask] = dist[mask]
        farthest = torch.max(distance, dim=-1)[1]
    return centroids


def gather_operation(features, idx):
    """Gather per-point features by index: [B, C, N] + [B, S] -> [B, C, S]."""
    if features.dim() == 3:
        gathered = torch.gather(features, 2, idx.unsqueeze(1).expand(-1, features.shape[1], -1))
        return gathered.contiguous()
    raise ValueError('gather_operation expects [B, C, N] features')


def grouping_operation(features, idx):
    """Gather neighbourhoods: [B, C, N] + [B, N, S] -> [B, C, N, S]."""
    if features.dim() == 3:
        gathered = torch.gather(features, 2, idx.reshape(features.shape[0], 1, -1))
        return gathered.reshape(features.shape[0], features.shape[1], idx.shape[1],
                                idx.shape[2]).contiguous()
    raise ValueError('grouping_operation expects [B, C, N] features')


def three_nn(xyz, new_xyz):
    """Three nearest neighbours and their (Euclidean) distances."""
    dist = torch.cdist(new_xyz, xyz)  # [B, M, N]
    distance, idx = torch.topk(dist, 3, dim=2, largest=False)
    return distance, idx.long()


def three_interpolate(features, idx, weight):
    """Interpolate [B, C, N] features at [B, M, 3] indices with weights [B, M, 3]."""
    if features.dim() != 3:
        raise ValueError('three_interpolate expects [B, C, N] features')
    gathered = torch.gather(features, 2, idx.reshape(idx.shape[0], 1, -1))
    gathered = gathered.reshape(features.shape[0], features.shape[1], idx.shape[1], 3)
    interpolated = (gathered * weight.unsqueeze(1)).sum(dim=-1)
    return interpolated.contiguous()


def _unavailable(name):
    def _raise(*args, **kwargs):
        raise NotImplementedError(
            'pointnet2_ops.%s is a CUDA extension; install pointnet2_ops to '
            'use it.' % name)
    _raise.__name__ = name
    return _raise


ball_query = _unavailable('ball_query')
query_ball_point = _unavailable('query_ball_point')


def __getattr__(name):
    """Resolve any other compiled symbol lazily (grid_subsampling, ...)."""
    if name.startswith('__'):
        raise AttributeError(name)
    return _unavailable(name)
