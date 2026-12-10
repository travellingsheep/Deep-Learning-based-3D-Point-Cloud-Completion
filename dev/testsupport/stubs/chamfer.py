"""CPU stand-in for the compiled ``chamfer`` CUDA extension.

``PoinTr/extensions/chamfer_dist/__init__.py`` does ``import chamfer`` at import
time.  On a CPU-only machine that import fails, so the smoke tests prepend the
``stubs`` directory to ``PYTHONPATH`` to make the package importable.

The implementation is exact (brute-force nearest neighbour), so it can be used
for *train-time* losses as well as import-only shims: ``forward`` returns squared
distances and ``backward`` is the analytic gradient with respect to both point
sets. It is O(B*N*M) and far slower than the CUDA kernel, so it is only meant
for smoke tests and unit tests.
"""

import torch


def forward(xyz1, xyz2):
    """Return (dist1, dist2, idx1, idx2) with *squared* Euclidean distances."""
    dist = torch.cdist(xyz1, xyz2, p=2) ** 2
    dist1, idx1 = dist.min(dim=2)
    dist2, idx2 = dist.min(dim=1)
    return dist1, dist2, idx1, idx2


def backward(xyz1, xyz2, idx1, idx2, grad_dist1, grad_dist2):
    # d(dist1_i)/d(xyz1_i) = 2 * (xyz1_i - xyz2[idx1_i])
    neighbor1 = torch.gather(xyz2, 1, idx1.unsqueeze(-1).expand(-1, -1, 3))
    neighbor2 = torch.gather(xyz1, 1, idx2.unsqueeze(-1).expand(-1, -1, 3))
    grad_xyz1 = 2.0 * (xyz1 - neighbor1) * grad_dist1.unsqueeze(-1)
    grad_xyz2 = 2.0 * (xyz2 - neighbor2) * grad_dist2.unsqueeze(-1)
    return grad_xyz1, grad_xyz2
