"""CPU stand-in for the compiled ``chamfer`` CUDA extension.

``PoinTr/extensions/chamfer_dist/__init__.py`` does ``import chamfer`` at import
time.  On a CPU-only machine that import fails, so the smoke tests prepend this
directory to ``PYTHONPATH`` to make the package importable.  ``forward`` is a
straight ``cdist`` implementation; ``backward`` is intentionally unimplemented
because the smoke test replaces ``model.get_loss`` with a pure-torch loss.
"""

import torch


def forward(xyz1, xyz2):
    """Return (dist1, dist2, idx1, idx2) with *squared* Euclidean distances."""
    dist = torch.cdist(xyz1, xyz2, p=2) ** 2
    dist1, idx1 = dist.min(dim=2)
    dist2, idx2 = dist.min(dim=1)
    return dist1, dist2, idx1, idx2


def backward(xyz1, xyz2, idx1, idx2, grad_dist1, grad_dist2):  # pragma: no cover
    raise NotImplementedError('chamfer.backward is CUDA only; smoke tests use torch losses.')
