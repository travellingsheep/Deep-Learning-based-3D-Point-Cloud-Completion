"""CPU placeholder for the compiled ``gridding_distance`` CUDA extension.

``extensions/gridding_loss/__init__.py`` imports this module at import time.
The CPU smoke test only exercises the PCN model, so the module merely has to
exist.
"""


def forward(*args, **kwargs):  # pragma: no cover - CUDA only
    raise NotImplementedError(
        'gridding_distance is a CUDA extension and is not built here.')


def backward(*args, **kwargs):  # pragma: no cover - CUDA only
    raise NotImplementedError(
        'gridding_distance is a CUDA extension and is not built here.')
