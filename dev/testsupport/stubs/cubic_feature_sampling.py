"""CPU placeholder for the compiled ``cubic_feature_sampling`` CUDA extension.

``extensions/cubic_feature_sampling/__init__.py`` imports this module at import
time.  The CPU smoke test only exercises the PCN model, so the module merely
has to exist.
"""


def forward(*args, **kwargs):  # pragma: no cover - CUDA only
    raise NotImplementedError(
        'cubic_feature_sampling is a CUDA extension and is not built here.')


def backward(*args, **kwargs):  # pragma: no cover - CUDA only
    raise NotImplementedError(
        'cubic_feature_sampling is a CUDA extension and is not built here.')
