"""CPU placeholder for the compiled ``gridding`` CUDA extension.

``extensions/gridding/__init__.py`` imports this module when the ``models``
package is imported.  The CPU smoke test never runs GRNet, so only the module
needs to exist.
"""


def forward(*args, **kwargs):  # pragma: no cover - CUDA only
    raise NotImplementedError('gridding is a CUDA extension and is not built here.')


def backward(*args, **kwargs):  # pragma: no cover - CUDA only
    raise NotImplementedError('gridding is a CUDA extension and is not built here.')
