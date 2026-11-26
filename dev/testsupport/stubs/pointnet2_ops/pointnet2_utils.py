"""CPU placeholder for the compiled ``pointnet2_ops`` extension.

Only the symbol names are needed so that ``utils.misc`` and the model package
can be imported on a machine without the CUDA build. The PCN training /
evaluation path used by the smoke test never calls these functions.
"""


def _unavailable(name):
    def _raise(*args, **kwargs):  # pragma: no cover - CUDA only
        raise NotImplementedError(
            'pointnet2_ops.%s is a CUDA extension; install pointnet2_ops to '
            'use it.' % name)
    _raise.__name__ = name
    return _raise


def furthest_point_sample(points, npoint):  # pragma: no cover - CUDA only
    raise NotImplementedError(
        'pointnet2_ops.furthest_point_sample is a CUDA extension; '
        'install pointnet2_ops to use FPS sampling.'
    )


def gather_operation(features, idx):  # pragma: no cover - CUDA only
    raise NotImplementedError('pointnet2_ops is not available on this machine.')


def __getattr__(name):
    """Resolve any other compiled symbol lazily (ball_query, three_nn, ...)."""
    if name.startswith('__'):
        raise AttributeError(name)
    return _unavailable(name)
