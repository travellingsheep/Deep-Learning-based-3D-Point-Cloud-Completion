"""Point filtering used by the official PoinTr evaluation CD metrics."""

CHAMFER_ZERO_FILTER = 'coordinate_sum_not_zero'


def filter_chamfer_points(points):
    """Keep x+y+z != 0, including the official rule's non-origin exclusions.

    Accept a float32 NumPy array or torch tensor with shape (N, 3).
    This rule is for evaluation CD only, not training or F-score/EMD.
    """
    filtered = points[points.sum(-1) != 0]
    if len(filtered) == 0:
        raise ValueError('No points remain after the CD coordinate-sum filter.')
    return filtered
