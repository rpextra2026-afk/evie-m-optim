"""Exact minimization hypervolume and seedwise front diagnostics."""
import numpy as np


def nondominated(points):
    points = np.asarray(points, dtype=float)
    if not len(points):
        return points
    if not np.isfinite(points).all():
        raise ValueError("Front contains nonfinite points")
    dominates = (points[:, None, :] <= points[None, :, :]).all(2)
    dominates &= (points[:, None, :] < points[None, :, :]).any(2)
    return np.unique(points[~dominates.any(0)], axis=0)


def volume(points, reference):
    """Union of bounded boxes using recursive coordinate slicing (K=2 or K=3)."""
    reference = np.asarray(reference, dtype=float)
    points = np.asarray(points, dtype=float).reshape(-1, len(reference))
    if not len(points):
        return 0.
    if not np.isfinite(points).all() or not np.isfinite(reference).all():
        raise ValueError("Hypervolume requires finite points and reference")
    points = points[(points < reference).all(1)]
    if not len(points):
        return 0.
    if len(reference) == 1:
        return float(reference[0] - points.min())
    front = nondominated(points)
    starts = np.unique(front[:, 0])
    ends = np.r_[starts[1:], reference[0]]
    return sum(float(b-a) * volume(front[front[:, 0] <= a, 1:], reference[1:])
               for a, b in zip(starts, ends))


def normalized_hv(points, reference):
    reference = np.asarray(reference, dtype=float)
    if (reference <= 0).any() or (np.asarray(points) < 0).any():
        raise ValueError("Normalized loss hypervolume requires nonnegative objectives and positive reference")
    return volume(np.asarray(points) / reference, np.ones_like(reference))


def distances(front, target):
    if not len(front) or not len(target):
        return {"igd_plus": None, "epsilon": None, "coverage": None}
    differences = front[:, None, :] - target[None, :, :]
    directed = np.maximum(0, differences)
    return dict(igd_plus=float(np.linalg.norm(directed, axis=2).min(0).mean()),
                epsilon=float(differences.max(2).min(0).max()),
                coverage=float((differences <= 0).all(2).any(0).mean()))


def self_test():
    assert np.isclose(volume([[1, 3], [3, 1], [4, 4]], [5, 5]), 12.)
    assert np.isclose(volume([[1, 1, 2], [2, 1, 1]], [3, 3, 3]), 6.)
    assert np.isclose(normalized_hv([[0.5, 0.5]], [1, 1]), .25)
    assert volume([[1, 0], [2, 0]], [1, 1]) == 0.
    assert distances(np.array([[.1, .2]]), np.array([[.2, .3]]))["coverage"] == 1.
    assert np.isclose(distances(np.array([[.3, .4]]), np.array([[.2, .3]]))["epsilon"], .1)
