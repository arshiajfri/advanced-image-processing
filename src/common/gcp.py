"""Shared ground-control-point (GCP) train/test split for item 4.

The assignment requires ~67% of control points to build each geometric
model (GCPs) and the remaining ~33% held out as Independent Check
Points (ICPs) to report each model's accuracy. The split is seeded so
it is reproducible and identical across the 2D and 3D scripts.
"""

import numpy as np


def split_control_points(points, train_fraction=0.67, seed=42):
    """Randomly (but reproducibly) split points into GCP/ICP sets.

    Args:
        points: DataFrame with a "No" column and one row per point.
        train_fraction: Fraction of points used as GCPs (model fitting).
        seed: RNG seed, so the same split is produced every run.

    Returns:
        (gcp_points, icp_points), each sorted by "No".
    """
    rng = np.random.default_rng(seed)
    n = len(points)
    n_train = round(n * train_fraction)

    shuffled_idx = rng.permutation(n)
    train_idx, test_idx = shuffled_idx[:n_train], shuffled_idx[n_train:]

    gcp_points = points.iloc[train_idx].sort_values("No").reset_index(drop=True)
    icp_points = points.iloc[test_idx].sort_values("No").reset_index(drop=True)
    return gcp_points, icp_points
