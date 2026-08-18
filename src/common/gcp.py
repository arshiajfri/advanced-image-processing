"""Reproducible Ground Control Point (GCP) / Independent Check Point (ICP) split.

Photogrammetric accuracy assessment (item 4) requires fitting each
geometric-correction model on one subset of the surveyed control
points (the GCPs) and reporting its accuracy against a *disjoint*
subset it never saw during fitting (the ICPs) -- otherwise the
reported RMSE only measures how well the model memorized its own
training data, not how well it generalizes. This module centralizes
that split so both the 2D and 3D geometric-correction scripts use
the identical partition of points, and so the partition is
deterministic (seeded) rather than silently changing between runs.
"""

import numpy as np


def split_control_points(points, train_fraction=0.67, seed=42):
    """Split surveyed control points into a GCP (fit) set and an ICP (test) set.

    The split is performed by shuffling point indices with a seeded
    NumPy random generator and slicing the shuffled order -- this
    keeps the partition reproducible across runs and across scripts
    without persisting any state to disk.

    Args:
        points: A pandas DataFrame with one row per surveyed point and
            at least a "No" (point ID) column.
        train_fraction: Fraction of points assigned to the GCP
            (model-fitting) set; the remainder becomes the ICP
            (independent accuracy check) set. The assignment spec
            calls for approximately 0.67 (67%).
        seed: Seed for the random permutation, so re-running any script
            reproduces exactly the same GCP/ICP membership.

    Returns:
        A ``(gcp_points, icp_points)`` tuple of DataFrames, each
        re-sorted by point "No" and with a fresh integer index.
    """
    rng = np.random.default_rng(seed)
    n = len(points)
    n_train = round(n * train_fraction)

    shuffled_idx = rng.permutation(n)
    train_idx, test_idx = shuffled_idx[:n_train], shuffled_idx[n_train:]

    gcp_points = points.iloc[train_idx].sort_values("No").reset_index(drop=True)
    icp_points = points.iloc[test_idx].sort_values("No").reset_index(drop=True)
    return gcp_points, icp_points
