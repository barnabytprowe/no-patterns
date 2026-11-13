"""
no_patterns/tsp/utils.py
==========================

Utilities for (approximate) Traveling Salesman Problem (TSP) solutions in two
dimensional grids, for the paper "No patterns in regression residuals".
"""

import matplotlib.pyplot as plt
import numpy as np


def distance_matrix(xy):
    """Create symmetric distance matrix via numpy.

    Args:
        xy: array-like where each row contains the coordinates of a 2D point

    Returns:
        Square numpy array of dimensions len(xy) by len(xy), containing a
        symmetric matrix of euclidean distances between each pair of points.
    """
    return np.sqrt(
        ((np.atleast_2d(xy)[:, :, None] - np.atleast_2d(xy)[:, :, None].T)**2).sum(axis=1)
    )


def plot_path(xy, path, figsize=(6, 5.5), title=None):
    """Plot a path through xy coordinates.

    Args:
        xy: array-like where each row contains the coordinates of a 2D point
        path: index of xy rows defining the path to plot

    Returns: matplotlib.Axes instance for the plot
    """
    x, y = zip(*[xy[_i] for _i in path])
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot()
    ax.plot(x, y, "ko")
    ax.plot(x, y)
    if title:
        ax.set_title(title)
    fig.tight_layout()
    return ax
