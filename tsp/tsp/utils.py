"""
no_patterns/tsp/utils.py
==========================

Utilities for (approximate) Traveling Salesman Problem (TSP) solutions in two
dimensional grids, for the paper "No patterns in regression residuals".
"""

import matplotlib.pyplot as plt
import numpy as np


def distance_matrix(xy):
    """Create symmetric distance matrix via numpy, from an input array of (x, y)
    coordinates.

    Args:
        xy:
            array-like where each row contains the coordinates of a 2D point,
            e.g. a numpy ndarray of shape (:, 2)

    Returns:
        Square numpy array of dimensions len(xy) by len(xy), containing a
        symmetric matrix of euclidean distances between each pair of points.
    """
    return np.sqrt(
        ((np.atleast_2d(xy)[:, :, None] - np.atleast_2d(xy)[:, :, None].T)**2).sum(axis=1)
    )


def xy_rot90(xy, k=1):
    """Rotate an input array of (x, y) coordinates by 90 degrees, an integer
    number of times, keeping the same centroid.

    Args:
        xy:
            numpy ndarray of shape (:, 2) containing coordinates of a square grid
            of points in two dimensions, built in C-style, row-major order, e.g.
            xy = np.asarray([(i, j) for i in range(N) for j in range(N)])

    Returns:
        shape (:, 2) ndarry consiting of xy rotated around the grid centroid by
        90 degrees in the anticlockwise direction, k times
    """
    if k % 4 == 0:
        return xy

    else:
        x = np.atleast_2d(xy[:, 0]).T
        y = np.atleast_2d(xy[:, 1]).T
        if k % 4 == 1:
            return np.concatenate([y[::-1], x], axis=1)

        elif k % 4 == 2:
            return np.concatenate([x[::-1], y[::-1]], axis=1)

        elif k % 4 == 3:
            return np.concatenate([y, x[::-1]], axis=1)


def plot_path(xy, path, figsize=(6, 5.5), title=None):
    """Plot a path through xy coordinates.

    Args:
        xy:
           array-like where each row contains the coordinates of a 2D point,
           e.g. a numpy ndarray of shape (:, 2)
        path: index of xy rows defining the path to plot

    Returns: matplotlib.Axes instance for the plot
    """
    xy = np.asarray(xy)
    xyp = xy[path]
    x = xyp[:, 0]
    y = xyp[:, 1]
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot()
    # Mark endpoints with an x, intermediate points with an o
    ax.plot(x[0], y[0], "kx", markersize=12)
    ax.plot(x[1:-1], y[1:-1], "ko")
    ax.plot(x[-1], y[-1], "kx", markersize=12)
    ax.plot(x, y)  # joining lines
    if title:
        ax.set_title(title)
    fig.tight_layout()
    return ax
