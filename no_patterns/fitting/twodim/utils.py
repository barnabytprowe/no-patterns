"""
no_patterns/fitting/twodim/utils.py
===================================

Utility functions for simulations of regression in two dimensions described in
the paper "No patterns in regression residuals," illustrating underspecified,
"correctly specified", and overspecified regression of randomly-generated
polynomial surfaces on a regular 2D grid.
"""

import matplotlib.pyplot as plt
import numpy as np

from no_patterns.fitting.twodim.constants import NX, FIGSIZE, CLIM, CMAP, TITLE_SIZE


def square_grid(xmin, xmax, nx=NX, endpoint=True, flatten_order="C"):
    """Returns numpy arrays x0, x1 containing the coordinates of a square, evenly
    spaced grid of NX points per side.

    The grid points are symmetric with respect to the line x0=x1, and fully span
    the input range [xmin, xmax] in each dimension.
    """
    xvals = np.linspace(xmin, xmax, num=nx, endpoint=True)
    x0, x1 = np.meshgrid(xvals, xvals)
    if flatten_order is not None:
        x0 = x0.flatten(order=flatten_order)
        x1 = x1.flatten(order=flatten_order)
    return x0, x1


# Consistent functions for determining p, q indices labels for the kth coefficient
# also labelled theta_pq, used in the construction of the design matrix

def _dtri(k):
    """Total order (in both x0 and x1) of the kth column polynomial, minus one"""
    return np.floor(.5 * (np.sqrt(1. + 8. * k) - 3)).astype(int)


def _ktri(k):
    """Number of coefficients in the complete series of degree _dtri(k)"""
    return (1 + _dtri(k)) * (2 + _dtri(k)) // 2


def _ps(k):
    """p index label for the kth coefficient theta_pq"""
    return 1 + _dtri(k) + _ktri(k) - k


def _qs(k):
    """q index label for the kth coefficient theta_pq"""
    return k - _ktri(k)


def chebyshev_design_matrix(x0, x1, degree):
    """Returns the Chebyshev polynomial design matrix up to input degree for two
    independent coordinate arrays x0, x1
    """
    if len(x0) != len(x1):
        raise ValueError("input coordinate arrays x0 and x1 unequal length")

    # Get the columns of the matrix corresponding to the x0, x1 coordinate grids
    i1n = np.eye(1 + degree)
    mp = np.asarray([np.polynomial.chebyshev.chebval(x0, _row) for _row in i1n]).T
    mq = np.asarray([np.polynomial.chebyshev.chebval(x1, _row) for _row in i1n]).T

    # Prepare final output matrix
    ncoeff = (degree + 1) * (degree + 2) // 2
    ps = _ps(np.arange(ncoeff, dtype=int))
    qs = _qs(np.arange(ncoeff, dtype=int))
    design_matrix = np.concatenate(
        [(mp[:, _p] * mq[:, _q]).reshape(len(x0), 1) for _p, _q in zip(ps, qs)],
        axis=1,
    )
    return design_matrix


def plot_image(
    data,
    title,
    filename=None,
    figsize=FIGSIZE,
    clim=CLIM,
    cmap=CMAP,
    title_size=TITLE_SIZE,
    show=True,
    tick_stride=7,
):
    """Quick image plot using module level constant settings"""

    fig = plt.figure(figsize=figsize)
    plt.title(title, size=title_size)
    plt.pcolor(data, cmap=cmap)
    if clim is not None:
        plt.clim(clim)
    plt.colorbar()

    # Ensure integer ticks
    xticks = np.linspace(
        0, data.shape[0], num=1 + data.shape[0]//tick_stride, endpoint=True, dtype=int)
    yticks = np.linspace(
        0, data.shape[1], num=1 + data.shape[1]//tick_stride, endpoint=True, dtype=int)
    plt.xticks(xticks)
    plt.yticks(yticks)
    plt.tight_layout()

    if filename is not None:
        print(f"Saving to {filename}")
        plt.savefig(filename)
    if show:
        plt.show()
    return
