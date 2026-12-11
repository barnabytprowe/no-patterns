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

from no_patterns.fitting.twodim.constants import FIGSIZE, CLIM, CMAP, TITLE_SIZE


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
        0, data.shape[0], num=1 + data.shape[0]//tick_stride, endpoint=True, dtype=int
    )
    yticks = np.linspace(
        0, data.shape[1], num=1 + data.shape[1]//tick_stride, endpoint=True, dtype=int
    )
    plt.xticks(xticks)
    plt.yticks(yticks)
    plt.tight_layout()

    if filename is not None:
        print(f"Saving to {filename}")
        plt.savefig(filename)
    if show:
        plt.show()
    return
