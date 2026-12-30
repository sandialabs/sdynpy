"""Lower/upper residual (out of band) estimation (find_ur_ami.m)."""

import warnings
import numpy as np

from .utils import as3d, matlab_round, matlab_sort_index


def find_outliers(data, elim_pct):
    """Indices of the tails of the sorted data (MATLAB complex sort order).

    Removes round(elim_pct*N/2) points from the low end and one more than
    that from the high end, as in the MATLAB version."""
    idx = matlab_sort_index(data)
    N = len(idx)
    Nelim = int(matlab_round(elim_pct * N / 2))
    return np.concatenate([idx[:Nelim], idx[N - Nelim - 1:][::-1]])


def find_ur_ami(H, ws, pct_outliers, ax=None):
    """Estimate the upper residual of residual FRF data using outlier rejection.

    Parameters
    ----------
    H : array_like, (Nf, No, Ni)
        Residual FRFs (data minus modal model).
    ws : array_like, (Nf,)
    pct_outliers : float
        Fraction (0-1) of the data to reject as outliers.
    ax : matplotlib Axes, optional
        If given, the residual data and the points kept are plotted.

    Returns
    -------
    LRUR : ndarray, (2, No, Ni)
        LRUR[0] (lower residual) is zero; LRUR[1] is the mean of the
        retained residual data.
    """
    H = as3d(H)
    ws = np.asarray(ws).ravel()
    Nf, No, Ni = H.shape
    LRUR = np.zeros((2, No, Ni), dtype=complex)
    for r in range(No):
        for d in range(Ni):
            vec1 = H[:, r, d]
            ol = find_outliers(vec1, pct_outliers)
            keep = np.setdiff1d(np.arange(Nf), ol)
            if len(ol) > 0.8 * Nf:
                warnings.warn('More than 80% of the data was outliers')
            if len(keep) == 0:
                raise ValueError('All Data are outliers')
            LRUR[1, r, d] = np.mean(vec1[keep])
            if ax is not None:
                ax.semilogy(ws[1:], np.abs(vec1[1:]), color='C0', lw=0.5)
                ax.semilogy(ws[keep], np.abs(vec1[keep]), '.', color=(0, 0.5, 0), ms=2)
    if ax is not None:
        ax.grid(True)
    return LRUR
