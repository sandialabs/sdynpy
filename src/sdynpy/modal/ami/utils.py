"""Array helpers for AMI.

Conventions used throughout amip (same as the MATLAB code):

- FRF data ``H`` have shape (Nf, No, Ni): frequency, output, input.
- Individual modal models have a 4th mode axis: (Nf, No, Ni, Nmodes).
- Residues ``A`` have shape (Nmodes, No, Ni).
- The "pseudo-SIMO" form stacks the FRF matrices for each input side by side,
  (Nf, No*Ni), input-major, i.e. MATLAB column-major order.
"""

import numpy as np
from byusdrg import compFRF


def as3d(X):
    """Return X with at least 3 dimensions, adding trailing singleton axes."""
    X = np.asarray(X)
    while X.ndim < 3:
        X = X[..., np.newaxis]
    return X


def mimo2simo_rs(X):
    """Reshape (a, No, Ni) -> (a, No*Ni), stacking the inputs side by side."""
    X = as3d(X)
    return X.reshape(X.shape[0], -1, order='F')


def simo2mimo_rs(X, Ni):
    """Reshape (a, No*Ni[, Nm]) -> (a, No, Ni[, Nm]).  Inverse of mimo2simo_rs."""
    X = np.asarray(X)
    if X.shape[1] % Ni:
        raise ValueError('Matrix not compatible with Number of Inputs')
    No = X.shape[1] // Ni
    return X.reshape((X.shape[0], No, Ni) + X.shape[2:], order='F')


def hdm(H, wvec):
    """Multiply each FRF in H (Nf, ...) by the vector wvec (Nf,)."""
    H = np.asarray(H)
    wvec = np.asarray(wvec).ravel()
    if len(wvec) != H.shape[0]:
        raise ValueError('Frequency Vector is not the right size')
    return H * wvec.reshape((-1,) + (1,) * (H.ndim - 1))


def sum_modes(X):
    """Sum of modal models: sums the 4th (mode) axis if present.

    Equivalent to MATLAB ``sum(X,4)``, which is a no-op on 3-D arrays.
    """
    X = np.asarray(X)
    return X.sum(axis=3) if X.ndim == 4 else X


def comp_frf(X):
    """Composite FRF: mean of abs(X) over all outputs and inputs, shape (Nf,)."""
    X = np.asarray(X)
    if X.ndim == 3 and X.shape[2] == 1:
        X = X[:, :, 0]
    return np.asarray(compFRF(X)).ravel()


def mfrfcond(H, A_fit):
    """MIMO FRF condensation for a composite Nyquist plot.

    Hcn = sum over outputs/inputs of H(:,j,k) * conj(A(1,j,k)).

    Parameters
    ----------
    H : ndarray, (Nf, No, Ni)
    A_fit : ndarray, (1, No, Ni) or (No, Ni)

    Returns
    -------
    Hcn : ndarray, (Nf,)
    """
    H = as3d(H)
    A = np.asarray(A_fit)
    if A.ndim == 3:
        A = A[0]
    A = A.reshape(H.shape[1], -1) if A.ndim == 2 else A.reshape(-1, 1)
    if H.shape[2] != A.shape[1]:
        raise ValueError('Size (Ni) of Data and Residue Matrix Do Not Match')
    return np.einsum('fjk,jk->f', H, np.conj(A))


def matlab_round(x):
    """Round half away from zero (MATLAB round), unlike Python's banker's rounding."""
    x = np.asarray(x, dtype=float)
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def matlab_sort_index(x):
    """Stable sort indices matching MATLAB ``sort``: complex data are sorted by
    abs, then by angle; real data by value."""
    x = np.asarray(x)
    if np.iscomplexobj(x):
        return np.lexsort((np.angle(x), np.abs(x)))
    return np.argsort(x, kind='stable')
