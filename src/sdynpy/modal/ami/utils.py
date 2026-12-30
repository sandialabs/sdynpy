"""Array helpers for AMI.

Conventions used throughout AMI (same as the MATLAB code):

- FRF data ``H`` have shape (Nf, No, Ni): frequency, output, input.
- Individual modal models have a 4th mode axis: (Nf, No, Ni, Nmodes).
- Residues ``A`` have shape (Nmodes, No, Ni).
- The "pseudo-SIMO" form stacks the FRF matrices for each input side by side,
  (Nf, No*Ni), input-major, i.e. MATLAB column-major order.
"""

import numpy as np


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
    """Composite FRF: mean of abs(X) over all outputs and inputs, shape (Nf,).

    Parameters
    ----------
    X : ndarray
        FRFs with shape (Nf,), (Nf, No) or (Nf, No, Ni).

    Returns
    -------
    ndarray
        Composite FRF, shape (Nf,).
    """
    X = np.abs(np.asarray(X))
    if X.ndim == 1:
        return X
    return X.reshape(X.shape[0], -1).mean(axis=1)


def lms_sum_frfs(H):
    """Sum the absolute values of the real and imaginary parts of a set of FRFs.

    This forms a composite for Nyquist plots, mapped to the first quadrant
    (from a communication with Bart Peeters, February 2005).

    Parameters
    ----------
    H : ndarray
        FRFs with shape (Nf,), (Nf, No) or (Nf, No, Ni).

    Returns
    -------
    ndarray
        Complex composite, shape (Nf,).
    """
    H = np.asarray(H)
    if H.ndim == 1:
        return np.abs(H.real) + 1j * np.abs(H.imag)
    H = H.reshape(H.shape[0], -1)
    return np.sum(np.abs(H.real), axis=1) + 1j * np.sum(np.abs(H.imag), axis=1)


def cmif(H):
    """Complex mode indicator function: singular values of H at each frequency.

    Parameters
    ----------
    H : ndarray
        FRFs with shape (Nf, No, Ni) or (Nf, No).

    Returns
    -------
    ndarray
        Singular values, shape (Nf, min(No, Ni)), largest first.
    """
    return np.linalg.svd(as3d(H), compute_uv=False)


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
