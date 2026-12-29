"""FRF models from modal parameters (ss_model.m, csd_model.m)."""

import warnings
import numpy as np

from .utils import as3d, mimo2simo_rs, simo2mimo_rs

_FRF_TYPES = {'D': 1, 'A': 2, 'V': 3}


def _frf_type(FRF_type):
    if isinstance(FRF_type, str):
        try:
            return _FRF_TYPES[FRF_type.upper()]
        except KeyError:
            raise ValueError(f'Unrecognized FRF_type String: {FRF_type}')
    return int(FRF_type)


def _prep(lam_fit, A_fit, ws):
    ws = np.asarray(ws).ravel()
    lam = np.atleast_1d(np.asarray(lam_fit)).ravel()
    A = as3d(A_fit)
    N = len(lam)
    if A.shape[0] != N:
        warnings.warn('Sizes of A_fit and lam_fit are not the same, minimum used')
        N = min(N, A.shape[0])
    return ws, lam[:N], A[:N]


def ss_model(lam_fit, A_fit, ws, FRF_type, sum_flag='s', LRUR=None):
    """FRF model of the modes described by eigenvalues and residues.

    H(w) = sum_k A_k/(iw - lam_k) + conj(A_k)/(iw - conj(lam_k)),
    multiplied by (iw) or (iw)^2 for velocity or acceleration FRFs.

    Parameters
    ----------
    lam_fit : array_like, (N,)
        Eigenvalues, excluding complex conjugates.
    A_fit : array_like, (N, No, Ni)
        Residues.
    ws : array_like, (Nf,)
        Frequency vector (rad/s), or z/i for discrete-time models.
    FRF_type : {'D', 'A', 'V'} or {1, 2, 3}
        Displacement, acceleration or velocity over force.
    sum_flag : {'s', 'i'}
        's' returns the sum of the modal FRFs, shape (Nf, No, Ni).
        'i' returns individual modal FRFs, shape (Nf, No, Ni, N).
    LRUR : array_like, (2, No, Ni), optional
        Lower and upper residuals, H(w) (displacement) = modes + LR/(iw)^2 + UR.
        If lam_fit and A_fit are empty only the residual terms are returned.

    Returns
    -------
    H_fit : ndarray
    """
    FRF_type = _frf_type(FRF_type)
    sum_flag = sum_flag.lower()
    ws = np.asarray(ws).ravel()
    iw = 1j * ws

    have_modes = np.size(lam_fit) > 0 and np.size(A_fit) > 0
    if have_modes:
        ws, lam, A = _prep(lam_fit, A_fit, ws)
        No, Ni = A.shape[1:3]
        A2 = mimo2simo_rs(A)                        # (N, No*Ni)
        if FRF_type == 1:
            mult = np.ones_like(iw)
        elif FRF_type == 2:
            mult = -ws ** 2
        elif FRF_type == 3:
            mult = iw
        else:
            raise ValueError(f'Unrecognized FRF type: {FRF_type}')
        # (Nf, N) pole terms
        T1 = mult[:, None] / (iw[:, None] - lam[None, :])
        T2 = mult[:, None] / (iw[:, None] - np.conj(lam)[None, :])
        if sum_flag == 's':
            H_fit = T1 @ A2 + T2 @ np.conj(A2)      # (Nf, No*Ni)
        else:
            H_fit = T1[:, None, :] * A2.T[None, :, :] + T2[:, None, :] * np.conj(A2).T[None, :, :]
    else:
        Pex = as3d(LRUR)
        No, Ni = Pex.shape[1:3]
        H_fit = np.zeros((len(ws), No * Ni), dtype=complex)

    if LRUR is not None:
        Pex = mimo2simo_rs(as3d(LRUR))
        if Pex.shape[0] != 2:
            Pex = np.vstack([Pex[:1], np.zeros_like(Pex[:1])])  # No UR included
        if FRF_type == 1:
            P_fit = np.outer(iw ** -2, Pex[0]) + Pex[1][None, :]
        elif FRF_type == 2:
            P_fit = Pex[0][None, :] + np.outer(iw ** 2, Pex[1])
        elif FRF_type == 3:
            P_fit = np.outer(iw ** -1, Pex[0]) + np.outer(iw, Pex[1])
        else:
            raise ValueError(f'Unrecognized FRF type: {FRF_type}')
        H_fit = H_fit + (P_fit if H_fit.ndim == 2 else P_fit[:, :, None])

    return simo2mimo_rs(H_fit, Ni)


def csd_model(lam_fit, A_fit, B_fit, ws, FRF_type, sum_flag='s'):
    """Cross spectral density model for OMA (csd_model.m).

    G(w) = sum_k A_k/(iw-lam_k) + conj(A_k)/(iw-conj(lam_k))
                + B_k/(iw+lam_k) + conj(B_k)/(iw+conj(lam_k)),
    multiplied by -w^2 (velocity) or w^4 (acceleration) spectra.

    Theory: Brincker, R., Zhang, L., and Andersen, P., "Modal Identification
    from Ambient Response Using Frequency Domain Decomposition," IMAC 18, 2000.

    Parameters are as for :func:`ss_model`, with B_fit (N, No, Ni) the
    additional residues of the CSD model.
    """
    FRF_type = _frf_type(FRF_type)
    sum_flag = sum_flag.lower()
    ws, lam, A = _prep(lam_fit, A_fit, ws)
    B = as3d(B_fit)[:len(lam)]
    iw = 1j * ws
    Ni = A.shape[2]
    A2 = mimo2simo_rs(A)
    B2 = mimo2simo_rs(B)
    if FRF_type == 1:
        mult = np.ones_like(iw)
    elif FRF_type == 2:
        mult = ws.astype(complex) ** 4
    elif FRF_type == 3:
        mult = -ws.astype(complex) ** 2
    else:
        raise ValueError(f'Unrecognized FRF type: {FRF_type}')
    terms = [(lam, A2, -1), (np.conj(lam), np.conj(A2), -1),
             (lam, B2, +1), (np.conj(lam), np.conj(B2), +1)]
    G = 0
    for l, R, sgn in terms:
        T = mult[:, None] / (iw[:, None] + sgn * l[None, :])
        if sum_flag == 's':
            G = G + T @ R
        else:
            G = G + T[:, None, :] * R.T[None, :, :]
    return simo2mimo_rs(G, Ni)
