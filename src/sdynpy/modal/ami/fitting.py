"""Curve fitting algorithms used by AMI.

All fitters take peak data ``Hpeak`` (Nfp, No, Ni) and frequencies ``wpeak``
(Nfp,) and return ``mode_params``, a complex array (N, 3) whose columns are
[wn, zeta, lambda], and residues ``A_fit`` (N, No, Ni).  For discrete-time
models (``ts`` given) ``wpeak`` is z/i and the returned lambda is a z-domain
eigenvalue (the caller converts it to continuous time).
"""

import warnings
import numpy as np

from .utils import as3d, mimo2simo_rs, simo2mimo_rs


def _mode_params(lam):
    lam = np.atleast_1d(lam)
    return np.column_stack([np.abs(lam), -lam.real / np.abs(lam), lam]).astype(complex)


def _to_displacement(H2, wsc, dva, oma=False):
    """Convert peak data (Nfp, NoNi) to displacement form (change of variables)."""
    dva = dva.upper()
    wsc = wsc[:, None]
    if oma:
        if dva == 'D':
            return H2
        if dva == 'V':
            return H2 / (-wsc ** 2)
        if dva == 'A':
            return H2 / wsc ** 4
    else:
        if dva == 'D':
            return H2
        if dva == 'V':
            return H2 / (1j * wsc)
        if dva == 'A':
            return H2 / (-wsc ** 2)
    raise ValueError('Unrecognized TF Type')


def _scaled_w(wpeak, ts):
    if ts is not None:
        # wpeak passed in is -i*z for z = exp(i*omega*dt)
        return -1j * np.log(1j * wpeak) / ts
    return wpeak


def _min_eigvec(M):
    """Eigenvector of M for the eigenvalue of smallest magnitude (mixed LS-TLS)."""
    lm, EvM = np.linalg.eig(M)
    idx = np.nonzero(np.abs(lm) == np.abs(lm).min())[0]
    if len(idx) > 1:
        warnings.warn('Two minimum eigenvalues in TLS Solution, using first')
    return np.real_if_close(EvM[:, idx[0]])


def _rfp_matrices(H2, wpeak, Nd, Nn, oma=False):
    """Form the reduced normal equations of the RFP algorithm.

    Returns M = A - B*inv(C)*B', B and inv(C) (expanded with kron)."""
    NoNi = H2.shape[1]
    iw = 1j * wpeak
    if oma:
        Om_Nd = iw[:, None] ** (2 * np.arange(Nd))[None, :]
        Om_Nn = iw[:, None] ** np.arange(Nn)[None, :]
    else:
        Om = iw[:, None] ** np.arange(max(Nd, Nn))[None, :]
        Om_Nd, Om_Nn = Om[:, :Nd], Om[:, :Nn]
    W2 = np.ones(len(wpeak))  # |W|^2, uniform weighting

    h2 = W2 * np.sum(np.abs(H2) ** 2, axis=1)
    Am = np.real((np.conj(Om_Nd).T * h2) @ Om_Nd)
    Bm = np.zeros((Nd, Nn * NoNi))
    for s in range(Nn):
        Bm[:, NoNi * s:NoNi * (s + 1)] = -np.real(
            (np.conj(Om_Nd).T * W2) @ (np.conj(H2) * Om_Nn[:, s][:, None]))
    Cp = np.real((np.conj(Om_Nn).T * W2) @ Om_Nn)
    Cminv = np.kron(np.linalg.inv(Cp), np.eye(NoNi))
    M = Am - Bm @ Cminv @ Bm.T
    return M, Bm, Cminv


def rfp_extract_residues(denpoly, numpolys):
    """Residues of a common-denominator rational fraction polynomial model.

    Parameters
    ----------
    denpoly : array_like, (Nd,)
        Denominator polynomial, descending powers (numpy/MATLAB convention).
    numpolys : array_like, (Nn, NoNi)
        Numerator polynomials, one per column, descending powers.

    Returns
    -------
    A_mat : ndarray, (Nd-1, NoNi)
        Residues for each eigenvalue in lam_sort (including conjugates).
    ExPoly_mat : ndarray, (Nn-Nd+1, NoNi)
        Coefficients of the extra numerator terms.
    lam_sort : ndarray, (Nd-1,)
        Eigenvalues sorted by magnitude, with each conjugate pair grouped
        together (positive imaginary part first).
    """
    den = np.asarray(denpoly).ravel()
    numpolys = np.asarray(numpolys)
    if numpolys.ndim == 1:
        numpolys = numpolys[:, None]
    lam = np.roots(den)
    key = np.abs(lam) + (np.abs(lam).min() * 0.01) * (lam.imag < 0)
    lam_sort = lam[np.argsort(key, kind='stable')]

    Nn = numpolys.shape[0]
    Nd = len(den)
    P = np.zeros((Nn, Nn), dtype=complex)
    for kn in range(len(lam_sort)):
        q, _ = np.polydiv(den.astype(complex), np.array([1, -lam_sort[kn]]))
        P[:Nd - 1, kn] = q[::-1]
    # Extra numerator coefficients: valid for (iw) polynomials
    for kn in range(Nd - 1, Nn):
        P[kn - Nd + 1:kn + 1, kn] = den
    A_conj = np.linalg.solve(P, numpolys[::-1, :])
    return A_conj[:Nd - 1], A_conj[Nd - 1:], lam_sort


def rfpm(Hpeak, wpeak, Nmodes, dva='D', numerator_terms=0, oma=False,
         oma_real_res=False, ts=None):
    """Rational Fraction Polynomial algorithm (mixed LS-TLS), rfpm.m.

    Based on: M.S. Allen and J.H. Ginsberg, "A Global, Single-Input-Multi-
    Output (SIMO) Implementation of the Algorithm of Mode Isolation and
    Applications to Analytical and Experimental Data," MSSP.  Also see MSA's
    PhD thesis, Sec. 2.2.1.

    Parameters
    ----------
    Hpeak : array_like, (Nfp, No, Ni)
        Peak FRF data (or output spectra Gyy if oma=True).
    wpeak : array_like, (Nfp,)
        Frequencies (rad/s), or z/i for discrete time.
    Nmodes : int
        Number of modes to fit (must be 1 for OMA).
    dva : {'D', 'V', 'A'}
    numerator_terms : int
        Extra numerator terms.
    oma : bool
        Fit an output-only (CSD) model.
    oma_real_res : bool
        Force real residues for OMA.
    ts : float, optional
        Sample increment for a discrete-time model.

    Returns
    -------
    mode_params : ndarray, (Nmodes, 3)
    A_fit : ndarray, (Nmodes, No, Ni)
    B_fit : ndarray (1, No, Ni) or None
        Additional CSD residues (OMA only).
    """
    Hpeak = as3d(Hpeak)
    wpeak = np.asarray(wpeak).ravel()
    Ni = Hpeak.shape[2]
    H2 = mimo2simo_rs(Hpeak).astype(complex)

    Nd = 2 * Nmodes + 1
    if oma:
        if Nmodes != 1:
            raise ValueError('OMA Not written for > 1 mode yet!')
        Nn = 4  # manually set for now for SDOF
    else:
        Nn = Nd - 1 + numerator_terms

    H2 = _to_displacement(H2, _scaled_w(wpeak, ts), dva, oma)

    # Condition data to avoid numerical difficulty
    if ts is None:
        sf_x = np.mean(np.abs(H2))
        H2 = H2 / sf_x
        sf_w = np.mean(wpeak)
        wpeak = wpeak / sf_w
    else:
        sf_x = sf_w = 1.0

    M, Bm, Cminv = _rfp_matrices(H2, wpeak, Nd, Nn, oma)

    # Mixed LS-TLS solution
    alph = _min_eigvec(M)
    if oma:  # expand to full polynomial coefficients
        den_reg = alph[::-1]
        den = np.zeros(2 * (len(den_reg) - 1) + 1, dtype=den_reg.dtype)
        den[::2] = den_reg
    else:
        den = alph[::-1]

    # Numerator coefficients and residues
    bet = (-Cminv @ Bm.T @ alph).reshape(Nn, -1)  # row s: coefficient of (iw)^s
    A_conj, _, lam_sort = rfp_extract_residues(den, bet[::-1, :])

    B_fit = None
    if oma:
        # Find lambda and the corresp. A as well as -lambda and B.  SDOF only!
        idx = np.nonzero((lam_sort.real < 0) & (lam_sort.imag > 0))[0]
        if len(idx) == 0:
            lam_ind = 0
            warnings.warn('Algorithm to determine which eig to select failed.')
        else:
            lam_ind = idx[0]
        A_fit = A_conj[[lam_ind], :] * sf_w * sf_x
        nidx = np.nonzero(np.abs(lam_sort[lam_ind] + lam_sort) < 0.001 * np.abs(lam_sort).min())[0]
        if len(nidx) == 0:
            nlam_ind = [1]
            warnings.warn('Algorithm to determine which negative eig to select failed.')
        else:
            nlam_ind = nidx
        B_fit = A_conj[nlam_ind, :] * sf_w * sf_x
        lam_fit = lam_sort[[lam_ind]] * sf_w
        A_fit = simo2mimo_rs(A_fit, Ni)
        B_fit = simo2mimo_rs(B_fit, Ni)
        if oma_real_res:  # things work better without the imaginary parts of A/B
            A_fit, B_fit = A_fit.real.astype(complex), B_fit.real.astype(complex)
    else:
        lam_fit = lam_sort[0::2] * sf_w  # no longer contains conjugates
        ch = np.linalg.norm(np.imag(A_conj[0::2] + A_conj[1::2]))
        if ch > 1000 * np.finfo(float).eps:
            warnings.warn('Residues are not conjugates!')
        A_fit = simo2mimo_rs(A_conj[0::2, :] * sf_w * sf_x, Ni)

    return _mode_params(lam_fit), A_fit, B_fit


def rfpm_real(Hpeak, wpeak, Nmodes=1, dva='D', ts=None):
    """RFP algorithm for a single real mode (real residues), rfpm_real.m."""
    if Nmodes != 1:
        raise ValueError('This version only works for one mode')
    Hpeak = as3d(Hpeak)
    wpeak = np.asarray(wpeak).ravel()
    Ni = Hpeak.shape[2]
    H2 = _to_displacement(mimo2simo_rs(Hpeak).astype(complex), wpeak, dva)
    Nd, Nn = 2 * Nmodes + 1, 1  # Nn = 1 forces real modes

    if ts is None:
        sf_x = np.mean(np.abs(H2))
        H2 = H2 / sf_x
        sf_w = np.mean(wpeak)
        wpeak = wpeak / sf_w
    else:
        sf_x = sf_w = 1.0

    M, Bm, Cminv = _rfp_matrices(H2, wpeak, Nd, Nn)

    # LS solution, highest denominator coefficient constrained to one
    al_ls = np.append(-np.linalg.solve(M[:Nd - 1, :Nd - 1], M[:Nd - 1, Nd - 1]), 1.0)
    # Mixed LS-TLS solution for the eigenvalues
    lam_fit = np.roots(_min_eigvec(M)[::-1])
    key = np.abs(lam_fit) + (np.abs(lam_fit).min() * 0.01) * (lam_fit.imag < 0)
    lam_fit = lam_fit[np.argsort(key, kind='stable')]

    bet = -Cminv @ Bm.T @ al_ls
    A_fit_mat = (bet / (2j * lam_fit[0].imag))[None, :]

    lam_fit = lam_fit[0::2] * sf_w
    A_fit = simo2mimo_rs(A_fit_mat * sf_w * sf_x, Ni)
    return _mode_params(lam_fit), A_fit


def cf_msa(Hpeak, wpeak, dva='D', ts=None, max_iter=1):
    """Pseudo-linear least squares SDOF fit with optional Sanathanan-Koerner
    reweighting (cf_msa.m, formerly cf_etrue_simo).

    Matt Allen 2002, based initially on a solution by Jerry H. Ginsberg.
    """
    Hpeak = as3d(Hpeak)
    wpeak = np.asarray(wpeak).ravel().astype(float)
    Ni = Hpeak.shape[2]
    H2 = _to_displacement(mimo2simo_rs(Hpeak).astype(complex), wpeak, dva)
    Nmeas = H2.shape[1]

    if ts is None:
        sf_x = np.mean(np.abs(H2))
        H2 = H2 / sf_x
        sf_w = np.mean(wpeak)
        wpeak = wpeak / sf_w
    else:  # discrete time is not fully implemented for this algorithm
        sf_x = sf_w = 1.0

    Ww = np.ones(len(wpeak), dtype=complex)
    Dlam = DA = 1.0
    its = 0
    lfi, Afi = [], []
    while Dlam > 1e-10 or DA > 1e-10:
        its += 1
        if its > max_iter:
            its -= 1
            break
        Dw = np.abs(Ww) ** 2
        A11t = Dw * np.sum(np.abs(H2) ** 2, axis=1)
        A11 = A11t.sum()
        A22 = np.sum(4 * wpeak ** 2 * A11t)
        B11 = Dw @ H2.real
        B12 = (Dw * wpeak) @ H2.imag
        B22 = (Dw * wpeak ** 2) @ H2.real
        E11 = np.sum(wpeak ** 2 * A11t)
        F21 = (Dw * wpeak ** 3) @ H2.imag

        A = np.array([[A11, 0], [0, A22]])
        B = np.vstack([np.hstack([2 * B11, -2 * B12]),
                       np.hstack([4 * B12, 4 * B22])])
        E = np.array([E11, 0])
        F = np.hstack([2 * B22, -2 * F21])
        Dinv = 1 / (4 * Dw.sum())
        # d = [abs(lam)^2; real(lam)],  n = [{lr*Ar + li*Ai}; {Ar}]
        d = np.linalg.solve(A - Dinv * (B @ B.T), E - Dinv * B @ F)
        n = Dinv * (F - B.T @ d)

        lr = d[1]
        li = np.sqrt(d[0] - lr ** 2)
        Ar = n[Nmeas:2 * Nmeas]
        Ai = (n[:Nmeas] - lr * Ar) / li
        A_fit = Ar + 1j * Ai
        lam_fit = lr + 1j * li

        Ww = 1 / (abs(lam_fit) ** 2 - wpeak ** 2 - 2j * wpeak * lam_fit.real)

        lfi.append(lam_fit)
        Afi.append(A_fit)
        if its > 1:
            Dlam = abs(lam_fit - lfi[-2])
            DA = np.max(np.abs(A_fit - Afi[-2]))
    if its == max_iter and max_iter > 1:
        warnings.warn('Maximum iterations reached without convergence')

    lam_fit = lam_fit * sf_w
    A_fit = A_fit * sf_w * sf_x
    return _mode_params(lam_fit), simo2mimo_rs(A_fit[None, :], Ni)


def ssi_fd_amig(Hpeak, wpeak, Nm_out, dva='D', ts=None):
    """Polyreference frequency-domain subspace identification (ssi_fd_amig.m).

    Based on: P. Van Overschee and B. De Moor, "Continuous Time Frequency
    Domain Subspace System Identification."  Programmed by Matt Allen, 2004.

    Parameters
    ----------
    Hpeak : array_like, (Nfp, No, Ni)
    wpeak : array_like, (Nfp,)
    Nm_out : int
        Number of modes to return.
    dva : {'D', 'V', 'A'}
    ts : float, optional

    Returns
    -------
    mode_params : ndarray, (Nm_out, 3)
    A_fit : ndarray, (Nm_out, No, Ni)
    """
    Hpeak = as3d(Hpeak)
    wpeak = np.asarray(wpeak).ravel()
    Nfp, No, Ni = Hpeak.shape
    nb = 2 * Nm_out  # number of block rows

    H2 = _to_displacement(mimo2simo_rs(Hpeak).astype(complex), _scaled_w(wpeak, ts), dva)
    Hp = np.transpose(simo2mimo_rs(H2, Ni), (1, 2, 0))  # (No, Ni, Nfp), classical form

    if ts is None:
        sf_x = np.mean(np.abs(Hp))
        Hp = Hp / sf_x
        sf_w = np.mean(wpeak)
        wpeak = wpeak / sf_w
    else:
        sf_x = sf_w = 1.0

    iw = 1j * wpeak
    Hc = np.zeros((nb * No, Nfp * Ni), dtype=complex)
    Ic = np.zeros((nb * Ni, Nfp * Ni), dtype=complex)
    eyeNi = np.eye(Ni)
    for r in range(nb):
        for f in range(Nfp):
            Hc[No * r:No * (r + 1), Ni * f:Ni * (f + 1)] = Hp[:, :, f] * iw[f] ** r
            Ic[Ni * r:Ni * (r + 1), Ni * f:Ni * (f + 1)] = eyeNi * iw[f] ** r
    Hs = np.hstack([Hc.real, Hc.imag])
    Is = np.hstack([Ic.real, Ic.imag])

    HoIp = Hs @ (np.eye(2 * Nfp * Ni) - Is.T @ np.linalg.solve(Is @ Is.T, Is))

    U, S, _ = np.linalg.svd(HoIp, full_matrices=False)
    n = 2 * Nm_out
    G = U[:, :n] * np.sqrt(S[:n])
    C = G[:No, :]
    A = np.linalg.lstsq(G[:-No, :], G[No:, :], rcond=None)[0]

    Lc = np.zeros((No * Nfp, Ni), dtype=complex)
    Mc = np.zeros((No * Nfp, n + No), dtype=complex)
    eyeA, eyeNo = np.eye(n), np.eye(No)
    for f in range(Nfp):
        Lc[No * f:No * (f + 1), :] = Hp[:, :, f]
        Mc[No * f:No * (f + 1), :] = np.hstack([C @ np.linalg.inv(iw[f] * eyeA - A), eyeNo])
    BD = np.linalg.lstsq(np.vstack([Mc.real, Mc.imag]),
                         np.vstack([Lc.real, Lc.imag]), rcond=None)[0]
    B = BD[:n, :]

    lam, Mv = np.linalg.eig(A)
    key = np.abs(lam) + (np.abs(lam).min() * 1e-6) * (lam.imag < 0)
    sind = np.argsort(key, kind='stable')
    lam, Mv = lam[sind], Mv[:, sind]
    Minv = np.linalg.inv(Mv)

    lam_fit = lam[0::2] * sf_w
    A_fit = np.zeros((len(lam_fit), No, Ni), dtype=complex)
    for r in range(len(lam_fit)):
        A_fit[r] = C @ np.outer(Mv[:, 2 * r], Minv[2 * r, :]) @ B
    A_fit *= sf_w * sf_x
    return _mode_params(lam_fit), A_fit


def ami_resreduce(A_fit, mode_params=None, res_reduce='R1', Ps=None):
    """Reduce each residue matrix to rank one using the SVD (ami_resreduce.m).

    Parameters
    ----------
    A_fit : array_like, (N, No, Ni)
    mode_params : array_like, (N, 3), optional
        Needed for res_reduce='phi'.
    res_reduce : {'R1', 'raw', 'phi'}
        'phi' additionally enforces reciprocity using drive points Ps.
    Ps : sequence of int, optional
        0-based output indices of the drive points (one per input).

    Returns
    -------
    A_out : ndarray, (N, No, Ni)
        Rank-one residues.
    SR : ndarray
        Singular value ratios S(j)/S(1) of the last residue matrix, padded
        with zeros to at least length 2.
    Phi_fit : ndarray (No, N) or None
        Mode vectors (res_reduce='phi' only).
    """
    A = as3d(A_fit)
    A_out = np.zeros(A.shape, dtype=complex)
    phi_mode = str(res_reduce).lower() == 'phi'
    Phi_fit = np.zeros((A.shape[1], A.shape[0]), dtype=complex) if phi_mode else None
    SR = np.array([1.0])
    for k in range(A.shape[0]):
        U, S, Vh = np.linalg.svd(A[k], full_matrices=False)
        SR = S / S[0]
        A_out[k] = S[0] * np.outer(U[:, 0], Vh[0, :])
        if phi_mode:
            Ps_ = np.asarray(Ps)
            lam = mode_params[k, 2]
            u = U[Ps_, 0]
            al_1 = np.sqrt((np.conj(u) @ (np.conj(Vh[0, :]) * S[0])) / (lam * (np.conj(u) @ u)))
            Phi_fit[:, k] = U[:, 0] * al_1
            A_out[k] = lam * np.outer(Phi_fit[:, k], Phi_fit[Ps_, k])
    if len(SR) < 2:
        SR = np.append(SR, np.zeros(2 - len(SR)))
    return A_out, SR, Phi_fit
