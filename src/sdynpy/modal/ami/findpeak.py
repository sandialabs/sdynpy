"""Peak data identification (ami_findpeak.m)."""

import warnings
import numpy as np


def _band(ws, lam_prev, bws):
    return np.nonzero((ws > lam_prev.imag - bws * abs(lam_prev.real)) &
                      (ws < lam_prev.imag + bws * abs(lam_prev.real)))[0]


def ami_findpeak(H_comp, ws, num_pts, np_=0, lam_prev=None):
    """Identify the data near the peak of a composite FRF for use in fitting.

    Parameters
    ----------
    H_comp : array_like, (Nf,)
        Composite FRF magnitude.
    ws : array_like, (Nf,)
        Frequency vector (rad/s).
    num_pts : float
        If 0, all points are used.  If < 1, a level: all points around the
        peak with abs(H) > num_pts*abs(H(peak)) are used.  Otherwise the
        number of points on each side of the peak.
    np_ : int
        Noise points: number of sequential points that must also be below the
        level (AMISettings.NoisePoints).
    lam_prev : complex, optional
        Previous eigenvalue estimate.  If given, the peak is sought within 2,
        3 or 5 bandwidths of it.

    Returns
    -------
    lowbnd, upbnd : int
        0-based, inclusive indices of the band.
    warn_flags : list of 2 numbers
        warn_flags[0] != 0: edge hit when finding the peak data.
        warn_flags[1]: number of bandwidths (3, 5 or inf) needed to find the
        peak near lam_prev (0 if 2 sufficed).
    wp_indx : int
        0-based index of the peak.
    """
    Hc = np.abs(np.asarray(H_comp).ravel())
    ws = np.asarray(ws).ravel().real
    N = len(Hc)
    warn_flags = [0, 0]

    if lam_prev is not None and num_pts != 0:
        lam_prev = complex(lam_prev)

        def search(bws):
            band = _band(ws, lam_prev, bws)
            if len(band) == 0:
                return band, None, True
            k = int(np.argmax(Hc[band]))
            return band, Hc[band][k], k == len(band) - 1

        band, abs_max, err = search(2)
        if err:
            warn_flags[1] = 3  # more than 2 BW needed to find peak
            band, abs_max, err = search(3)
            if err:
                warn_flags[1] = 5
                band, abs_max, err = search(5)
                if len(band) == 0:
                    warnings.warn('No peak found within 5 BW of eigenvalues - Taking entire FRF')
                    abs_max = Hc.max()
                    warn_flags[1] = np.inf
        wp_indx = int(np.nonzero(Hc == abs_max)[0][0])
    else:
        wp_indx = int(np.argmax(Hc))

    if num_pts < 1 and num_pts != 0:
        # Use the points whose magnitude exceeds the level
        lev = abs(num_pts * Hc[wp_indx])
        npts = int(np_)

        kk = wp_indx
        while Hc[kk] > lev or np.mean(Hc[kk:min(kk + npts, N - 1) + 1]) > lev:
            kk += 1
            if kk > N - 1:  # edge of data
                kk = N - 1
                warn_flags[0] = 1
                break
            if kk + npts > N - 1:
                break
        upbnd = kk

        kk = wp_indx
        while Hc[kk] > lev or np.mean(Hc[max(kk - npts, 0):kk + 1]) > lev:
            kk -= 1
            if kk < 0:  # edge of data
                kk = 0
                warn_flags[0] = 1
                break
            if kk - npts < 0:
                break
        lowbnd = kk

    elif num_pts == 0:
        lowbnd, upbnd = 0, N - 1
    else:
        num_pts = int(num_pts)
        lowbnd = max(0, wp_indx - num_pts)
        upbnd = min(N - 1, wp_indx + num_pts)

    if ws[lowbnd] == 0:  # can't use zero frequency later
        lowbnd += 1

    return lowbnd, upbnd, warn_flags, wp_indx
