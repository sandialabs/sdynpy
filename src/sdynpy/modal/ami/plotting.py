"""Matplotlib plotting for AMI (AMIG_MainPlot.m, mult_cnplot.m, ...).

These functions draw on axes/figures they are given, so they are used both by
the Qt GUI and off-screen in tests.
"""

import numpy as np
from matplotlib import cm, rcParams

from byusdrg import LMS_sum_FRFs, CMIF
from .utils import comp_frf, mfrfcond, sum_modes, as3d
from .models import ss_model

GRAY = (0.3, 0.3, 0.3)
GREEN = (0, 0.5, 0)


def _colors(ax, N):
    cols = list(rcParams['axes.prop_cycle'].by_key().get('color', [f'C{k}' for k in range(10)]))
    if len(cols) < N:
        cols = list(cols) + [cm.jet(x) for x in np.linspace(0, 1, N - len(cols))]
    return cols


def mult_cnplot(ax, Xw, Xw_fit, A_fit, peak_band=None, label='Mode S.'):
    """Composite Nyquist plot of the data versus the fit for each mode.

    One line is shown for each mode in Xw_fit (Nf, No, Ni[, N]) and A_fit
    (N, No, Ni).  The data for mode k are Xw minus the fits of all other modes,
    condensed using A_fit[k] (mfrfcond).  peak_band points are shown as dots.
    """
    Xw = as3d(Xw)
    Xw_fit = np.asarray(Xw_fit)
    if Xw_fit.ndim == 3:
        Xw_fit = Xw_fit[..., np.newaxis]
    A_fit = as3d(A_fit)
    N = Xw_fit.shape[3]
    if A_fit.shape[0] != N:
        raise ValueError('Number of modes in Xw_fit and A_fit do not match')
    cols = _colors(ax, N)
    total = Xw_fit.sum(axis=3)
    for ii in range(N):
        Xsub = total - Xw_fit[..., ii]
        Xwcn = mfrfcond(Xw - Xsub, A_fit[ii])
        ax.plot(Xwcn.real, Xwcn.imag, color=cols[ii])
        if peak_band is not None and len(peak_band):
            ax.plot(Xwcn[peak_band].real, Xwcn[peak_band].imag, '.', color=cols[ii])
    hl = []
    for ii in range(N):
        Xfcn = mfrfcond(Xw_fit[..., ii], A_fit[ii])
        hl += ax.plot(Xfcn.real, Xfcn.imag, ':o', color=cols[ii], ms=3,
                      label=f'{label}{ii + 1}')
    ax.set_title('Composite Nyquist Plots: Data-(solid) vs. Fit-(dotted)')
    ax.set_xlabel('Real')
    ax.set_ylabel('Imag')
    ax.legend(handles=hl, fontsize='small')


def _lrur_mir(obj):
    return obj.S.LRUR.lower() == 'on' and 'X_LRUR' in obj.M


def main_plot(ax1, ax2, obj, plot_what, fit_band, ptype):
    """Main AMI plots (AMIG_MainPlot.m): composite FRF (ax1) and Nyquist (ax2).

    ptype is 'init', 'sub', 'isol', 'afterisol' or 'lrur'.  plot_what names
    the M field holding the current fit ('SDOFSub', 'MDOFSub', 'IsolStep').
    """
    D, M, S, V = obj.D, obj.M, obj.S, obj.V
    ptype = ptype.lower()
    ax1.cla()
    hls = []
    if ptype == 'init':
        hls += ax1.semilogy(D.wsplot, D.Hc, 'b-')
        names = None
    elif ptype == 'sub':
        P = getattr(M, plot_what)
        Xf = sum_modes(P.X_fit)
        hls += ax1.semilogy(D.wsplot, D.Hc, color=GRAY, label='Data')
        hls += ax1.plot(D.wsplot, D.Xc, 'b-', label='Subtraction Residual')
        hls += ax1.plot(D.wsplot, comp_frf(Xf), '.:', color=GREEN, ms=3, label='Fit')
        hls += ax1.plot(D.wsplot[fit_band], D.Xc[fit_band], 'r.', label='Peak')
        hls += ax1.plot(D.wsplot, comp_frf(D.X - Xf), color=(1, 0.3, 0.3), label='Residual-Fit')
        names = True
    elif ptype == 'isol':
        P = getattr(M, plot_what)
        Xf = sum_modes(P.X_fit)
        if _lrur_mir(obj):
            Xf = Xf + M.X_LRUR_MIR
        hls += ax1.semilogy(D.wsplot, D.Hc, color=GRAY, label='Data')
        hls += ax1.plot(D.wsplot_MIR, D.Xc, 'b-', label='Isolation Residual')
        hls += ax1.plot(D.wsplot_MIR, comp_frf(Xf), '.:', color=GREEN, ms=3, label='Fit')
        hls += ax1.plot(D.wsplot_MIR[fit_band], D.Xc[fit_band], 'r.', label='Peak')
        hls += ax1.plot(D.wsplot_MIR, comp_frf(D.X - Xf), color=(1, 0.1, 0.1), label='Residual-Fit')
        names = True
    elif ptype in ('afterisol', 'lrur'):
        Xf = model_sum(obj)
        if ptype == 'lrur' or _lrur_mir(obj):
            Xf = Xf + M.X_LRUR
        hls += ax1.semilogy(D.wsplot, D.Hc, color=GRAY, label='Data')
        hls += ax1.plot(D.wsplot, comp_frf(Xf), '.:', color=GREEN, ms=3, label='Fit')
        hls += ax1.plot(D.wsplot, comp_frf(D.H - Xf), color=(1, 0.1, 0.1), label='Data-Fit')
        names = True
    else:
        raise ValueError(f'Unknown plot type {ptype}')
    for h in hls:
        h.set_linewidth(2)
    ax1.set_ylim(V.YLim)
    ax1.grid(True, which='both', alpha=0.3)
    if names:
        ax1.legend(fontsize='small')
    ax1.set_title(V.title_str, fontweight='bold')
    ax1.set_xlabel(f'Frequency ({S.flabel})', fontweight='bold')

    ax2.cla()
    if ptype == 'init':
        Hs = LMS_sum_FRFs(D.H)
        ax2.plot(Hs.real, Hs.imag)
        _nyq_labels(ax2, 'Complex Sum(abs) FRFs')
    elif ptype == 'sub':
        P = getattr(M, plot_what)
        mult_cnplot(ax2, D.X, P.X_fit, P.A_fit, fit_band)
        ax2.set_title('CNPs for Each Mode', fontweight='bold')
    elif ptype == 'isol':
        P = getattr(M, plot_what)
        Xf = np.asarray(P.X_fit)
        if Xf.ndim == 3:
            Xf = Xf[..., np.newaxis]
        if _lrur_mir(obj):
            Xf = Xf + M.X_LRUR_MIR[..., np.newaxis]
        mult_cnplot(ax2, D.X, Xf, P.A_fit, fit_band)
        ax2.set_title('CNPs for Each Mode', fontweight='bold')
    else:
        Xf = model_sum(obj)
        if ptype == 'lrur' or _lrur_mir(obj):
            Xf = Xf + M.X_LRUR
        Hs, Hs_fit = LMS_sum_FRFs(D.H), LMS_sum_FRFs(Xf)
        ax2.plot(Hs.real, Hs.imag, label='Data')
        ax2.plot(Hs_fit.real, Hs_fit.imag, '.:', label='Fit')
        _nyq_labels(ax2, 'Complex Sum(abs) FRFs')
        ax2.legend(fontsize='small')


def _nyq_labels(ax, title):
    ax.set_title(title, fontweight='bold')
    ax.set_xlabel(r'Re{H($\omega$)}', fontweight='bold')
    ax.set_ylabel(r'Im{H($\omega$)}', fontweight='bold')


def model_sum(obj):
    """Sum of the modal models over the full frequency range."""
    M = obj.M
    if 'X_model' in M and M.X_model is not None and np.size(M.X_model):
        return sum_modes(M.X_model)
    if 'mode_store' in M and len(M.mode_store):
        return obj.model(np.arange(len(M.mode_store)))
    return np.zeros_like(obj.D.H)


def viewfrfs_plot(ax_mag, ax_ph, ax_nyq, obj, no, ni):
    """Individual FRF H(no, ni) vs. the fit (update_viewfrfs_plot.m); 0-based no, ni."""
    D, M = obj.D, obj.M
    h = D.H[:, no, ni]
    Xf = model_sum(obj)[:, no, ni]
    if 'X_LRUR' in M:
        Xf = Xf + M.X_LRUR[:, no, ni]
    title = f'Viewing individual FRFs: H({no + 1},{ni + 1})'
    ax_mag.cla()
    hls = ax_mag.semilogy(D.wsplot, np.abs(h), color=GRAY, label='Data')
    hls += ax_mag.plot(D.wsplot, np.abs(Xf), '.:', color=GREEN, ms=3, label='Fit')
    hls += ax_mag.plot(D.wsplot, np.abs(h - Xf), color=(1, 0.1, 0.1), label='Data-Fit')
    for l in hls:
        l.set_linewidth(2)
    ah = np.abs(h)
    ax_mag.set_ylim(0.5 * ah[ah > 0].min(), 1.1 * ah.max())
    ax_mag.grid(True, which='both', alpha=0.3)
    ax_mag.set_ylabel('Magnitude')
    ax_mag.legend(fontsize='small')
    ax_mag.set_title(title, fontweight='bold')

    ax_ph.cla()
    ax_ph.plot(D.wsplot, np.degrees(np.angle(h)), color=GRAY)
    ax_ph.plot(D.wsplot, np.degrees(np.angle(Xf)), '.:', color=GREEN, ms=3)
    ax_ph.grid(True)
    ax_ph.set_ylabel('Phase (°)')
    ax_ph.set_xlabel(f'Frequency ({obj.S.flabel})', fontweight='bold')

    ax_nyq.cla()
    ax_nyq.plot(h.real, h.imag, color=GRAY, label='Data')
    ax_nyq.plot(Xf.real, Xf.imag, ':.', color=GREEN, label='Fit')
    _nyq_labels(ax_nyq, 'Nyquist Plot')
    ax_nyq.legend(fontsize='small')


def convergence_plot(fig, wn_conv, z_conv, freq_scale):
    """Convergence of wn and zeta during isolation, normalized by the final values."""
    fig.clf()
    its = np.arange(1, wn_conv.shape[1] + 1)
    for k, (conv, lbl) in enumerate([(wn_conv, r'$\omega_n / \omega_{n,final}$'),
                                     (z_conv, r'$\zeta / \zeta_{final}$')]):
        ax = fig.add_subplot(2, 1, k + 1)
        with np.errstate(divide='ignore', invalid='ignore'):
            cs = conv / conv[:, -1:]
        ax.plot(its, cs.T)
        for nm in range(cs.shape[0]):
            ax.text(1, cs[nm, 0], f'{wn_conv[nm, -1] / freq_scale:.4g}')
        ax.grid(True)
        ax.set_ylabel(lbl)
        if k == 0:
            ax.set_title(r'Convergence of $\omega_n$, $\zeta$')
    ax.set_xlabel('Iteration')


def isol_resid_plot(fig, obj, k):
    """Isolation residual of mode k (0-based) vs. its fit (ami_plotisolresid.m)."""
    M, D = obj.M, obj.D
    ws = D.ws
    mode_fit = ss_model(M.mode_store[k, 2], M.A_store[k:k + 1], ws, obj.S.DVA, 's')
    isolresid = D.H - model_sum(obj) + mode_fit  # data with all other modes removed
    fig.clf()
    gs = fig.add_gridspec(1, 3)
    ax = fig.add_subplot(gs[0, :2])
    ax.semilogy(ws / 2 / np.pi, comp_frf(isolresid), 'b-')
    ax.plot(ws / 2 / np.pi, comp_frf(mode_fit), '.:', color=GREEN, ms=3)
    ax.grid(True, which='both', alpha=0.3)
    ax.set_title(f'Mode # {k + 1}, at {M.mode_store[k, 0].real / 2 / np.pi:.5g} Hz',
                 fontweight='bold')
    ax.set_xlabel('Frequency (Hz)', fontweight='bold')
    ax2 = fig.add_subplot(gs[0, 2])
    mult_cnplot(ax2, isolresid, mode_fit, M.A_store[k:k + 1], label='Mode ')
    ax2.set_title('Composite Nyquist', fontweight='bold')


def cmif_plot(ax, obj):
    """CMIF of the data (AMI-Menu > View CMIF)."""
    S, _, _ = CMIF(np.transpose(obj.D.H, (1, 2, 0)))
    ax.semilogy(obj.D.wsplot, S)
    ax.grid(True, which='both', alpha=0.3)
    ax.set_xlabel(f'Frequency ({obj.S.flabel})')
    ax.set_ylabel('Magnitude of Singular Values')
    ax.set_title('Complex Mode Indicator Function')
    ax.legend([str(k + 1) for k in range(S.shape[1])], fontsize='small')


def compdps_plot(ax, obj):
    """Composite FRF for each drive point (AMI-Menu > View CompDPs)."""
    ax.semilogy(obj.D.wsplot, np.mean(np.abs(obj.D.H), axis=1))
    ax.grid(True, which='both', alpha=0.3)
    ax.set_xlabel(f'Frequency ({obj.S.flabel})')
    ax.set_title('Composites of Drive Points')
    ax.legend([str(k + 1) for k in range(obj.D.Ni)], fontsize='small')
