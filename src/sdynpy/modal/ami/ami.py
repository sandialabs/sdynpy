"""The AMIOBJ object and the amio() entry point (AMIOBJ.m, amio.m)."""

import copy
import pickle
import warnings
from types import SimpleNamespace

import numpy as np

from ...signal_processing.sdynpy_complex import fit_complex_angle
from .settings import AMISettings
from .utils import as3d, comp_frf, hdm
from .models import ss_model, csd_model
from .ui import AMIUI
from .subtraction import SubtractionMixin
from .isolation import IsolationMixin


class Struct(SimpleNamespace):
    """Attribute container standing in for a MATLAB struct."""

    def __contains__(self, name):
        return hasattr(self, name)

    def get(self, name, default=None):
        return getattr(self, name, default)

    def remove(self, *names):
        """Remove fields if present (MATLAB rmfield inside try)."""
        for n in names:
            if hasattr(self, n):
                delattr(self, n)

    def copy(self):
        return copy.copy(self)

    def to_dict(self):
        out = {}
        for k, v in vars(self).items():
            if isinstance(v, Struct):
                v = v.to_dict()
            elif isinstance(v, list):
                v = [x.to_dict() if isinstance(x, Struct) else x for x in v]
            out[k] = v
        return out

    @classmethod
    def from_dict(cls, d):
        s = cls()
        for k, v in d.items():
            if isinstance(v, dict):
                v = cls.from_dict(v)
            elif isinstance(v, list):
                v = [cls.from_dict(x) if isinstance(x, dict) else x for x in v]
            setattr(s, k, v)
        return s


class AMIOBJ(SubtractionMixin, IsolationMixin):
    """Container and driver for the Algorithm of Mode Isolation.

    Attributes
    ----------
    D : Struct
        Data: H (Nf, No, Ni), ws (Nf,), Hc, wsplot, working residual X, ...
    M : Struct
        Modes: mode_store (N, 4) complex [wn, zeta, lambda, group #],
        A_store (N, No, Ni) residues, m_bands (N, 2) 0-based fit bands, ...
    S : AMISettings
        Settings.
    V : Struct
        View state (title, y-limits, ...).  GUI handles live in ``ui``.
    ui : AMIUI
        User interface used for prompts and plots.
    """

    def __init__(self, H=None, ws=None, settings=None, ui=None):
        self.D = Struct()
        self.M = Struct()
        self.S = AMISettings() if settings is None else settings
        self.V = Struct()
        self.ui = None
        if H is not None:
            self._init_data(H, ws)
        self.attach_ui(ui if ui is not None else AMIUI())

    # ------------------------------------------------------------ set up
    def _init_data(self, H, ws):
        """Data checks and initialization done in amio.m."""
        D, S = self.D, self.S
        D.H = as3d(np.asarray(H)).astype(complex)
        D.ws = np.asarray(ws, dtype=float).ravel()
        D.Nf, D.No, D.Ni = D.H.shape
        if D.Nf < D.No:
            warnings.warn('More References than Freq. Points, Check Input Format Convention')
        if len(D.ws) != D.Nf:
            raise ValueError(f'ws has {len(D.ws)} points but H has {D.Nf} frequency lines')

        S.validate()
        if S.Ts is not None:
            # z/i is substituted for omega so that i*omega = i*z/i = z
            D.zs = -1j * np.exp(1j * D.ws * S.Ts)

        D.dw = D.ws[1] - D.ws[0]
        D.Hc = comp_frf(D.H)
        D.wsplot = D.ws / S.FreqScale
        self.M.CurrSub = Struct(curr_mode=1, curr_step=1)
        self.M.Status = Struct(Isol='notcurrent')
        self.V.title_str = 'Initial Data'
        Hc = D.Hc
        self.V.YLim = [0.6 * Hc[Hc > 0].min(), 1.1 * Hc.max()]

    def attach_ui(self, ui):
        """Attach a user interface (AMIUI, ScriptedUI or QtUI)."""
        self.ui = ui
        ui.attach(self)
        return ui

    # ------------------------------------------------------- mode helpers
    @property
    def n_modes(self):
        return len(self.M.mode_store) if 'mode_store' in self.M else 0

    def model_from(self, lam, A, B=None, idx=None, sum_flag='s'):
        """FRF (or CSD) model of the given modes over ws[idx] (all if idx is None).

        Handles continuous/discrete time and OMA like the repeated blocks in
        the MATLAB code.  lam are continuous-time eigenvalues."""
        S, D = self.S, self.D
        if S.Ts is None:
            w = D.ws if idx is None else D.ws[idx]
            if S.OMA:
                return csd_model(lam, A, B, w, S.DVA, sum_flag)
            return ss_model(lam, A, w, S.DVA, sum_flag)
        z = D.zs if idx is None else D.zs[idx]
        return hdm(ss_model(np.exp(np.asarray(lam) * S.Ts), A, z, S.DVA, sum_flag), 1j * z)

    def model(self, m_inds=None, idx=None, sum_flag='s'):
        """Model of stored modes m_inds (0-based; all if None) over ws[idx]."""
        M = self.M
        if m_inds is None:
            m_inds = np.arange(self.n_modes)
        m_inds = np.atleast_1d(m_inds)
        B = M.B_store[m_inds] if self.S.OMA else None
        return self.model_from(M.mode_store[m_inds, 2], M.A_store[m_inds], B, idx, sum_flag)

    def print_modes(self, header, n_its=None):
        """Log the mode table (used after isolation and elimination)."""
        M, S = self.M, self.S
        self.ui.log('')
        self.ui.log(header)
        self.ui.log(f'Mode:\t {S.fl2}n = \t zeta = \t lambda = \t norm(A) \t group #')
        for ii in range(self.n_modes):
            ms = M.mode_store[ii]
            self.ui.log(f'{ii + 1:g} \t {ms[0].real / S.FreqScale:8.5g} \t {ms[1].real:8.5g} \t '
                        f'{ms[2].real:8.5g} + i*{ms[2].imag:8.5g} \t '
                        f'{np.linalg.norm(M.A_store[ii]):8.5g} \t {ms[3].real:g}')

    # --------------------------------------------------------- results
    def modal_params(self):
        """Natural frequencies, damping ratios and mode shapes (ami_modalparam.m).

        Returns
        -------
        fn : ndarray (N,)
            Natural frequencies (Hz).
        zt : ndarray (N,)
            Damping ratios.
        shp : ndarray (No, N)
            Complex, unit-normalized mode shapes (columns); use shp.real for
            the real part.  Taken from the first drive point, since AMI forces
            all shapes to be identical.  Each shape is rotated in the complex
            plane so that it is as real as possible (total least squares fit of
            its angle, see
            :py:func:`sdynpy.signal_processing.sdynpy_complex.fit_complex_angle`).
        res : ndarray (N, No)
            Residues of the proportionally damped system, i.e. the numerators of
            H(w) = sum_k res_k / (-w^2 + 2i*w*zt_k*wn_k + wn_k^2).
        """
        M = self.M
        fn = M.mode_store[:, 0].real / (2 * np.pi)
        zt = M.mode_store[:, 1].real
        lam = M.mode_store[:, 2]
        A1 = M.A_store[:, :, 0]
        res = -2 * np.real(np.conj(lam)[:, None] * A1)
        shp = (A1 * np.exp(-1j * fit_complex_angle(A1, axis=1, method='tls'))).T
        shp = shp / np.linalg.norm(shp, axis=0)
        return fn, zt, shp, res

    # -------------------------------------------------------- save/load
    def save(self, path):
        """Save D, M and S so AMI can be restarted with :meth:`load` (ami_save.m)."""
        with open(path, 'wb') as f:
            pickle.dump({'D': self.D.to_dict(), 'M': self.M.to_dict(),
                         'S': self.S.to_dict()}, f)
        self.ui.log(f'Saved {path}. Use AMIOBJ.load (or ami_restart) to start AMI again with this data.')

    def save_mat(self, path):
        """Save a MATLAB restart file (struct AMIS) that ami_restart.m can read."""
        from .io import save_mat
        save_mat(self, path)
        self.ui.log(f'Saved {path}. Use ami_restart (MATLAB or Python) to start AMI again.')

    @classmethod
    def load(cls, path, ui=None):
        """Load an AMI restart file written by :meth:`save` (.pkl) or by
        :meth:`save_mat` / MATLAB ami_save.m (.mat)."""
        if str(path).lower().endswith('.mat'):
            from .io import load_mat
            return load_mat(path, ui, cls=cls)
        with open(path, 'rb') as f:
            d = pickle.load(f)
        obj = cls(ui=AMIUI())
        obj.D = Struct.from_dict(d['D'])
        obj.M = Struct.from_dict(d['M'])
        obj.S = AMISettings.from_dict(d['S'])
        obj.V = Struct(title_str='Initial Data')
        Hc = obj.D.Hc
        obj.V.YLim = [0.6 * Hc[Hc > 0].min(), 1.1 * Hc.max()]
        if ui is not None:
            obj.attach_ui(ui)
        return obj

    def __repr__(self):
        if 'H' not in self.D:
            return 'AMIOBJ(empty)'
        return (f'AMIOBJ(Nf={self.D.Nf}, No={self.D.No}, Ni={self.D.Ni}, '
                f'modes={self.n_modes}, isolation={self.M.Status.Isol})')


def amio(H, ws, settings=None, ui=None, gui=True, block=None, rsp_names=None, ref_names=None):
    """Create an AMIOBJ and start AMI (amio.m).

    Parameters
    ----------
    H : array_like
        FRFs, shape (Nf, No, Ni) or (Nf, No).
    ws : array_like
        Frequency vector in rad/s.
    settings : AMISettings, optional
        Defaults from :func:`amig_def_opts` if not given.
    ui : AMIUI, optional
        User interface.  If None and gui is True the Qt GUI is opened.
    gui : bool
        Open the Qt GUI when no ui is given (otherwise use the console UI).
    block : bool, optional
        For the Qt GUI, run the event loop until the window is closed.
        Default: block when not running inside IPython with a Qt event loop.
    rsp_names, ref_names : list of str, optional
        Labels of the responses (rows of H) and references (columns of H),
        e.g. '101X+'.  Stored in obj.D.rsp_names and obj.D.ref_names.

    Returns
    -------
    obj : AMIOBJ
        Modal parameters appear in obj.M as AMI is used (see
        :meth:`AMIOBJ.modal_params`).
    """
    settings = copy.copy(settings) if settings is not None else AMISettings()
    if ui is None:
        if gui:
            from .gui import QtUI
            ui = QtUI()
        else:
            ui = AMIUI()
    obj = AMIOBJ(H, ws, settings, ui)
    if rsp_names is not None:
        obj.D.rsp_names = [str(name) for name in rsp_names]
    if ref_names is not None:
        obj.D.ref_names = [str(name) for name in ref_names]
    ui.plot_main(None, None, 'init')
    if hasattr(ui, 'show'):
        ui.show(block=block)
    return obj
