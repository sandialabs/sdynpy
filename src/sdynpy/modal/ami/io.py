"""File input/output for AMI: UFF loading and MATLAB-compatible restart files.

MATLAB interchange uses a struct named ``AMIS`` with fields D, M and S (written
by the MATLAB ami_save.m and read by ami_restart.m).  Index fields are 1-based
in MATLAB and 0-based in Python; they are converted here.
"""

import os

import numpy as np
import scipy.io

from .settings import AMISettings
from .utils import as3d

# Fields holding (0-based) indices in Python
_INDEX_FIELDS_M = ('m_bands', 'zero_pts')
_INDEX_FIELDS_SUB = ('fit_band', 'lbub')
_SKIP_D = ('X', 'Xc', 'X_sum', 'X_MIR', 'ws_MIR', 'wsplot_MIR')


def load_uff(path):
    """Load FRFs (dataset 58) from a UFF/UNV file and form the FRF matrix.

    Uses sdynpy to read the file and byusdrg.uffFRFMatrix to assemble it.

    Returns
    -------
    H : ndarray, (Nf, No, Ni)
    ws : ndarray, (Nf,)  rad/s
    rsps, refs : byusdrg ChannelSet
        Response and reference node/direction and names (e.g. '+3z').
    """
    from sdynpy.fileio.sdynpy_uff import readunv
    from byusdrg import uffFRFMatrix
    data = readunv(str(path), datasets=[58])
    if 58 not in data or not len(data[58]):
        raise ValueError(f'No FRF datasets (type 58) found in {path}')
    H, ws, rsps, refs = uffFRFMatrix(data[58])
    return as3d(H), np.asarray(ws).ravel(), rsps, refs


# ------------------------------------------------------------------ export
def _to_mat(v):
    """Convert a Python value to something scipy.io.savemat writes sensibly."""
    from .ami import Struct
    if v is None:
        return np.zeros((0, 0))
    if isinstance(v, Struct):
        v = v.to_dict()
    if isinstance(v, dict):
        return {k: _to_mat(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        if len(v) and all(isinstance(x, str) for x in v):
            return np.array(v, dtype=object)
        if len(v) and any(isinstance(x, (dict, Struct)) or x is None for x in v):
            arr = np.empty((len(v),), dtype=object)
            for k, x in enumerate(v):
                arr[k] = _to_mat(x) if x is not None else np.zeros((0, 0))
            return arr
        return _to_mat(np.asarray(v))
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    # MATLAB integer classes propagate through arithmetic/concatenation
    # (e.g. [mode_params, curr_step] would become int64), so write doubles.
    if isinstance(v, (int, np.integer)):
        return float(v)
    if isinstance(v, np.ndarray) and v.dtype.kind in 'iu':
        return v.astype(float)
    return v


def to_matlab(obj):
    """Return the AMIS struct (dict with D, M, S) for a MATLAB restart file."""
    from .ami import Struct
    D = {k: v for k, v in vars(obj.D).items() if k not in _SKIP_D}
    M = Struct.from_dict(obj.M.to_dict())
    for f in _INDEX_FIELDS_M:
        if f in M and M.get(f) is not None:
            setattr(M, f, np.asarray(getattr(M, f), dtype=float) + 1)
    if 'CurrSub' in M and M.CurrSub.get('InBand') is not None:
        M.CurrSub.InBand = np.asarray(M.CurrSub.InBand, dtype=float) + 1
    if 'SubData' in M:
        for sd in M.SubData:
            if sd is not None:
                for f in _INDEX_FIELDS_SUB:
                    if f in sd:
                        setattr(sd, f, np.asarray(getattr(sd, f), dtype=float) + 1)
    S = obj.S.to_dict()
    if S.get('Ps') is not None:
        S['Ps'] = np.asarray(S['Ps'], dtype=float) + 1
    return {'D': _to_mat(D), 'M': _to_mat(M), 'S': _to_mat(S)}


def save_mat(obj, path):
    """Save a MATLAB restart file (struct AMIS), readable by ami_restart.m."""
    scipy.io.savemat(str(path), {'AMIS': to_matlab(obj)}, oned_as='column',
                     do_compression=True)


# ------------------------------------------------------------------ import
def _from_mat(v):
    """Convert loadmat (squeeze_me=True, struct_as_record=False) output."""
    from .ami import Struct
    if isinstance(v, scipy.io.matlab.mat_struct):
        return Struct(**{k: _from_mat(getattr(v, k)) for k in v._fieldnames})
    if isinstance(v, np.ndarray):
        if v.dtype == object:
            return [_from_mat(x) for x in v.ravel()]
        if v.dtype.kind in 'US':
            return str(v) if v.ndim == 0 else [str(x) for x in v.ravel()]
        if v.size == 0:
            return None
        if v.ndim == 0:
            return v.item()
        return v
    if isinstance(v, (np.generic,)):
        return v.item()
    return v


def from_matlab(AMIS, ui=None):
    """Create an AMIOBJ from a MATLAB AMIS struct (as loaded by scipy)."""
    from .ami import AMIOBJ, Struct
    if isinstance(AMIS, _Wrap):
        s = Struct(**{k: _from_mat(getattr(AMIS, k)) for k in AMIS._fieldnames})
    else:
        s = _from_mat(AMIS)
    obj = AMIOBJ()
    D, M = s.D, s.get('M', Struct())
    D.H = as3d(np.asarray(D.H)).astype(complex)
    D.ws = np.asarray(D.ws, dtype=float).ravel()
    Nf, No, Ni = D.H.shape
    D.Nf, D.No, D.Ni = Nf, No, Ni
    if 'Hc' in D:
        D.Hc = np.asarray(D.Hc, dtype=float).ravel()
    if 'zs' in D:
        D.zs = np.asarray(D.zs).ravel()

    Sd = vars(s.S) if isinstance(s.S, Struct) else dict(s.S)
    if Sd.get('Ps') is not None:
        Sd['Ps'] = list(np.atleast_1d(Sd['Ps']).astype(int) - 1)
    if 'Refs' in Sd and Sd['Refs'] is not None:
        Sd['Refs'] = list(np.atleast_1d(Sd['Refs']).astype(int))
    for b in ('OMA', 'OMARealRes'):
        if b in Sd:
            Sd[b] = bool(Sd[b])
    S = AMISettings.from_dict(Sd)
    S.validate()
    D.wsplot = D.ws / S.FreqScale

    if 'mode_store' in M and M.mode_store is not None:
        M.mode_store = np.asarray(M.mode_store, dtype=complex).reshape(-1, 4)
        N = len(M.mode_store)
        M.A_store = np.asarray(M.A_store, dtype=complex).reshape(N, No, Ni)  # undo squeeze
        if 'B_store' in M and M.B_store is not None:
            M.B_store = np.asarray(M.B_store, dtype=complex).reshape(N, No, Ni)
        M.m_bands = (np.asarray(M.m_bands).reshape(-1, 2) - 1).astype(int)
    else:
        M.remove('mode_store', 'A_store', 'B_store', 'm_bands')
    if M.get('zero_pts') is not None:
        M.zero_pts = list(np.atleast_1d(M.zero_pts).astype(int) - 1)
    if M.get('X_model') is not None:
        Xm = np.asarray(M.X_model, dtype=complex)
        if S.LM == 'off':
            Xm = Xm.reshape(Nf, No, Ni, -1)
        elif Xm.ndim < 3:
            Xm = Xm.reshape(Nf, No, Ni)
        M.X_model = Xm
    else:
        M.remove('X_model')
    if M.get('LRUR') is not None:
        M.LRUR = np.asarray(M.LRUR, dtype=complex).reshape(2, No, Ni)
        M.X_LRUR = np.asarray(M.X_LRUR, dtype=complex).reshape(Nf, No, Ni)
    if 'SubData' in M:
        sub = M.SubData if isinstance(M.SubData, list) else [M.SubData]
        for sd in sub:
            if isinstance(sd, Struct):
                for f in _INDEX_FIELDS_SUB:
                    if sd.get(f) is not None:
                        setattr(sd, f, np.atleast_1d(sd.get(f)).astype(int) - 1)
        M.SubData = sub
    cs = M.get('CurrSub', Struct())
    n = len(M.mode_store) if 'mode_store' in M else 0
    M.CurrSub = Struct(curr_mode=int(cs.get('curr_mode', n + 1)),
                       curr_step=int(cs.get('curr_step', 1)))
    st = M.get('Status')
    M.Status = Struct(Isol=st.get('Isol', 'notcurrent') if isinstance(st, Struct) else 'notcurrent')

    obj.D, obj.M, obj.S = D, M, S
    obj.V = Struct(title_str='Initial Data')
    Hc = D.Hc if 'Hc' in D else None
    if Hc is None:
        from .utils import comp_frf
        D.Hc = Hc = comp_frf(D.H)
    obj.V.YLim = [0.6 * Hc[Hc > 0].min(), 1.1 * Hc.max()]
    if ui is not None:
        obj.attach_ui(ui)
    return obj


def load_mat(path, ui=None):
    """Load a MATLAB restart file containing the struct AMIS (or D, M, S)."""
    d = scipy.io.loadmat(str(path), squeeze_me=True, struct_as_record=False)
    if 'AMIS' in d:
        return from_matlab(d['AMIS'], ui)
    if all(k in d for k in ('D', 'M', 'S')):  # saved with save(...,'-struct','AMIS')
        return from_matlab(_Wrap(D=d['D'], M=d['M'], S=d['S']), ui)
    if 'AMID' in d or any(k.startswith('__function_workspace') for k in d):
        raise ValueError(
            f'{os.path.basename(str(path))} contains a MATLAB AMIOBJ object, which cannot be read '
            'outside MATLAB.  Re-save it in MATLAB with the updated ami_save.m (which also writes '
            "the struct 'AMIS'), or run:  AMIS = struct('D',AMID.D,'M',AMID.M,'S',AMID.S); "
            "save('file.mat','AMIS')")
    raise ValueError(f'No AMIS struct found in {path}')


class _Wrap:
    """Minimal stand-in for a mat_struct holding D, M, S."""
    _fieldnames = ['D', 'M', 'S']

    def __init__(self, **kw):
        self.__dict__.update(kw)


def ami_restart(path=None, gui=True, ui=None, block=None):
    """Restart AMI from a file saved with AMIOBJ.save (.pkl) or save_mat / the
    MATLAB ami_save.m (.mat).  Opens a file dialog if path is None (GUI only)."""
    from .ami import AMIOBJ
    if ui is None:
        if gui:
            from .gui import QtUI
            ui = QtUI()
        else:
            from .ui import AMIUI
            ui = AMIUI()
    if path is None:
        from .gui import QtWidgets
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            None, 'Locate the Restart File', '', 'AMI files (*.pkl *.mat)')
        if not path:
            return None
    path = str(path)
    if path.lower().endswith('.mat'):
        obj = load_mat(path, ui)
    else:
        obj = AMIOBJ.load(path, ui)
    ui.plot_main(None, None, 'init')
    if obj.n_modes and 'X_model' in obj.M:
        obj.V.title_str = 'Composite of Residual and Original Data'
        ui.plot_main(None, None, 'AfterIsol')
    if hasattr(ui, 'show'):
        ui.show(block=block)
    return obj
