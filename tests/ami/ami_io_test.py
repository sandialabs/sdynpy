"""File I/O: UFF data through sdpy.AMI, MATLAB restart files, and the isolation cross-check."""

import numpy as np
import pytest

import os

import scipy.io

import sdynpy as sdpy
from sdynpy.modal.ami import AMIOBJ, ScriptedUI, load_mat, ss_model
from conftest import load_amis_fixture


@pytest.mark.parametrize('matlab_indexing', [True, False])
def test_isolation_matches_matlab(monkeypatch, matlab_indexing):
    """Python and MATLAB ami_isolate from the same subtraction result.

    py_subtraction.mat: written by Python (make_isolation_fixture.py)
    ml_isolation.mat:   MATLAB loaded it, ran ami_isolate and saved AMIS

    MATLAB ami_isolate passes obj.D.ws(SrchBand) to ami_findpeak, but SrchBand
    holds positions within mir_band, not indices into ws.  For this data
    ws(1) = 0, so the zero-frequency check drops the first point of every band.
    Reproducing that indexing must give identical results; the corrected Python
    version differs slightly.
    """
    import sdynpy.modal.ami.isolation as iso
    obj = load_amis_fixture('py_subtraction.mat', ScriptedUI())
    assert obj.M.Status.Isol == 'notcurrent'
    if matlab_indexing:
        orig = iso.ami_findpeak
        monkeypatch.setattr(iso, 'ami_findpeak', lambda Hc, w, n, p, lam: orig(
            Hc, obj.D.ws[obj.M.IsolStep.SrchBand], n, p, lam))
    obj.ami_isolate()
    ml = load_amis_fixture('ml_isolation.mat', ScriptedUI())
    assert ml.M.Status.Isol == 'current'
    assert ml.n_modes == obj.n_modes
    lam_py, lam_ml = obj.M.mode_store[:, 2], ml.M.mode_store[:, 2]
    err = np.max(np.abs(lam_py - lam_ml) / np.abs(lam_ml))
    if not matlab_indexing:
        assert err < 1e-4
        return
    assert err < 1e-12
    assert np.linalg.norm(obj.M.A_store - ml.M.A_store) / np.linalg.norm(ml.M.A_store) < 1e-6
    assert np.array_equal(obj.M.m_bands, ml.M.m_bands)
    assert np.array_equal(obj.M.mode_store[:, 3], ml.M.mode_store[:, 3])
    # MATLAB's model of its modes is not kept in the (trimmed) fixture; rebuild it
    X_ml = ml.model(sum_flag='s' if obj.S.LM == 'on' else 'i')
    assert np.allclose(obj.M.X_model, X_ml, rtol=1e-6, atol=1e-8 * abs(X_ml).max())


def test_mat_roundtrip(beam, tmp_path):
    from ami_workflow_test import run
    obj, ui = run(beam, n_max=4)
    obj.ami_autosub('auto')
    obj.ami_isolate()
    p = tmp_path / 'r.mat'
    obj.save_mat(p)
    o2 = AMIOBJ.load(p, ScriptedUI())
    assert np.allclose(o2.M.mode_store, obj.M.mode_store)
    assert np.allclose(o2.M.A_store, obj.M.A_store)
    assert np.array_equal(o2.M.m_bands, obj.M.m_bands)
    assert o2.M.CurrSub.curr_mode == obj.M.CurrSub.curr_mode
    assert o2.S.FRF_RF == obj.S.FRF_RF and o2.S.Ts is None and o2.S.OMA is False
    assert len(o2.M.SubData) == len(obj.M.SubData)
    assert np.array_equal(o2.M.SubData[0].fit_band, obj.M.SubData[0].fit_band)


def test_matlab_object_file_gives_help(tmp_path):
    # Files saved by old versions of the MATLAB ami_save.m hold only the AMID object
    p = tmp_path / 'old.mat'
    scipy.io.savemat(p, {'AMID': np.zeros(3)})
    with pytest.raises(ValueError, match='AMIS'):
        load_mat(p)


def _write_uff(path, f, H, nodes_out, nodes_in):
    from sdynpy.fileio.sdynpy_uff import dataset_58 as d58
    txt = []
    for j, rn in enumerate(nodes_out):
        for k, fn in enumerate(nodes_in):
            ds = d58.Sdynpy_UFF_Dataset_58(
                'id1', 'id2', 'id3', 'id4', 'id5', 4, 1, 1, 0, 'resp', rn, 3, 'ref', fn, 3,
                18, 0, 0, 0, 'Frequency', 'Hz', 12, 1, 0, 0, 'Accel', 'g', 13, 0, 1, 0,
                'Force', 'N', 0, 0, 0, 0, '', '', 0.0, f, H[:, j, k])
            txt.append('    -1\n    58\n' + ds.write_string() + '    -1\n')
    open(path, 'w').write(''.join(txt))


def test_uff_frfs_through_sdynpy(tmp_path):
    """FRFs read from a universal file into a TransferFunctionArray, identified with sdpy.AMI."""
    wn = 2 * np.pi * np.array([50.0, 120.0])
    zt = np.array([0.01, 0.02])
    lam = -zt * wn + 1j * wn * np.sqrt(1 - zt ** 2)
    rng = np.random.default_rng(3)
    phi = rng.standard_normal((2, 4))
    A = (phi[:, :, None] * phi[:, [0, 2]][:, None, :]) / (2j * lam.imag)[:, None, None]
    f = np.linspace(0, 200, 801)
    H = ss_model(lam, A, 2 * np.pi * f, 'A')
    p = tmp_path / 'synth.uff'
    _write_uff(p, f, H, [1, 2, 3, 4], [1, 3])
    frfs = sdpy.data.from_unv(sdpy.unv.readunv(str(p)))
    ui = ScriptedUI(lambda k, p_, o: 'No' if 'Continue' in p_ or 'higher' in p_ else 'Yes')
    obj = sdpy.AMI(frfs, ui=ui)
    assert obj.D.H.shape == (801, 4, 2)
    assert np.allclose(obj.D.ws, 2 * np.pi * f)
    assert np.allclose(obj.D.H, H, rtol=1e-6, atol=1e-9)
    assert obj.response_coordinate.string_array().tolist() == ['1Z+', '2Z+', '3Z+', '4Z+']
    assert obj.reference_coordinate.string_array().tolist() == ['1Z+', '3Z+']
    obj.ami_autosub('auto')
    obj.ami_isolate()
    fn, zt_, shp, res = obj.modal_params()
    for f0, z0 in zip(wn / 2 / np.pi, zt):
        k = np.argmin(abs(fn - f0))
        assert abs(fn[k] - f0) / f0 < 1e-6 and abs(zt_[k] - z0) / z0 < 1e-4
