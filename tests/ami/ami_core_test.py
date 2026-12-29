"""Numerical core of AMI compared against MATLAB AMIOBJ (core_fixtures.mat)."""

import numpy as np
import pytest

from sdynpy.modal.ami import (comp_frf, ami_findpeak, rfpm, rfpm_real, cf_msa, ssi_fd_amig,
                              rfp_extract_residues, ami_resreduce, ss_model, csd_model,
                              mfrfcond, find_ur_ami, mimo2simo_rs, simo2mimo_rs,
                              lms_sum_frfs, cmif)
from sdynpy.signal_processing.sdynpy_complex import fit_complex_angle

No, Ni = 20, 2


def relerr(a, b):
    """Relative error; non-finite entries (e.g. 1/(iw)^2 at w=0) must match exactly."""
    a, b = np.asarray(a).ravel(), np.asarray(b).ravel()
    fin = np.isfinite(b)
    assert np.array_equal(np.isfinite(a), fin)
    return np.linalg.norm(a[fin] - b[fin]) / np.linalg.norm(b[fin])


def mp(x):
    return np.asarray(x).reshape(-1, 3)


def A3(x, no=No, ni=Ni):
    return np.asarray(x).reshape(-1, no, ni)


def check_fit(py, ml, no=No, ni=Ni, tol_lam=1e-8, tol_A=1e-6):
    mp_py, A_py = py[0], py[1]
    mp_ml, A_ml = mp(ml.mode_params), A3(ml.A_fit, no, ni)
    assert mp_py.shape == mp_ml.shape
    assert relerr(mp_py[:, 2], mp_ml[:, 2]) < tol_lam
    assert relerr(A_py, A_ml) < tol_A


@pytest.fixture(scope='module')
def band1(core, beam):
    H, ws = beam
    lb, ub = core.band1 - 1
    return H[lb:ub + 1], ws[lb:ub + 1]


def test_reshape_roundtrip(beam):
    H, _ = beam
    X = mimo2simo_rs(H[:5])
    assert np.array_equal(X[:, No:2 * No], H[:5, :, 1])  # input-major stacking
    assert np.array_equal(simo2mimo_rs(X, Ni), H[:5])


def test_comp_frf(core, beam):
    H, _ = beam
    assert relerr(comp_frf(H), core.Hc) < 1e-12
    assert np.allclose(comp_frf(np.array([1 + 1j, -2])), [np.sqrt(2), 2])


@pytest.mark.parametrize('k', range(4))
def test_findpeak(core, beam, k):
    H, ws = beam
    c = core.findpeak[k]
    lb, ub, wf, wp = ami_findpeak(core.Hc, ws, c.num_pts, c.np)
    ml = c.out
    assert [lb + 1, ub + 1] == list(ml[:2])
    assert wp + 1 == ml[4]


def test_findpeak_lam_prev(core, beam):
    H, ws = beam
    c = core.findpeak_lam
    lb, ub, wf, wp = ami_findpeak(core.Hc, ws, 0.707, 0, c.lam_prev)
    assert [lb + 1, ub + 1, wf[1], wp + 1] == [c.out[0], c.out[1], c.out[3], c.out[4]]


@pytest.mark.parametrize('dva', 'DVA')
def test_rfpm_sdof(core, band1, dva):
    check_fit(rfpm(*band1, 1, dva=dva), getattr(core, 'rfpm_' + dva))


def test_rfpm_numerator_terms(core, band1):
    check_fit(rfpm(*band1, 1, dva='A', numerator_terms=1), core.rfpm_NT1)


@pytest.mark.parametrize('nm', [2, 3])
def test_rfpm_mdof(core, beam, nm):
    H, ws = beam
    lb, ub = core.band2 - 1
    check_fit(rfpm(H[lb:ub + 1], ws[lb:ub + 1], nm, dva='A'), getattr(core, f'rfpm_m{nm}'),
              tol_lam=1e-7, tol_A=1e-5)


@pytest.mark.parametrize('its', [1, 5])
def test_cf_msa(core, band1, its):
    check_fit(cf_msa(*band1, dva='A', max_iter=its), getattr(core, f'cf_msa_{its}'))


def test_rfpm_real(core, band1):
    check_fit(rfpm_real(*band1, 1, dva='A'), core.rfpm_real)


@pytest.mark.parametrize('nm', [2, 3])
def test_ssi_fd(core, beam, nm):
    H, ws = beam
    lb, ub = core.band2 - 1
    check_fit(ssi_fd_amig(H[lb:ub + 1], ws[lb:ub + 1], nm, dva='A'), getattr(core, f'ssi_{nm}'),
              tol_lam=1e-7, tol_A=1e-5)


def test_resreduce(core):
    r = core.resreduce
    A_out, SR, _ = ami_resreduce(A3(r.A_in))
    assert relerr(A_out, A3(r.A_out)) < 1e-10
    assert np.allclose(SR, r.SR)


def test_rfp_extract_residues(core):
    r = core.rfpext
    A, Ex, lam = rfp_extract_residues(r.den, r.num)
    assert relerr(lam, r.lam) < 1e-12
    assert relerr(A, r.A) < 1e-10


@pytest.mark.parametrize('dva', 'DVA')
def test_ss_model(core, dva):
    m = core.models
    lam, A, w = m.lam, A3(m.A), m.ws
    assert relerr(ss_model(lam, A, w, dva, 's'), getattr(m, 's_' + dva)) < 1e-12
    assert relerr(ss_model(lam, A, w, dva, 'i'), getattr(m, 'i_' + dva)) < 1e-12
    LRUR = A3(m.LRUR)
    assert relerr(ss_model(lam, A, w, dva, 's', LRUR), getattr(m, 'lrur_' + dva)) < 1e-12
    assert relerr(ss_model([], [], w, dva, 's', LRUR), getattr(m, 'lrur_only_' + dva)) < 1e-12


@pytest.mark.parametrize('dva', 'DVA')
def test_csd_model(core, dva):
    m = core.models
    lam, A, B, w = m.lam, A3(m.A), A3(m.B), m.ws
    assert relerr(csd_model(lam, A, B, w, dva, 's'), getattr(m, 'csd_s_' + dva)) < 1e-12
    assert relerr(csd_model(lam, A, B, w, dva, 'i'), getattr(m, 'csd_i_' + dva)) < 1e-12


def test_rfpm_oma(core):
    o = core.oma
    G = o.G.reshape(-1, 3, 1)
    mp_py, A_py, B_py = rfpm(G, o.ws, 1, dva='D', oma=True)
    assert relerr(mp_py[:, 2], mp(o.mode_params)[:, 2]) < 1e-8
    assert relerr(A_py, A3(o.A_fit, 3, 1)) < 1e-6
    assert relerr(B_py, A3(o.B_fit, 3, 1)) < 1e-6


def test_utilities(core, band1):
    Hpeak, _ = band1
    assert relerr(mfrfcond(Hpeak, A3(core.rfpm_A.A_fit)), core.mfrfcond) < 1e-12
    assert relerr(lms_sum_frfs(Hpeak), core.lms) < 1e-12
    assert relerr(cmif(Hpeak), core.cmif.S) < 1e-12


def test_rotation_to_real_matches_matlab_res2real(core):
    """AMI rotates residues to be as real as possible.  MATLAB's res2real fits the
    angle by ordinary least squares (trying the vector and the vector times i);
    the Python version uses the total least squares angle, which leaves the least
    imaginary part.  For these clean residues the two agree closely."""
    A = A3(core.ssi_3.A_fit)
    angle = fit_complex_angle(A, axis=1, method='tls')
    rotated = A * np.exp(-1j * angle)
    matlab = A3(core.res2real)
    # A line through the origin has two directions, so compare up to sign
    signs = np.sign(np.sum(rotated.real * matlab.real, axis=1, keepdims=True))
    assert relerr(rotated * signs, matlab) < 1e-3
    assert np.all(np.linalg.norm(rotated.imag, axis=1)
                  <= np.linalg.norm(matlab.imag, axis=1) * (1 + 1e-9) + 1e-15)


def test_find_ur(core):
    u = core.ur
    LRUR = find_ur_ami(u.H, u.ws, 0.25)
    assert relerr(LRUR, A3(u.LRUR)) < 1e-12


def test_synthetic_recovery():
    """Noise-free synthetic MIMO FRFs: the fitters must recover the exact poles."""
    rng = np.random.default_rng(0)
    wn = 2 * np.pi * np.array([100.0, 104.0, 250.0])
    zt = np.array([0.01, 0.02, 0.005])
    lam = -zt * wn + 1j * wn * np.sqrt(1 - zt ** 2)
    phi = rng.standard_normal((3, 6))
    A = (phi[:, :, None] * phi[:, [0, 3]][:, None, :]) / (2j * lam.imag)[:, None, None]
    ws = 2 * np.pi * np.linspace(80, 120, 400)
    H = ss_model(lam, A, ws, 'A')
    mp2, A2 = ssi_fd_amig(H, ws, 2, dva='A')
    assert relerr(np.sort_complex(mp2[:, 2]), np.sort_complex(lam[:2])) < 1e-3  # 3rd mode is out of band
    ws3 = 2 * np.pi * np.linspace(240, 260, 200)
    H3 = ss_model(lam[2:], A[2:], ws3, 'A')
    mp1, A1, _ = rfpm(H3, ws3, 1, dva='A')
    assert abs(mp1[0, 2] - lam[2]) / abs(lam[2]) < 1e-10
    assert relerr(A1, A[2:]) < 1e-8
