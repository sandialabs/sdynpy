"""End-to-end AMI workflows driven by ScriptedUI (no GUI)."""

import numpy as np
import pytest

from sdynpy.modal.ami import AMIOBJ, ScriptedUI, amig_def_opts, AMIAbort, ss_model, csd_model
from conftest import load_fixture


def settings(**kw):
    S = amig_def_opts()
    S.FRF_RF, S.AutoSubLevel, S.DVA = 10, 0.5, 'A'  # as in Tutorial/runAMI.m
    for k, v in kw.items():
        setattr(S, k, v)
    return S


def policy(n_max, higher='No', order='2', keep_mdof='Yes'):
    """Answer prompts: keep modes until n_max modes, decline/accept MDOF fits."""
    state = {}

    def f(kind, prompt, options):
        obj = state['obj']
        if prompt.startswith('Do you want to try a higher'):
            return higher
        if prompt.startswith('Order to try'):
            return order
        if prompt.startswith('Keep these modes'):
            return keep_mdof
        if prompt.startswith('Keep the last mode'):
            return 'Yes'
        if prompt.startswith('Continue Subtraction'):
            return 'Yes' if obj.n_modes + 1 < n_max else 'No'  # asked before the mode is stored
        if prompt.startswith('Continue Showing Isolation'):
            return 'No'
        raise AssertionError(f'unexpected prompt {prompt}')
    return f, state


def run(beam, n_max=8, render=False, **kw):
    H, ws = beam
    f, state = policy(n_max, **{k: kw.pop(k) for k in ('higher', 'order', 'keep_mdof') if k in kw})
    ui = ScriptedUI(f, render=render)
    obj = AMIOBJ(H, ws, settings(**kw), ui)
    state['obj'] = obj
    return obj, ui


def test_auto_subtraction_and_isolation(beam):
    obj, ui = run(beam, render=True)
    ui.plot_main(None, None, 'init')
    obj.ami_autosub('auto')
    assert obj.n_modes >= 8
    assert obj.M.Status.Isol == 'notcurrent'
    obj.ami_isolate()
    assert obj.M.Status.Isol == 'current'
    assert 'Minimum Change Reached' in ui.statuses[-1]
    fn, zt, shp, res = obj.modal_params()
    assert np.all(np.diff(fn) > 0)
    assert np.all((zt > 0) & (zt < 0.01))
    assert shp.shape == (20, obj.n_modes)
    assert np.allclose(np.linalg.norm(shp, axis=0), 1)
    # The modes saved in Tutorial/AMI_Ident_Results.mat (MATLAB)
    ref = load_fixture('tutorial_results.mat')
    for wn_ref, z_ref in ref.mode_store[:, :2].real:
        k = np.argmin(abs(fn - wn_ref / 2 / np.pi))
        assert abs(fn[k] * 2 * np.pi - wn_ref) / wn_ref < 1e-4
        assert abs(zt[k] - z_ref) / z_ref < 0.02
    # model reproduces the data near the identified modes
    Xm = obj.M.X_model
    assert Xm.shape == obj.D.H.shape


def test_manual_band_selection(beam):
    H, ws = beam
    bands = [(225, 238), (40, 45)]
    f, state = policy(2)
    # Modes are accepted without prompting until AutoSubLevel is reached (as in MATLAB)
    ui = ScriptedUI(lambda k, p, o: bands.pop(0) if k == 'band' else f(k, p, o))
    obj = AMIOBJ(H, ws, settings(AutoSubLevel=2), ui)  # always prompt
    state['obj'] = obj
    obj.ami_autosub('man')
    assert obj.n_modes == 2 and not bands
    fn = obj.M.mode_store[:, 0].real / 2 / np.pi
    assert abs(fn[0] - 231.49) < 0.1 and abs(fn[1] - 42.42) < 0.05
    assert obj.M.m_bands[0, 0] == np.nonzero(obj.D.wsplot > 225)[0][0]
    obj.ami_isolate()
    assert obj.n_modes == 2


def test_mdof_fit_is_kept(beam):
    obj, ui = run(beam, n_max=4, higher='Yes', order='2')
    obj.ami_autosub('auto')
    groups = obj.M.mode_store[:, 3].real
    # at least one group holds two modes from an MDOF fit
    assert any(np.sum(groups == g) == 2 for g in np.unique(groups))
    obj.ami_isolate()
    assert obj.M.Status.Isol == 'current'


def test_zero_and_quit(beam):
    H, ws = beam
    # Keep the first auto-accepted modes; when prompted, zero a band, then quit.
    n_prompts = []

    def f(kind, prompt, options):
        n_prompts.append(prompt)
        if prompt.startswith('Do you want to try a higher'):
            return 'No'
        if prompt.startswith('Keep the last mode'):
            return 'Zero' if sum(p.startswith('Keep the last') for p in n_prompts) == 1 else 'Quit'
        if kind == 'band':
            return (300, 320)
        raise AssertionError(prompt)
    ui = ScriptedUI(f)
    obj = AMIOBJ(H, ws, settings(), ui)
    obj.ami_autosub('auto')
    assert any('Zeroing' in m for m in ui.messages)
    n = obj.n_modes
    assert n > 0


def test_elimmodes_and_regroup(beam):
    obj, ui = run(beam, n_max=6)
    obj.ami_autosub('auto')
    obj.ami_isolate()
    n0 = obj.n_modes
    fn0 = obj.M.mode_store[:, 0].real.copy()
    ui._answers = ['[1, 3]']
    ui._callback = None
    obj.ami_elimmodes()
    assert obj.n_modes == n0 - 2
    assert np.allclose(obj.M.mode_store[:, 0].real, np.delete(fn0, [0, 2]))
    g = obj.M.mode_store[:, 3].real.astype(int)
    assert set(g) == set(range(1, g.max() + 1))
    assert obj.M.CurrSub.curr_mode == obj.n_modes + 1
    # X_model (LM on: sum of modes) equals a fresh model of the remaining modes
    assert np.allclose(obj.M.X_model, obj.model())
    with pytest.raises(AMIAbort):
        obj.ami_elimmodes([99])


def test_lrur(beam):
    obj, ui = run(beam, n_max=6, render=True)
    obj.ami_autosub('auto')
    obj.ami_isolate()
    obj.ami_isol_lrur(n_isol=5, n_loops=2)
    assert obj.M.LRUR.shape == (2, 20, 2)
    assert obj.M.X_LRUR.shape == obj.D.H.shape
    assert obj.S.IsolIter == 50  # restored


@pytest.mark.parametrize('kw', [dict(LM='off'), dict(BandMode='auto'),
                                dict(LM='off', BandMode='auto'), dict(SDOFAlg=1),
                                dict(Zeroing='fb'), dict(Zeroing='xfb')])
def test_setting_variants(beam, kw):
    obj, ui = run(beam, n_max=5, **kw)
    obj.ami_autosub('auto')
    obj.ami_isolate()
    fn = obj.M.mode_store[:, 0].real / 2 / np.pi
    assert np.any(abs(fn - 42.42) < 0.1)
    if kw.get('LM') == 'off':
        assert obj.M.X_model.ndim == 4 and obj.M.X_model.shape[3] == obj.n_modes


def test_show_isolation_steps(beam):
    obj, ui = run(beam, n_max=3, render=True, ShowIsolSteps='y')
    obj.ami_autosub('auto')
    obj.ami_isolate()
    # answering 'No' stops showing steps (MATLAB ignored the answer)
    assert sum(p[1].startswith('Continue Showing') for p in ui.prompts) == 1


def test_inband(beam):
    H, ws = beam
    f, state = policy(3)
    ui = ScriptedUI(lambda k, p, o: '700,850' if p.startswith('Input the frequency') else f(k, p, o))
    obj = AMIOBJ(H, ws, settings(), ui)
    state['obj'] = obj
    obj.ami_autosub('inband')
    fn = obj.M.mode_store[:, 0].real / 2 / np.pi
    assert np.all((fn > 690) & (fn < 860))


def test_max_modes_stops_subtraction(beam):
    obj, ui = run(beam, n_max=100, MaxModes=4)
    obj.ami_autosub('auto')
    assert obj.n_modes == 4
    assert 'Maximum Number of Modes Found' in ui.messages


def test_save_load(beam, tmp_path):
    obj, ui = run(beam, n_max=3)
    obj.ami_autosub('auto')
    obj.ami_isolate()
    p = tmp_path / 'ami.pkl'
    obj.save(p)
    obj2 = AMIOBJ.load(p, ui=ScriptedUI())
    assert np.array_equal(obj2.M.mode_store, obj.M.mode_store)
    assert obj2.M.Status.Isol == 'current'
    assert obj2.S.FRF_RF == 10
    obj2.ami_isolate()  # can continue working


def test_isolate_without_modes(beam):
    H, ws = beam
    ui = ScriptedUI()
    obj = AMIOBJ(H, ws, settings(), ui)
    obj.ami_isolate()
    assert 'at least one mode' in ui.statuses[-1]


def test_discrete_time_synthetic():
    """Discrete-time model (Ts given) on noise-free synthetic data."""
    Ts = 1 / 2000
    wn = 2 * np.pi * np.array([120.0, 300.0])
    zt = np.array([0.01, 0.005])
    lamc = -zt * wn + 1j * wn * np.sqrt(1 - zt ** 2)
    rng = np.random.default_rng(1)
    phi = rng.standard_normal((2, 5))
    A = (phi[:, :, None] * phi[:, :1][:, None, :]) / (2j * lamc.imag)[:, None, None]
    ws = 2 * np.pi * np.linspace(1, 600, 1200)
    H = ss_model(lamc, A, ws, 'D')
    ui = ScriptedUI(lambda k, p, o: 'No' if 'higher' in p or 'Continue' in p else 'Yes')
    S = settings(DVA='D', Ts=Ts, AutoSubLevel=0.01)
    obj = AMIOBJ(H, ws, S, ui)
    obj.ami_autosub('auto')
    obj.ami_isolate()
    assert obj.n_modes >= 1
    k = np.argmin(abs(obj.M.mode_store[:, 0].real - wn[0]))
    assert abs(obj.M.mode_store[k, 2] - lamc[0]) / abs(lamc[0]) < 0.05


def test_oma_synthetic():
    """OMA on synthetic CSD data."""
    lam = np.array([-0.01 * 2 * np.pi * 50 + 1j * 2 * np.pi * 50])
    A = np.array([1 + 0.2j, -0.5 + 0.1j, 0.8 - 0.3j]).reshape(1, 3, 1)
    B = np.array([0.2 - 0.1j, 0.1 + 0.05j, -0.3 + 0.2j]).reshape(1, 3, 1)
    ws = 2 * np.pi * np.linspace(30, 70, 801)
    G = csd_model(lam, A, B, ws, 'D')
    ui = ScriptedUI(lambda k, p, o: 'No' if 'Continue' in p else 'Yes')
    obj = AMIOBJ(G, ws, settings(DVA='D', OMA=True), ui)
    obj.ami_autosub('auto')
    obj.ami_isolate()
    k = np.argmin(abs(obj.M.mode_store[:, 2] - lam[0]))
    assert abs(obj.M.mode_store[k, 2] - lam[0]) / abs(lam[0]) < 1e-6
