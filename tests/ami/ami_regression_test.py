"""Regression tests: scripted AMI runs on the tutorial beam data must reproduce
the stored baseline results (tests/fixtures/regression_baseline.npz).

If a change is *meant* to alter the results, regenerate the baseline with
    python tests/test_regression.py
and check the printed differences before committing the new file.
"""

import os
import sys

import numpy as np
import pytest
import scipy.io

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'src'))
from sdynpy.modal.ami import AMIOBJ, ScriptedUI, amig_def_opts  # noqa: E402

BASELINE = os.path.join(HERE, 'test_data', 'regression_baseline.npz')

# name: (settings overrides, answer to "try a higher order fit?", modes to keep)
CASES = {
    'default': ({}, 'No', 8),
    'mdof': ({}, 'Yes', 6),
    'lm_off': ({'LM': 'off'}, 'No', 6),
    'band_auto': ({'BandMode': 'auto'}, 'No', 6),
    'cf_msa': ({'SDOFAlg': 1}, 'No', 6),
    'zeroing_fb': ({'Zeroing': 'fb'}, 'No', 6),
}


def run_case(name):
    overrides, higher, n_max = CASES[name]
    d = scipy.io.loadmat(os.path.join(HERE, 'test_data', 'ffbeam_20input_MIMO.mat'))
    H, ws = d['H'], 2 * np.pi * d['fs'].ravel()
    S = amig_def_opts()
    S.FRF_RF, S.AutoSubLevel, S.DVA = 10, 0.5, 'A'
    for k, v in overrides.items():
        setattr(S, k, v)
    state = {}

    def answer(kind, prompt, options):
        if prompt.startswith('Do you want to try a higher'):
            return higher
        if prompt.startswith('Order to try'):
            return '2'
        if prompt.startswith('Continue Subtraction'):
            return 'Yes' if state['obj'].n_modes + 1 < n_max else 'No'
        return 'Yes'  # keep modes

    obj = AMIOBJ(H, ws, S, ScriptedUI(answer))
    state['obj'] = obj
    obj.ami_autosub('auto')
    obj.ami_isolate()
    return {'mode_store': obj.M.mode_store, 'A_store': obj.M.A_store,
            'm_bands': obj.M.m_bands, 'n_its': np.array(obj.M.IsolConv.n_its)}


@pytest.fixture(scope='module')
def baseline():
    if not os.path.exists(BASELINE):
        pytest.skip('No regression baseline; run  python tests/test_regression.py')
    return np.load(BASELINE)


@pytest.mark.parametrize('name', list(CASES))
def test_regression(baseline, name):
    r = run_case(name)
    ms, A = baseline[f'{name}_mode_store'], baseline[f'{name}_A_store']
    assert r['mode_store'].shape == ms.shape, 'different number of modes'
    assert np.array_equal(r['m_bands'], baseline[f'{name}_m_bands'])
    assert r['n_its'] == baseline[f'{name}_n_its']
    assert np.max(np.abs(r['mode_store'][:, 2] - ms[:, 2]) / np.abs(ms[:, 2])) < 1e-9
    assert np.array_equal(r['mode_store'][:, 3], ms[:, 3])
    assert np.linalg.norm(r['A_store'] - A) / np.linalg.norm(A) < 1e-7


def make_baseline():
    """Regenerate the baseline, printing how it differs from the old one."""
    old = np.load(BASELINE) if os.path.exists(BASELINE) else None
    out = {}
    for name in CASES:
        r = run_case(name)
        for k, v in r.items():
            out[f'{name}_{k}'] = v
        fn = r['mode_store'][:, 0].real / 2 / np.pi
        msg = f'{name:12s} {len(fn)} modes: ' + ' '.join(f'{f:.2f}' for f in fn)
        if old is not None and f'{name}_mode_store' in old:
            o = old[f'{name}_mode_store']
            if o.shape == r['mode_store'].shape:
                msg += f'   max change in lambda: {np.max(np.abs(o[:, 2] - r["mode_store"][:, 2]) / np.abs(o[:, 2])):.2e}'
            else:
                msg += f'   (was {len(o)} modes)'
        print(msg)
    np.savez_compressed(BASELINE, **out)
    print(f'Saved {BASELINE}')


if __name__ == '__main__':
    make_baseline()
