"""Step 1 of the isolation cross-check: run a scripted subtraction in Python on
the tutorial beam data and save it as a MATLAB restart file
(../full_fixtures/py_subtraction.mat).  Then run make_isolation_fixture.m in MATLAB,
which isolates the same modes with the MATLAB code, and trim_fixtures.py."""

import os
import sys

import numpy as np
import scipy.io

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
from sdynpy.modal.ami import AMIOBJ, ScriptedUI, amig_def_opts  # noqa: E402


def main():
    d = scipy.io.loadmat(os.path.join(HERE, '..', 'test_data', 'ffbeam_20input_MIMO.mat'))
    H, ws = d['H'], 2 * np.pi * d['fs'].ravel()
    S = amig_def_opts()
    S.FRF_RF, S.AutoSubLevel, S.DVA = 10, 0.5, 'A'
    state = {}

    def policy(kind, prompt, options):
        if prompt.startswith('Do you want to try a higher'):
            return 'No'
        if prompt.startswith('Keep the last mode'):
            return 'Yes'
        if prompt.startswith('Continue Subtraction'):
            return 'Yes' if state['obj'].n_modes + 1 < 8 else 'No'
        raise AssertionError(prompt)

    obj = AMIOBJ(H, ws, S, ScriptedUI(policy))
    state['obj'] = obj
    obj.ami_autosub('auto')
    os.makedirs(os.path.join(HERE, '..', 'full_fixtures'), exist_ok=True)
    out = os.path.join(HERE, '..', 'full_fixtures', 'py_subtraction.mat')
    obj.save_mat(out)
    print(f'{obj.n_modes} modes saved to {out}')


if __name__ == '__main__':
    main()
