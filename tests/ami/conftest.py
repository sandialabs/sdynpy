"""Shared fixtures for the AMI tests.

The MATLAB fixtures in test_data were written by the scripts in the matlab
folder and then made smaller with matlab/trim_fixtures.py.
"""

import os
import sys
import types

import numpy as np
import pytest
import scipy.io

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'src'))

FIXTURES = os.path.join(HERE, 'test_data')
BEAM_FILE = os.path.join(FIXTURES, 'ffbeam_20input_MIMO.mat')


def load_fixture(name):
    path = os.path.join(FIXTURES, name)
    if not os.path.exists(path):
        pytest.skip(f'{name} not found; run the scripts in tests/ami/matlab')
    d = scipy.io.loadmat(path, squeeze_me=True, struct_as_record=False)
    return types.SimpleNamespace(**{k: v for k, v in d.items() if not k.startswith('__')})


def load_beam():
    d = scipy.io.loadmat(BEAM_FILE)
    return d['H'], 2 * np.pi * d['fs'].ravel()


def load_amis_fixture(name, ui=None):
    """Load a trimmed AMI restart fixture, putting back the beam FRFs."""
    from sdynpy.modal.ami.io import from_matlab
    path = os.path.join(FIXTURES, name)
    if not os.path.exists(path):
        pytest.skip(f'{name} not found; run the scripts in tests/ami/matlab')
    amis = scipy.io.loadmat(path, squeeze_me=True, struct_as_record=False)['AMIS']
    amis.D.H = load_beam()[0]
    amis.D._fieldnames.append('H')
    return from_matlab(amis, ui)


@pytest.fixture(scope='session')
def core():
    return load_fixture('core_fixtures.mat')


@pytest.fixture(scope='session')
def beam():
    return load_beam()
