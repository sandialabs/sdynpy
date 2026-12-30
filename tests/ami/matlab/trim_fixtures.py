"""Make the MATLAB test fixtures small enough to keep in the repository.

The fixtures are written by the MATLAB scripts in this folder (see
make_core_fixtures.m and make_isolation_fixture.py / .m).  This script keeps
every value MATLAB computed, but

- core_fixtures.mat: keeps every 8th frequency line of the FRF model checks
  (``models``), which are evaluated point by point;
- py_subtraction.mat, ml_isolation.mat: removes the FRF data (``D.H`` and the
  quantities derived from it), which is the free-free beam data in
  ffbeam_20input_MIMO.mat, and MATLAB's model of the identified modes
  (``M.X_model``), which the tests rebuild from the identified modes.

Usage:  python trim_fixtures.py <folder with the full fixtures> <output folder>
"""

import os
import sys

import numpy as np
import scipy.io

MODEL_STEP = 8


def to_dict(value):
    """Convert loadmat(squeeze_me=True, struct_as_record=False) output to dicts."""
    if isinstance(value, scipy.io.matlab.mat_struct):
        return {name: to_dict(getattr(value, name)) for name in value._fieldnames}
    if isinstance(value, np.ndarray) and value.dtype == object:
        out = np.empty(value.shape, dtype=object)
        for index, item in np.ndenumerate(value):
            out[index] = to_dict(item)
        return out
    return value


def load(path):
    data = scipy.io.loadmat(path, squeeze_me=True, struct_as_record=False)
    return {key: to_dict(value) for key, value in data.items() if not key.startswith('__')}


def trim_core(data):
    models = data['models']
    n_lines = np.size(models['ws'])
    for name, value in models.items():
        if isinstance(value, np.ndarray) and value.ndim >= 1 and value.shape[0] == n_lines:
            models[name] = value[::MODEL_STEP]
    return data


def trim_amis(data, H):
    amis = data['AMIS']
    if not np.array_equal(amis['D']['H'], H):
        raise ValueError('The fixture FRFs are not the beam data in ffbeam_20input_MIMO.mat')
    for name in ('H', 'Hc', 'wsplot', 'X', 'Xc'):
        amis['D'].pop(name, None)
    amis['M'].pop('X_model', None)
    return data


def main(source, destination):
    beam = scipy.io.loadmat(os.path.join(os.path.dirname(__file__), '..', 'test_data',
                                         'ffbeam_20input_MIMO.mat'))
    jobs = {'core_fixtures.mat': trim_core,
            'py_subtraction.mat': lambda d: trim_amis(d, beam['H']),
            'ml_isolation.mat': lambda d: trim_amis(d, beam['H'])}
    for name, trim in jobs.items():
        data = trim(load(os.path.join(source, name)))
        path = os.path.join(destination, name)
        scipy.io.savemat(path, data, do_compression=True, oned_as='column')
        print('{:20s} {:8.0f} kB'.format(name, os.path.getsize(path) / 1e3))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
