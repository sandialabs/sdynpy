# -*- coding: utf-8 -*-
"""
Tests for collapsing complex vectors to real vectors.
"""

import sys
sys.path.insert(0, './src')
import pytest

import numpy as np
import matplotlib
matplotlib.use('Agg')

from sdynpy.signal_processing.sdynpy_complex import (collapse_complex_to_real,
                                                     fit_complex_angle)


@pytest.fixture
def real_vector():
    return np.random.default_rng(0).standard_normal(30)


def _remaining_imaginary(vector, angle):
    return np.linalg.norm(np.imag(vector * np.exp(-1j * angle)), axis=-1)


def test_default_method_is_unchanged(real_vector):
    # The default must match the original ordinary least squares formula
    vector = real_vector * np.exp(1j * 0.3) + 0.05j * real_vector[::-1]
    x, y = vector.real, vector.imag
    expected = np.real(vector * np.exp(-1j * np.arctan(np.sum(x * y) / np.sum(x * x))))
    assert np.allclose(collapse_complex_to_real(vector), expected)


@pytest.mark.parametrize('degrees', [0, 10, 45, 80, 89, 90, -60])
def test_tls_recovers_rotated_real_vector(real_vector, degrees):
    vector = real_vector * np.exp(1j * np.radians(degrees))
    collapsed = collapse_complex_to_real(vector, method='tls')
    # The sign of the result is arbitrary (a line has two directions)
    assert np.allclose(np.abs(collapsed), np.abs(real_vector))
    assert np.allclose(_remaining_imaginary(vector, fit_complex_angle(vector, method='tls')), 0)


@pytest.mark.parametrize('degrees', [10, 45, 80, 89, 90])
def test_tls_minimizes_remaining_imaginary_part(real_vector, degrees):
    rng = np.random.default_rng(1)
    noise = 0.1 * (rng.standard_normal(30) + 1j * rng.standard_normal(30))
    vector = (real_vector + noise) * np.exp(1j * np.radians(degrees))
    tls_residual = _remaining_imaginary(vector, fit_complex_angle(vector, method='tls'))
    # Compare against a brute force search over angles
    angles = np.linspace(-np.pi / 2, np.pi / 2, 20001)
    best_residual = np.min(_remaining_imaginary(vector[np.newaxis, :], angles[:, np.newaxis]))
    assert tls_residual <= best_residual + 1e-6
    ols_residual = _remaining_imaginary(vector, fit_complex_angle(vector, method='ols'))
    assert tls_residual <= ols_residual + 1e-12


def test_tls_much_better_than_ols_for_nearly_imaginary_vectors(real_vector):
    rng = np.random.default_rng(2)
    noise = 0.1 * (rng.standard_normal(30) + 1j * rng.standard_normal(30))
    vector = (real_vector + noise) * np.exp(1j * np.radians(89))
    tls_residual = _remaining_imaginary(vector, fit_complex_angle(vector, method='tls'))
    ols_residual = _remaining_imaginary(vector, fit_complex_angle(vector, method='ols'))
    assert tls_residual < 0.5 * ols_residual


@pytest.mark.parametrize('method', ['ols', 'tls'])
def test_axis_argument(method):
    rng = np.random.default_rng(3)
    vectors = (rng.standard_normal((4, 30)) + 0.2j * rng.standard_normal((4, 30))) \
        * np.exp(1j * np.linspace(0, 1.5, 4))[:, np.newaxis]
    by_rows = collapse_complex_to_real(vectors, axis=-1, method=method)
    by_columns = collapse_complex_to_real(vectors.T, axis=0, method=method)
    assert np.allclose(by_rows, by_columns.T)
    assert fit_complex_angle(vectors, axis=-1, method=method).shape == (4, 1)


def test_force_angle_overrides_fit(real_vector):
    vector = real_vector * np.exp(1j * 0.5)
    for method in ['ols', 'tls']:
        collapsed = collapse_complex_to_real(vector, force_angle=0.0, method=method)
        assert np.allclose(collapsed, vector.real)


def test_preserve_magnitude(real_vector):
    vector = real_vector * np.exp(1j * 0.7) + 0.1j
    collapsed = collapse_complex_to_real(vector, preserve_magnitude=True, method='tls')
    assert np.allclose(np.abs(collapsed), np.abs(vector))


def test_invalid_method(real_vector):
    with pytest.raises(ValueError):
        fit_complex_angle(real_vector + 0j, method='svd')


def test_plot_runs():
    vectors = np.exp(1j * 0.4) * np.random.default_rng(4).standard_normal((2, 3, 10))
    collapse_complex_to_real(vectors, axis=1, plot=True, method='tls')
