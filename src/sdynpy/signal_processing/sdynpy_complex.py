# -*- coding: utf-8 -*-
"""
Functions for dealing with complex numbers
"""
"""
Copyright 2022 National Technology & Engineering Solutions of Sandia,
LLC (NTESS). Under the terms of Contract DE-NA0003525 with NTESS, the U.S.
Government retains certain rights in this software.

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""

import numpy as np
import matplotlib.pyplot as plt


def collapse_complex_to_real(vector, axis=-1, preserve_magnitude=False, plot=False,
                             force_angle=None, method='ols'):
    """
    Rotate complex vectors so they are as real as possible and keep the real part

    Complex vectors such as mode shapes often lie close to a line through the
    origin of the complex plane that is rotated away from the real axis.  This
    function fits that line (see :py:func:`fit_complex_angle`), rotates each
    vector by the fitted angle and returns the real part of the result.

    Parameters
    ----------
    vector : ndarray
        Complex array.  Each vector lies along `axis`.
    axis : int, optional
        Axis along which each vector lies.  The default is -1.
    preserve_magnitude : bool, optional
        If True, return the magnitude of each rotated element with the sign of
        its real part instead of the real part.  The default is False.
    plot : bool, optional
        If True, plot each vector in the complex plane before (x) and after
        (o) rotation.  The default is False.
    force_angle : float, optional
        If given, rotate by this angle (radians) instead of fitting one.
        The default is None.
    method : str, optional
        How the angle is fit; see :py:func:`fit_complex_angle`.  'ols' (the
        default) regresses the imaginary part on the real part.  'tls' finds
        the angle that minimizes the imaginary part left after rotation,
        which is more accurate when the vectors are nearly imaginary.

    Returns
    -------
    ndarray
        Real array with the same shape as `vector`.

    """
    if force_angle is None:
        angle = fit_complex_angle(vector, axis=axis, method=method)
    else:
        angle = np.full(np.sum(np.real(vector), axis=axis, keepdims=True).shape, force_angle,
                        dtype=float)
    rotated_vector = vector * np.exp(-1j * angle)
    if plot:
        plt.figure('Complex Rotation')
        shape = list(np.shape(vector))
        shape[axis] = 1
        for key in np.ndindex(*shape):
            index = list(key)
            index[axis] = slice(None)
            index = tuple(index)
            this_vector = vector[index]
            this_rotated_vector = rotated_vector[index]
            plt.plot(np.real(this_vector), np.imag(this_vector), 'x')
            plt.plot(np.real(this_rotated_vector), np.imag(this_rotated_vector), 'o')
    if preserve_magnitude:
        return np.sign(np.real(rotated_vector)) * np.abs(rotated_vector)
    else:
        return np.real(rotated_vector)


def fit_complex_angle(vector, axis=-1, method='ols'):
    """
    Fit the angle of the line through the origin that best fits complex vectors

    Parameters
    ----------
    vector : ndarray
        Complex array.  Each vector lies along `axis`.
    axis : int, optional
        Axis along which each vector lies.  The default is -1.
    method : str, optional
        'ols' (the default) fits the slope of the imaginary part against the
        real part by ordinary least squares, giving the angle
        ``arctan(sum(x*y) / sum(x*x))``.  This becomes inaccurate as the
        vectors approach the imaginary axis, where the slope is infinite.

        'tls' fits the line by total least squares: the angle is that of the
        principal axis of the points in the complex plane,
        ``0.5*arctan2(2*sum(x*y), sum(x*x) - sum(y*y))``.  Rotating by this
        angle minimizes the norm of the imaginary part that remains, at any
        orientation of the vectors.

    Returns
    -------
    angle : ndarray
        Angle in radians, between -pi/2 and pi/2, with `axis` kept as a
        dimension of length 1 so it broadcasts against `vector`.

    """
    x = np.real(vector)
    y = np.imag(vector)
    if method.lower() == 'ols':
        slope = np.sum(x * y, axis=axis, keepdims=True) / np.sum(x * x, axis=axis, keepdims=True)
        angle = np.arctan(slope)
    elif method.lower() == 'tls':
        angle = 0.5 * np.arctan2(2 * np.sum(x * y, axis=axis, keepdims=True),
                                 np.sum(x * x, axis=axis, keepdims=True)
                                 - np.sum(y * y, axis=axis, keepdims=True))
    else:
        raise ValueError("method must be 'ols' or 'tls', not {:}".format(method))
    return angle


def rotate_vector(vector,angle):
    return vector * np.exp(1j * angle)
