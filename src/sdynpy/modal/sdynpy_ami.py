# -*- coding: utf-8 -*-
"""
Algorithm of Mode Isolation (AMI) for SDynPy data

AMI identifies modes one at a time: it finds the dominant peak in the
composite of all frequency response functions, fits a single mode (or a few
close modes) there, subtracts the fitted modes from the data and repeats until
only noise remains.  It then refines all of the modes together in the
isolation stage, where each mode is fit again to the data with the other
modes removed.  Every fit uses all of the frequency response functions.

This module adapts the AMI algorithm in :py:mod:`sdynpy.modal.ami`, which
works on numpy arrays, to SDynPy objects:
:py:class:`TransferFunctionArray<sdynpy.core.sdynpy_data.TransferFunctionArray>`
in, :py:class:`ShapeArray<sdynpy.core.sdynpy_shape.ShapeArray>` and
:py:class:`TransferFunctionArray<sdynpy.core.sdynpy_data.TransferFunctionArray>`
out.
"""
"""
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

import copy
import os
import warnings

import numpy as np

from ..core.sdynpy_coordinate import coordinate_array, outer_product
from ..core.sdynpy_data import TransferFunctionArray, transfer_function_array
from ..core.sdynpy_shape import shape_array
from .ami.ami import AMIOBJ
from .ami.settings import AMISettings

UNIT_NORMALIZED_COMMENT = 'AMI: unit-normalized, not mass-scaled'


def _frf_matrix(frfs, transpose):
    """Return H (Nf, No, Ni), ws (rad/s) and the response and reference coordinates."""
    if not isinstance(frfs, TransferFunctionArray):
        raise TypeError('frfs must be a TransferFunctionArray, not {:}'.format(type(frfs).__name__))
    matrix = frfs.reshape_to_matrix()
    abscissa = matrix.abscissa.reshape(-1, matrix.num_elements)
    if not np.allclose(abscissa, abscissa[0]):
        raise ValueError('All frequency response functions must have the same frequency lines')
    frequencies = abscissa[0]
    if not np.allclose(np.diff(frequencies), frequencies[1] - frequencies[0]):
        raise ValueError('The frequency lines must be equally spaced')
    responses = matrix.response_coordinate[:, 0]
    references = matrix.reference_coordinate[0, :]
    H = np.moveaxis(matrix.ordinate, -1, 0)
    if transpose:
        H = np.swapaxes(H, 1, 2)
        responses, references = references, responses
    elif references.size > responses.size:
        warnings.warn('There are more references ({:}) than responses ({:}), as in a roving '
                      'hammer test.  AMI returns mode shapes at the responses, so you may '
                      'want transpose=True, which uses reciprocity to treat the references '
                      'as responses.'.format(references.size, responses.size))
    return H, 2 * np.pi * frequencies, responses, references


class AMI(AMIOBJ):
    """Algorithm of Mode Isolation, operating on SDynPy frequency response functions.

    Create the object, then identify modes by running the subtraction stage
    (:py:meth:`ami_autosub`) followed by the isolation stage
    (:py:meth:`ami_isolate`), or use the graphical user interface
    (:py:func:`AMI_GUI`).  The results are available as a
    :py:class:`ShapeArray<sdynpy.core.sdynpy_shape.ShapeArray>` from
    :py:meth:`shapes` and as resynthesized frequency response functions from
    :py:meth:`resynthesize`.

    Parameters
    ----------
    frfs : TransferFunctionArray, optional
        Frequency response functions.  Every response must be measured for
        every reference, at the same equally spaced frequency lines.  Leave out
        only when the object will be filled by :py:meth:`load`.
    settings : AMISettings, optional
        AMI options.  The default is ``AMISettings()``.  Set ``DVA`` to 'A',
        'V' or 'D' to match whether the frequency response functions are
        accelerance, mobility or receptance.  The settings object is copied,
        so it can be reused.
    ui : AMIUI, optional
        User interface that answers AMI's questions.  The default asks on
        the console; use
        :py:class:`ScriptedUI<sdynpy.modal.ami.ui.ScriptedUI>` to run AMI from
        a script and :py:func:`AMI_GUI` for the graphical interface.
    transpose : bool, optional
        If True, use reciprocity to swap the responses and references.  AMI
        returns mode shapes at the responses, so use this for roving hammer
        data, where there are many references (hammer points) and few
        responses.  The default is False.
    geometry : Geometry, optional
        Test geometry, used by :py:meth:`plot_shapes` and the AMI-Menu item
        Plot Shapes on Geometry.  It can also be given later with
        :py:meth:`set_geometry`.  The geometry is not saved by :py:meth:`save`.

    Notes
    -----
    The algorithm, settings and attributes ``D`` (data), ``M`` (modes) and
    ``S`` (settings) are those of
    :py:class:`AMIOBJ<sdynpy.modal.ami.ami.AMIOBJ>`, so restart files can be
    exchanged with the MATLAB version of AMI.

    Examples
    --------
    Run AMI from a script, accepting every mode it finds:

    >>> settings = sdpy.AMISettings(DVA='A')            # doctest: +SKIP
    >>> ui = ScriptedUI(lambda kind, prompt, options: 'Yes')  # doctest: +SKIP
    >>> ami = sdpy.AMI(frfs, settings, ui)              # doctest: +SKIP
    >>> ami.ami_autosub('auto')                         # doctest: +SKIP
    >>> ami.ami_isolate()                               # doctest: +SKIP
    >>> shapes = ami.shapes()                           # doctest: +SKIP
    """

    def __init__(self, frfs=None, settings=None, ui=None, transpose=False, geometry=None):
        settings = AMISettings() if settings is None else copy.copy(settings)
        self.geometry = geometry
        if frfs is None:
            super().__init__(settings=settings, ui=ui)
            return
        H, ws, responses, references = _frf_matrix(frfs, transpose)
        super().__init__(H, ws, settings, ui)
        self.D.rsp_names = responses.string_array().tolist()
        self.D.ref_names = references.string_array().tolist()
        self.D.transposed = bool(transpose)

    # ------------------------------------------------------------ data
    @property
    def response_coordinate(self):
        """CoordinateArray of the responses (rows of the FRF matrix AMI fits)."""
        return coordinate_array(string_array=self.D.rsp_names)

    @property
    def reference_coordinate(self):
        """CoordinateArray of the references (columns of the FRF matrix AMI fits)."""
        return coordinate_array(string_array=self.D.ref_names)

    @property
    def frequency(self):
        """Frequency lines in Hz."""
        return self.D.ws / (2 * np.pi)

    def _check_coordinates(self):
        if 'rsp_names' not in self.D or 'ref_names' not in self.D:
            raise ValueError('This AMI session has no response and reference coordinates; '
                             'it was probably created from numpy arrays or a MATLAB restart '
                             'file.  Use modal_params() instead.')

    # --------------------------------------------------------- results
    def shapes(self, normalization='unit', complex_modes=False):
        """Mode shapes identified by AMI as a ShapeArray.

        Parameters
        ----------
        normalization : str, optional
            'unit' (the default) scales each shape to unit length, as
            :py:meth:`modal_params` does.  These shapes are *not* mass-scaled:
            their ``modal_mass`` field is 1 but does not describe the
            structure, so they should not be used to compute frequency
            response functions (use :py:meth:`resynthesize`).  Mass scaling
            ('mass') is not available yet.
        complex_modes : bool, optional
            If True, return the complex shapes.  The default is False, which
            returns real shapes: each complex shape is rotated in the complex
            plane to be as real as possible and its real part is kept.

        Returns
        -------
        ShapeArray
            One shape per identified mode, at the response coordinates, with
            the natural frequencies (Hz) and damping ratios found by AMI.
        """
        self._check_coordinates()
        if self.n_modes == 0:
            raise ValueError('No modes have been identified yet')
        if normalization.lower() == 'mass':
            raise NotImplementedError('Mass-scaled AMI shapes are not available yet; '
                                      "use normalization='unit'")
        if normalization.lower() != 'unit':
            raise ValueError("normalization must be 'unit', not {:}".format(normalization))
        frequency, damping, shape_matrix, _ = self.modal_params()
        if not complex_modes:
            shape_matrix = shape_matrix.real
        return shape_array(self.response_coordinate, shape_matrix.T, frequency, damping,
                           comment1=UNIT_NORMALIZED_COMMENT)

    def resynthesize(self, include_residuals=True):
        """Frequency response functions computed from the identified modes.

        Parameters
        ----------
        include_residuals : bool, optional
            If True (the default) and residual terms for out-of-band modes
            have been computed (AMI-Menu > LR-UR), include them.

        Returns
        -------
        TransferFunctionArray
            Array with the same responses, references and frequency lines as
            the frequency response functions given to AMI, arranged as a
            matrix with responses along the rows and references along the
            columns.
        """
        self._check_coordinates()
        if self.n_modes == 0:
            raise ValueError('No modes have been identified yet')
        H = self.model()
        if include_residuals and self.M.get('X_LRUR') is not None:
            H = H + self.M.X_LRUR
        responses, references = self.response_coordinate, self.reference_coordinate
        if self.D.get('transposed', False):
            H = np.swapaxes(H, 1, 2)
            responses, references = references, responses
        return transfer_function_array(self.frequency, np.moveaxis(H, 0, -1),
                                       outer_product(responses, references))

    def set_geometry(self, geometry):
        """Set the test geometry used to plot mode shapes.

        Parameters
        ----------
        geometry : Geometry
            Geometry containing the nodes of the response coordinates.
        """
        self.geometry = geometry

    def plot_shapes(self, geometry=None, **plot_shape_kwargs):
        """Animate the identified mode shapes on the test geometry.

        Parameters
        ----------
        geometry : Geometry, optional
            Geometry to plot on.  The default is the one given to the
            constructor, :py:func:`AMI_GUI` or :py:meth:`set_geometry`.
        **plot_shape_kwargs
            Passed to
            :py:meth:`Geometry.plot_shape<sdynpy.core.sdynpy_geometry.Geometry.plot_shape>`.

        Returns
        -------
        ShapePlotter
            The plot window.

        Raises
        ------
        ValueError
            If no geometry has been given, no modes have been identified, or
            the geometry does not contain any of the measured nodes.
        """
        geometry = self.geometry if geometry is None else geometry
        if geometry is None:
            raise ValueError('No geometry is loaded, so the mode shapes cannot be plotted.  '
                             'Load one with sdpy.Geometry.from_unv(...) and pass it to '
                             'AMI_GUI(frfs, geometry=geometry) or ami.set_geometry(geometry).')
        if self.n_modes == 0:
            raise ValueError('No modes have been identified yet, so there are no shapes to plot.')
        shapes = self.shapes()
        nodes = np.unique(shapes.coordinate.node)
        missing = np.setdiff1d(nodes, geometry.node.id)
        if missing.size == nodes.size:
            raise ValueError('None of the measured nodes are in the geometry; check that the '
                             'geometry belongs to these measurements.')
        if missing.size > 0:
            warnings.warn('{:} measured node(s) are not in the geometry and are not plotted: '
                          '{:}'.format(missing.size, missing.tolist()))
            shapes = shapes.reduce(geometry.node.id)
        return geometry.plot_shape(shapes, **plot_shape_kwargs)

    def __repr__(self):
        if 'H' not in self.D:
            return 'AMI(empty)'
        return 'AMI({:} responses, {:} references, {:} frequency lines, {:} modes)'.format(
            self.D.No, self.D.Ni, self.D.Nf, self.n_modes)


def AMI_GUI(frfs, settings=None, geometry=None, transpose=False, block=None):
    """Run the Algorithm of Mode Isolation in its graphical user interface.

    Parameters
    ----------
    frfs : TransferFunctionArray or str
        Frequency response functions (see :py:class:`AMI`), or the path to a
        restart file saved with :py:meth:`AMI.save` (.pkl) or
        :py:meth:`AMI.save_mat` / the MATLAB version of AMI (.mat).
    settings : AMISettings, optional
        AMI options (see :py:class:`AMI`).  Not used when restarting.
    geometry : Geometry, optional
        Test geometry for AMI-Menu > Plot Shapes on Geometry.
    transpose : bool, optional
        Swap responses and references using reciprocity (see
        :py:class:`AMI`).  Not used when restarting.
    block : bool, optional
        If True, wait until the window is closed or AMI-Menu > Finished is
        chosen.  The default blocks in a plain Python script and returns
        immediately in IPython (Spyder, Jupyter, the VS Code Interactive
        Window), where the window stays open while you keep working.

    Returns
    -------
    AMI
        The AMI object.  Modes are stored in it as they are identified, so
        :py:meth:`AMI.shapes` can be called once you are done.
    """
    from .ami.gui import QtUI
    from .ami.io import ami_restart
    if isinstance(frfs, (str, os.PathLike)):
        ui = QtUI()
        obj = ami_restart(frfs, ui=ui, block=False, cls=AMI)
        obj.set_geometry(geometry)
        if block is not False:  # ami_restart showed the window without blocking
            ui.show(block=block)
        return obj
    ui = QtUI()
    obj = AMI(frfs, settings, ui, transpose, geometry)
    ui.plot_main(None, None, 'init')
    ui.show(block=block)
    return obj
