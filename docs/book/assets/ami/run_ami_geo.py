"""Experimental modal analysis with AMI: load FRFs (and a geometry), run AMI, plot the modes.

This is the script version of the SDynPy example "Experimental Modal Analysis
with AMI".  Put it in a folder with the example data files:

    FullTurbine_1-FRFs_0-80Hz.uff   wind turbine FRFs (roving hammer, dataset 58)
    FullTurbine_1-Geometry.uff      wind turbine test geometry (datasets 15, 18, 82)
    ffbeam_20input_MIMO.npz         free-free beam FRFs, 20 responses x 2 inputs

Usage:
    python run_ami_geo.py                           # wind turbine example, 10-80 Hz
    python run_ami_geo.py ffbeam_20input_MIMO.npz   # MIMO beam example (no geometry)
    python run_ami_geo.py frfs.uff geometry.uff     # your own FRFs and geometry
    python run_ami_geo.py frfs.uff geometry.uff --band=20,300   # analyze 20-300 Hz only

FRFs can be in a universal file (dataset 58) or a TransferFunctionArray saved
with ``frfs.save(...)``.  The geometry can be any universal file that
``sdpy.Geometry.from_unv`` reads.

Run from a terminal, the script waits while the AMI window is open.  Choose
AMI-Menu > Finished (or close the window) to return; the script then prints the
modal parameters and plots the mode shapes.  Run in the VS Code Interactive
Window, Spyder or Jupyter, the AMI window opens and the script returns
immediately, so you can keep working at the prompt; when you are done
identifying modes, run ``shapes, shape_plot = show_results(ami)``.  If a
geometry is loaded, AMI-Menu > Plot Shapes on Geometry animates the modes at
any time.

The wind turbine data are from the SEM Dynamic Substructuring Wiki,
https://wiki.sem.org/wiki/Dynamic_Substructuring_Wiki.  The FRF file is the
original FullTurbine_1-FRFs.uff cropped to 0-80 Hz; the data in that band are
unchanged.

M.S. Allen and R.J. Kuether, December 2011 (MATLAB); Python and SDynPy, 2026.
"""

import contextlib
import io
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
import sdynpy as sdpy

try:
    HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:  # run as a cell (VS Code Interactive Window, Jupyter): no __file__
    HERE = os.getcwd()

DEFAULT_DATA = os.path.join(HERE, 'FullTurbine_1-FRFs_0-80Hz.uff')
DEFAULT_GEO = os.path.join(HERE, 'FullTurbine_1-Geometry.uff')
DEFAULT_BAND = (10, 80)  # Hz, the band analyzed for the wind turbine example


def read_unv(path, datasets=None):
    """Read a universal file, hiding the line SDynPy prints for each dataset it skips."""
    with contextlib.redirect_stdout(io.StringIO()):
        return sdpy.unv.readunv(path, datasets=datasets)


def load_data(frf_file, geometry_file=None, band=None):
    """Load the FRFs as a TransferFunctionArray and, if a file is given, the test geometry.

    Parameters
    ----------
    frf_file : str
        Universal file with the FRFs (dataset 58), or a TransferFunctionArray
        saved as a .npz file.
    geometry_file : str, optional
        Universal file with the test geometry.
    band : tuple of float, optional
        (minimum, maximum) frequency in Hz to keep.  By default all of the data
        are kept.

    Returns
    -------
    frfs : TransferFunctionArray
    geometry : Geometry or None
    """
    geometry = None
    if geometry_file is not None:
        geometry = sdpy.Geometry.from_unv(read_unv(geometry_file))
        print(f'Geometry from {os.path.basename(geometry_file)}: {geometry.node.size} nodes, '
              f'{geometry.element.size} elements')

    if os.path.splitext(frf_file)[1].lower() == '.npz':
        frfs = sdpy.data.load(frf_file)
    else:
        frfs = sdpy.data.from_unv(read_unv(frf_file, datasets=[58]))
    if band is not None:
        # Trim data to the band of interest before passing to AMI.
        frfs = frfs.extract_elements_by_abscissa(min(band), max(band))
    n_responses = np.unique(frfs.response_coordinate).size
    n_references = np.unique(frfs.reference_coordinate).size
    print(f'Loaded {frfs.size} FRFs from {os.path.basename(frf_file)}: {n_responses} responses, '
          f'{n_references} references, {frfs.num_elements} frequency lines')
    return frfs, geometry


def plot_geometry(geometry, frfs):
    """Plot the geometry with arrows and labels at the measured DOFs.

    Use this plot to check that the geometry and sensor directions were imported correctly.
    """
    coordinates = np.unique(np.concatenate((frfs.response_coordinate.flatten(),
                                            frfs.reference_coordinate.flatten())))
    plotter = geometry.plot_coordinate(coordinates, label_dofs=True, label_font_size=10)
    plotter.add_point_labels(geometry.global_node_coordinate(),
                             [str(n) for n in geometry.node.id],
                             font_size=10, point_size=1, shape_opacity=0.3)
    return plotter


def run_ami(frfs, geometry=None, block=None):
    """Set the AMI options and open the AMI window.

    The modal parameters are stored in the returned AMI object as AMI is used.
    """
    settings = sdpy.AMISettings()  # default options; see help(sdpy.AMISettings)
    settings.FRF_RF = 10           # minimal reduction factor, used to prompt a higher order fit
    settings.AutoSubLevel = 0.5    # subtract automatically until the peak is half its height
    settings.DVA = 'A'             # the data are acceleration/force FRFs

    # Roving hammer data have more references (hammer points) than responses
    # (accelerometers).  AMI gives mode shapes at the responses, so swap them
    # using reciprocity to get shapes at all of the hammer points.
    transpose = (np.unique(frfs.reference_coordinate).size
                 > np.unique(frfs.response_coordinate).size)

    return sdpy.AMI_GUI(frfs, settings, geometry=geometry, transpose=transpose, block=block)


def show_results(ami):
    """Print the modal parameters and plot the mode shapes.

    The shapes are animated on the geometry if one was loaded, and otherwise
    plotted against the response point.  Returns the ShapeArray of the
    identified modes and the plot.
    """
    shapes = ami.shapes()  # real, unit-normalized shapes
    shapes = shapes[np.argsort(shapes.frequency)]
    print('\nMode    fn (Hz)     zeta')
    for k, (f, z) in enumerate(zip(shapes.frequency, shapes.damping)):
        print(f'{k + 1:3d}  {f:10.4f}  {z:9.6f}')
    if ami.geometry is not None:
        return shapes, ami.plot_shapes()

    # No geometry: plot each shape against the response number, one mode per axes
    coordinates = ami.response_coordinate
    ncols = min(shapes.size, 4)
    nrows = int(np.ceil(shapes.size / ncols))
    fig, axes = plt.subplots(nrows, ncols, sharex=True, sharey=True, squeeze=False,
                             figsize=(3 * ncols, 2 * nrows), num='AMI Mode Shapes')
    for ax, shape in zip(axes.flat, shapes):
        ax.plot(np.arange(1, coordinates.size + 1), shape[coordinates], '.-')
        ax.set_title(f'{shape.frequency:.1f} Hz', fontsize='medium')
        ax.grid(True)
    for ax in axes.flat[shapes.size:]:
        ax.set_visible(False)
    fig.supxlabel('Response number (see ami.response_coordinate)')
    fig.supylabel('Mode shape (unit-normalized)')
    fig.tight_layout()
    plt.show(block=False)
    return shapes, fig


def _in_ipython():
    try:
        return get_ipython() is not None  # noqa: F821
    except NameError:
        return False


if __name__ == '__main__':
    # File names given on the command line; ignore other options such as the
    # --f=... that Jupyter/the VS Code Interactive Window pass to the kernel
    args = [a for a in sys.argv[1:] if not a.startswith('-')]
    band = next((tuple(float(f) for f in a.split('=', 1)[1].split(','))
                 for a in sys.argv[1:] if a.startswith('--band=')), None)
    if args:
        frf_file = args[0]
        geometry_file = args[1] if len(args) > 1 else None
    else:
        frf_file, geometry_file = DEFAULT_DATA, DEFAULT_GEO
        band = band or DEFAULT_BAND

    frfs, geometry = load_data(frf_file, geometry_file, band)
    if geometry is not None:
        geometry_plot = plot_geometry(geometry, frfs)

    ami = run_ami(frfs, geometry)
    if ami.n_modes and ami.V.get('finished', True) and not _in_ipython():
        shapes, shape_plot = show_results(ami)
        if geometry is not None:
            shape_plot.app.exec_()  # keep the plot windows open until they are closed
        else:
            plt.show()
    else:
        print('AMI is running.  When you are done, run:  shapes, shape_plot = show_results(ami)')
