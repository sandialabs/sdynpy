"""The AMI example script (docs/book/assets/ami/run_ami_geo.py) runs headless on its data.

The answers are the ones given in the GUI in the example notebook
(docs/book/examples/ami_modal_test.ipynb), so this also checks that the
numbers quoted there still come out.
"""

import importlib.util
import os

import matplotlib
import numpy as np
import pytest

import sdynpy as sdpy
from sdynpy.modal.ami import ScriptedUI

EXAMPLE_DIR = os.path.join(os.path.dirname(__file__), '..', '..', 'docs', 'book', 'assets', 'ami')


@pytest.fixture(scope='module')
def script():
    spec = importlib.util.spec_from_file_location(
        'run_ami_geo', os.path.join(EXAMPLE_DIR, 'run_ami_geo.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def no_windows(monkeypatch):
    """Keep show_results from opening plot windows."""
    matplotlib.use('Agg')
    monkeypatch.setattr(sdpy.Geometry, 'plot_shape', lambda self, shapes, **kwargs: 'plot window')


def settings():
    return sdpy.AMISettings(FRF_RF=10, AutoSubLevel=0.5, DVA='A')


def test_mimo_beam(script, no_windows):
    frfs, geometry = script.load_data(os.path.join(EXAMPLE_DIR, 'ffbeam_20input_MIMO.npz'))
    assert geometry is None
    assert frfs.shape == (20, 2)
    answers = (['No', 'Quit']
               + [(370, 390), 'Yes', '2', 'Yes', 'No']
               + ['No', 'Yes', 'Yes'] * 5 + ['No', 'Quit']
               + ['10']
               + [(1115, 1155), 'Yes', '2', 'Yes', 'No'])
    ami = sdpy.AMI(frfs, settings(), ui=ScriptedUI(answers))
    ami.ami_autosub('auto')
    ami.ami_autosub('man')
    ami.ami_autosub('auto')
    ami.ami_isolate()
    ami.ami_elimmodes()
    ami.ami_autosub('man')
    ami.ami_isolate()
    shapes, figure = script.show_results(ami)
    expected = [42.42, 117.66, 231.49, 374.21, 385.28, 577.78, 755.49, 809.06,
                1077.84, 1133.69, 1139.24, 1164.57, 1386.78, 1523.49]
    assert np.allclose(shapes.frequency, expected, atol=0.01)
    assert isinstance(figure, matplotlib.figure.Figure)


def test_wind_turbine(script, no_windows):
    frfs, geometry = script.load_data(script.DEFAULT_DATA, script.DEFAULT_GEO,
                                      script.DEFAULT_BAND)
    assert geometry.node.size == 68
    assert frfs.shape == (378,)
    assert frfs.abscissa.min() >= 10 and frfs.abscissa.max() <= 80
    answers = (['No', 'Yes', 'Yes'] * 5 + ['Yes', 'Yes']
               + ['No', 'Yes', 'Yes'] * 3 + ['No', 'Quit'])
    ami = sdpy.AMI(frfs, settings(), ui=ScriptedUI(answers), geometry=geometry, transpose=True)
    ami.ami_autosub('auto')
    ami.ami_isolate()
    shapes, plot = script.show_results(ami)
    expected = [17.52, 18.22, 19.45, 20.79, 21.64, 31.63, 38.19, 52.58, 71.83, 74.33]
    assert np.allclose(shapes.frequency, expected, atol=0.01)
    assert plot == 'plot window'
    # Shapes at all of the hammer locations, every one of which is in the geometry
    assert shapes.coordinate.shape[-1] == 126
    assert np.all(np.isin(shapes[0].coordinate.node, geometry.node.id))
