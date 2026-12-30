"""sdpy.AMI: AMI on SDynPy TransferFunctionArrays, with ShapeArray and FRF results."""

import numpy as np
import pytest

import sdynpy as sdpy
from sdynpy.modal.ami import ScriptedUI

FREQUENCIES = np.array([42.0, 67.0, 103.0])
DAMPING = np.array([0.010, 0.015, 0.008])
NODES = np.arange(1, 9)


@pytest.fixture(scope='module')
def true_shapes():
    rng = np.random.default_rng(10)
    coordinates = sdpy.coordinate_array(NODES, 'Z+')
    return sdpy.shape_array(coordinates, rng.standard_normal((3, NODES.size)),
                            FREQUENCIES, DAMPING)


@pytest.fixture(scope='module')
def frfs(true_shapes):
    """Accelerance FRFs at all nodes for references at nodes 1 and 5."""
    frequencies = np.linspace(0, 150, 1201)
    return true_shapes.compute_frf(frequencies,
                                   responses=sdpy.coordinate_array(NODES, 'Z+'),
                                   references=sdpy.coordinate_array([1, 5], 'Z+'),
                                   displacement_derivative=2)


def accept_all():
    return ScriptedUI(lambda kind, prompt, options:
                      'No' if prompt.startswith(('Continue', 'Do you want to try a higher'))
                      else 'Yes')


@pytest.fixture(scope='module')
def identified(frfs):
    ami = sdpy.AMI(frfs, sdpy.AMISettings(DVA='A', FRF_RF=10, AutoSubLevel=0.5), accept_all())
    ami.ami_autosub('auto')
    ami.ami_isolate()
    return ami


def test_data_and_coordinates(frfs, identified):
    ami = identified
    assert ami.D.H.shape == (1201, NODES.size, 2)
    assert np.allclose(ami.frequency, frfs.flatten()[0].abscissa)
    assert np.all(ami.response_coordinate == sdpy.coordinate_array(NODES, 'Z+'))
    assert np.all(ami.reference_coordinate == sdpy.coordinate_array([1, 5], 'Z+'))
    matrix = frfs.reshape_to_matrix()
    assert np.allclose(np.moveaxis(ami.D.H, 0, -1), matrix.ordinate)


def test_modes_are_recovered(identified):
    fn, zt, _, _ = identified.modal_params()
    assert fn.size == FREQUENCIES.size
    assert np.allclose(np.sort(fn), FREQUENCIES, rtol=1e-6)
    assert np.allclose(zt[np.argsort(fn)], DAMPING, rtol=1e-4)


def test_shapes(identified, true_shapes):
    shapes = identified.shapes()
    assert isinstance(shapes, sdpy.ShapeArray)
    assert shapes.size == FREQUENCIES.size
    assert not shapes.is_complex()
    assert np.allclose(np.sort(shapes.frequency), FREQUENCIES, rtol=1e-6)
    assert np.allclose(np.linalg.norm(shapes.shape_matrix, axis=-1), 1)
    assert np.all(shapes.comment1 == 'AMI: unit-normalized, not mass-scaled')
    mac = sdpy.shape.mac(true_shapes, shapes[np.argsort(shapes.frequency)])
    assert np.allclose(np.diag(mac), 1, atol=1e-8)
    complex_shapes = identified.shapes(complex_modes=True)
    assert complex_shapes.is_complex()
    assert np.allclose(complex_shapes.shape_matrix.real, shapes.shape_matrix)


def test_shape_normalization_options(identified):
    with pytest.raises(NotImplementedError):
        identified.shapes(normalization='mass')
    with pytest.raises(ValueError):
        identified.shapes(normalization='other')


def test_resynthesize(frfs, identified):
    fit = identified.resynthesize()
    assert isinstance(fit, sdpy.TransferFunctionArray)
    matrix = frfs.reshape_to_matrix()
    assert fit.shape == matrix.shape
    assert np.all(fit.response_coordinate == matrix.response_coordinate)
    assert np.all(fit.reference_coordinate == matrix.reference_coordinate)
    error = np.linalg.norm(fit.ordinate[..., 1:] - matrix.ordinate[..., 1:])
    assert error / np.linalg.norm(matrix.ordinate[..., 1:]) < 1e-6


def test_transpose(frfs, true_shapes):
    # Roving hammer arrangement: more references than responses
    hammer = true_shapes.compute_frf(np.linspace(0, 150, 1201),
                                     responses=sdpy.coordinate_array([1, 5], 'Z+'),
                                     references=sdpy.coordinate_array(NODES, 'Z+'))
    with pytest.warns(UserWarning, match='transpose=True'):
        sdpy.AMI(hammer, ui=accept_all())
    ami = sdpy.AMI(frfs, ui=accept_all(), transpose=True)
    assert ami.D.H.shape == (1201, 2, NODES.size)
    assert np.all(ami.response_coordinate == sdpy.coordinate_array([1, 5], 'Z+'))
    matrix = frfs.reshape_to_matrix()
    assert np.allclose(ami.D.H, np.moveaxis(matrix.ordinate, -1, 0).swapaxes(1, 2))


def test_resynthesize_after_transpose(frfs):
    ami = sdpy.AMI(frfs, sdpy.AMISettings(DVA='A', FRF_RF=10, AutoSubLevel=0.5), accept_all(),
                   transpose=True)
    ami.ami_autosub('auto')
    ami.ami_isolate()
    fit = ami.resynthesize()
    matrix = frfs.reshape_to_matrix()
    # Returned in the arrangement of the FRFs given to AMI
    assert np.all(fit.response_coordinate == matrix.response_coordinate)
    error = np.linalg.norm(fit.ordinate[..., 1:] - matrix.ordinate[..., 1:])
    assert error / np.linalg.norm(matrix.ordinate[..., 1:]) < 1e-6


def test_settings_are_copied(frfs):
    settings = sdpy.AMISettings(DVA='a')
    sdpy.AMI(frfs, settings, accept_all())
    assert settings.DVA == 'a'


def test_input_checks(frfs):
    with pytest.raises(TypeError):
        sdpy.AMI(np.zeros((10, 2, 2)))
    uneven = frfs.copy()
    uneven.abscissa = uneven.abscissa ** 1.01
    with pytest.raises(ValueError, match='equally spaced'):
        sdpy.AMI(uneven, ui=accept_all())


@pytest.mark.parametrize('extension', ['.pkl', '.mat'])
def test_save_and_load(identified, tmp_path, extension):
    path = tmp_path / ('session' + extension)
    if extension == '.pkl':
        identified.save(path)
    else:
        identified.save_mat(path)
    loaded = sdpy.AMI.load(path, accept_all())
    assert isinstance(loaded, sdpy.AMI)
    assert np.allclose(loaded.M.mode_store, identified.M.mode_store)
    assert np.all(loaded.response_coordinate == identified.response_coordinate)
    shapes, loaded_shapes = identified.shapes(), loaded.shapes()
    assert np.allclose(loaded_shapes.shape_matrix, shapes.shape_matrix)


def test_arrays_without_coordinates(beam):
    # AMI objects created from numpy arrays have no coordinates for ShapeArrays
    H, ws = beam
    ami = sdpy.modal.ami.AMIOBJ(H, ws, ui=accept_all())
    loaded = sdpy.AMI()
    loaded.D, loaded.M, loaded.S = ami.D, ami.M, ami.S
    with pytest.raises(ValueError, match='coordinates'):
        loaded.shapes()


def test_gui_opens(frfs, identified, tmp_path):
    pytest.importorskip('qtpy')
    gui = sdpy.AMI_GUI(frfs, sdpy.AMISettings(DVA='A'), block=False)
    assert isinstance(gui, sdpy.AMI)
    assert gui.ui.win.isVisible()
    gui.ui.win.close()
    path = tmp_path / 'session.pkl'
    identified.save(path)
    restarted = sdpy.AMI_GUI(str(path), block=False)
    assert isinstance(restarted, sdpy.AMI)
    assert restarted.n_modes == identified.n_modes
    restarted.ui.win.close()


@pytest.fixture
def geometry():
    nodes = sdpy.node_array(NODES[:6], np.column_stack((NODES[:6], np.zeros(6), np.zeros(6))))
    return sdpy.Geometry(nodes, sdpy.coordinate_system_array(1))


@pytest.fixture
def fake_plot_shape(monkeypatch):
    """Replace the 3D plot window, which needs a display, with a record of the call."""
    calls = []
    monkeypatch.setattr(sdpy.Geometry, 'plot_shape',
                        lambda self, shapes, **kwargs: calls.append(shapes) or 'plot window')
    return calls


def test_plot_shapes_needs_geometry(identified):
    with pytest.raises(ValueError, match='No geometry is loaded'):
        identified.plot_shapes()


def test_plot_shapes(identified, geometry, fake_plot_shape):
    # Nodes 7 and 8 were measured but are not in this geometry
    with pytest.warns(UserWarning, match=r'2 measured node\(s\)'):
        assert identified.plot_shapes(geometry) == 'plot window'
    shapes, = fake_plot_shape
    assert shapes.size == identified.n_modes
    assert np.all(np.isin(shapes.coordinate.node, NODES[:6]))
    wrong = sdpy.Geometry(sdpy.node_array([100], [[0, 0, 0]]), sdpy.coordinate_system_array(1))
    with pytest.raises(ValueError, match='None of the measured nodes'):
        identified.plot_shapes(wrong)


def test_gui_menu_plot_shapes(frfs, geometry, fake_plot_shape):
    pytest.importorskip('qtpy')
    gui = sdpy.AMI_GUI(frfs, sdpy.AMISettings(DVA='A'), block=False)
    qt = gui.ui
    qt.plot_shapes_on_geometry()
    assert 'No geometry is loaded' in qt.win.displaytext.text()
    gui.set_geometry(geometry)
    qt.plot_shapes_on_geometry()
    assert 'No modes have been identified' in qt.win.displaytext.text()
    # Identify the modes without clicking, then use the menu item again
    gui.attach_ui(accept_all())
    gui.ami_autosub('auto')
    gui.ami_isolate()
    with pytest.warns(UserWarning):
        qt.plot_shapes_on_geometry()
    assert len(fake_plot_shape) == 1
    menu = qt.win.menuBar().actions()[0].menu()
    assert 'Plot Shapes on Geometry' in [action.text() for action in menu.actions()]
