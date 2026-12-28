import numpy as np
import pytest
import sdynpy as sdpy


@pytest.fixture
def known_modes():
    frequencies = np.array([80.0, 150.0, 260.0, 400.0])
    dampings = np.array([0.01, 0.03, 0.02, 0.01])
    responses = np.arange(1, 9)
    shapes = np.sin(np.outer(np.arange(1, 5), responses)*np.pi/9)
    return frequencies, dampings, shapes


def test_polypy_finds_known_poles_above_band_edge(known_modes):
    frequencies, dampings, shapes = known_modes
    abscissa = np.arange(0, 501, 0.5)
    omega = 2*np.pi*abscissa[:, np.newaxis]
    omega_n = 2*np.pi*frequencies
    modal_frfs = -omega**2/(omega_n**2 - omega**2 + 2j*dampings*omega_n*omega)
    references = [0, 2, 4]
    ordinate = np.einsum('mo,mi,fm->oif', shapes, shapes[:, references], modal_frfs)
    dofs = sdpy.coordinate_array(np.arange(1, 9), 'Z+')
    frfs = sdpy.data_array(sdpy.data.FunctionTypes.FREQUENCY_RESPONSE_FUNCTION, abscissa, ordinate,
                           sdpy.coordinate.outer_product(dofs, dofs[references]))
    polypy = sdpy.PolyPy(frfs, 50.0, 500.0)
    polypy.compute_poles(np.arange(20, 31, 2))
    poles = polypy.pole_list[0]
    closest = [np.argmin(abs(poles['omega'] - omega)) for omega in omega_n]
    assert np.allclose(poles['omega'][closest], omega_n, rtol=1e-5, atol=0)
    assert np.allclose(poles['zeta'][closest], dampings, rtol=1e-3, atol=0)
