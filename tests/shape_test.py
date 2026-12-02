# -*- coding: utf-8 -*-
"""
Created on Wed Aug 24 12:17:18 2022

@author: dprohe
"""

import sys
sys.path.insert(0,'./src')
import sdynpy as sdpy
import pytest
import os
THIS_DIR = os.path.dirname(os.path.abspath(__file__))

import numpy as np

@pytest.fixture
def real_shape_information():
    n_shapes = 30
    n_nodes = 20
    frequencies = np.arange(n_shapes)*0.1
    dampings = np.arange(n_shapes)*0.01
    coordinates = sdpy.coordinate.from_nodelist(np.arange(n_nodes)+1)
    shapes = np.arange(n_shapes*coordinates.size).reshape(n_shapes,coordinates.size)*1.0
    modal_masses = ((np.arange(n_shapes) % 2)+1)*0.25
    return {'frequency':frequencies,
            'damping':dampings,
            'coordinate':coordinates,
            'shape_matrix':shapes,
            'modal_mass':modal_masses}

def test_construct_shape(real_shape_information):
    shape = sdpy.shape_array(**real_shape_information)
    assert np.all(shape.frequency == real_shape_information['frequency'])
    assert np.all(shape.damping == real_shape_information['damping'])
    assert np.all(shape.modal_mass == real_shape_information['modal_mass'])
    assert np.all(shape.shape_matrix == real_shape_information['shape_matrix'])
    assert shape.is_complex() is False
    assert shape.ndof == real_shape_information['coordinate'].size

def test_shape_reduction(real_shape_information):
    shape = sdpy.shape_array(**real_shape_information)
    indices = [1,2,5,10]
    coordinates = real_shape_information['coordinate'][indices]
    shape_matrix_truth = real_shape_information['shape_matrix'][...,indices]
    reduced_shape = shape.reduce(coordinates)
    assert np.allclose(shape_matrix_truth, reduced_shape.shape_matrix)
    
def test_shape_coordinate_indexing(real_shape_information):
    shape = sdpy.shape_array(**real_shape_information).reshape(2,3,5)
    node_indices = np.array([2,4,3,5])
    coordinates = sdpy.coordinate.from_nodelist(node_indices+1,flatten=False)
    shape_matrix = shape[coordinates]
    negative_shape_matrix = shape[-coordinates]
    truth_matrix = real_shape_information['shape_matrix'].reshape(2,3,5,-1,3)
    truth_matrix = truth_matrix[...,node_indices,:]
    assert shape_matrix.shape == shape.shape+coordinates.shape
    assert np.allclose(shape_matrix, truth_matrix)
    assert np.allclose(negative_shape_matrix,-truth_matrix)

def test_compute_frf_complex_modal_a():
    M = np.diag([1.0, 1.5, 0.8])
    K = np.array([[4e5, -2e5, 0], [-2e5, 5e5, -3e5], [0, -3e5, 3e5]])
    C = np.diag([40.0, 0, 0])
    S = np.block([[np.zeros((3, 3)), np.eye(3)], [-np.linalg.solve(M, K), -np.linalg.solve(M, C)]])
    lam, V = np.linalg.eig(S)
    keep = np.flatnonzero(lam.imag > 0)
    lam, psi = lam[keep], V[:3, keep]
    modal_a = np.array([p @ (2 * l * M + C) @ p for l, p in zip(lam, psi.T)])
    dofs = sdpy.coordinate_array(string_array=['1X+', '2X+', '3X+'])
    shapes = sdpy.shape_array(dofs, psi.T, np.abs(lam) / (2 * np.pi), -lam.real / np.abs(lam), modal_a)
    freq = np.linspace(0.5, 150.0, 200)
    frf = shapes.compute_frf(freq, dofs, dofs, displacement_derivative=0)
    exact = np.array([np.linalg.inv(K - w**2 * M + 1j * w * C) for w in 2 * np.pi * freq])
    assert np.allclose(np.moveaxis(frf.ordinate, -1, 0), exact, rtol=0, atol=1e-10 * np.abs(exact).max())

def test_write_complex_shape_to_unv(tmp_path):
    dofs = sdpy.coordinate_array(string_array=['1X+', '1Y+', '1Z+', '1RX+', '1RY+', '1RZ+'])
    shapes = sdpy.shape_array(dofs, np.arange(1, 7)[None] * (1 + 2j), [20.0], [0.02], [1.0])
    shapes.write_to_unv(str(tmp_path / 'shape.unv'))
    lines = open(str(tmp_path / 'shape.unv')).read().splitlines()
    assert lines[7].split()[5] == '6'
    eigenvalue, modal_a, modal_b = (complex(float(a), float(b)) for a, b in zip(lines[9].split()[::2], lines[9].split()[1::2]))
    assert np.isclose(eigenvalue, -modal_b / modal_a)
    assert np.allclose(sdpy.ShapeArray.load(str(tmp_path / 'shape.unv')).shape_matrix, shapes.shape_matrix)