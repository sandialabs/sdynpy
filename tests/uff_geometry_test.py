# -*- coding: utf-8 -*-
"""
Tests for reading geometry from the older universal file datasets 15 (nodes)
and 18 (coordinate systems).
"""

import sys
sys.path.insert(0, './src')
import sdynpy as sdpy
import pytest

import numpy as np

from sdynpy.fileio.sdynpy_uff_datasets.sdynpy_uff_dataset_15 import Sdynpy_UFF_Dataset_15
from sdynpy.fileio.sdynpy_uff_datasets.sdynpy_uff_dataset_18 import Sdynpy_UFF_Dataset_18


def _write_unv(path, datasets):
    """Write datasets to a universal file, with the delimiters readunv expects."""
    with open(path, 'w') as f:
        for dataset in datasets:
            f.write('    -1\n{:>6d}\n'.format(dataset.dataset_number))
            f.write(dataset.write_string())
            f.write('    -1\n')


def _rotation_z(degrees):
    """Rows are the rotated x, y and z axes (the CoordinateSystemArray layout)."""
    angle = np.radians(degrees)
    return np.array([[np.cos(angle), np.sin(angle), 0],
                     [-np.sin(angle), np.cos(angle), 0],
                     [0, 0, 1]])


@pytest.fixture
def nodes_15():
    return Sdynpy_UFF_Dataset_15(node_labels=np.array([1, 2, 3]),
                                 export_coordinate_systems=np.array([0, 1, 2]),
                                 displacement_coordinate_systems=np.array([0, 1, 2]),
                                 colors=np.array([1, 2, 3]),
                                 coordinates=np.array([[0.0, 0.0, 0.0],
                                                       [1.0, 0.0, 0.0],
                                                       [1.0, 0.0, 0.0]]))


@pytest.fixture
def coordinate_systems_18():
    # System 1: rotated 90 degrees about Z, origin at (1, 0, 0) in the global system
    # System 2: defined in system 1, rotated 90 degrees about Z, origin at (1, 0, 0)
    #           of system 1, i.e. at (1, 1, 0) and rotated 180 degrees in global
    return Sdynpy_UFF_Dataset_18(cs_labels=[1, 2], cs_types=[0, 0], reference_cs_labels=[0, 1],
                                 cs_colors=[2, 2], definition_methods=[1, 1],
                                 cs_names=['Rotated', 'Child'],
                                 origins=[[1, 0, 0], [1, 0, 0]],
                                 x_axis_points=[[1, 1, 0], [1, 1, 0]],
                                 xz_plane_points=[[1, 0, 1], [1, 0, 1]])


def test_dataset_15_round_trip(tmp_path, nodes_15):
    path = tmp_path / 'nodes.unv'
    _write_unv(path, [nodes_15])
    dataset, = sdpy.unv.readunv(str(path))[15]
    assert np.all(dataset.node_labels == nodes_15.node_labels)
    assert np.all(dataset.export_coordinate_systems == nodes_15.export_coordinate_systems)
    assert np.all(dataset.displacement_coordinate_systems
                  == nodes_15.displacement_coordinate_systems)
    assert np.all(dataset.colors == nodes_15.colors)
    assert np.allclose(dataset.coordinates, nodes_15.coordinates)


def test_dataset_18_round_trip(tmp_path, coordinate_systems_18):
    path = tmp_path / 'cs.unv'
    _write_unv(path, [coordinate_systems_18])
    dataset, = sdpy.unv.readunv(str(path))[18]
    assert np.all(dataset.cs_labels == [1, 2])
    assert np.all(dataset.reference_cs_labels == [0, 1])
    assert dataset.cs_names == ['Rotated', 'Child']
    assert np.allclose(dataset.origins, coordinate_systems_18.origins)
    assert np.allclose(dataset.x_axis_points, coordinate_systems_18.x_axis_points)
    assert np.allclose(dataset.xz_plane_points, coordinate_systems_18.xz_plane_points)


def test_dataset_18_local_matrices(coordinate_systems_18):
    matrices = coordinate_systems_18.local_matrices()
    for matrix in matrices:
        assert np.allclose(matrix[:3], _rotation_z(90))
        assert np.allclose(matrix[3], [1, 0, 0])


def test_dataset_18_axes_are_orthonormal_for_skewed_points():
    # The +xz plane point need not be on the z axis or at unit distance
    dataset = Sdynpy_UFF_Dataset_18([5], [0], [0], [1], [1], ['Skewed'],
                                    origins=[[1, 2, 3]], x_axis_points=[[3, 2, 3]],
                                    xz_plane_points=[[2, 2, 7]])
    axes = dataset.local_matrices()[0, :3]
    assert np.allclose(axes @ axes.T, np.eye(3))
    assert np.allclose(axes, np.eye(3))


def test_dataset_18_global_matrices_follow_reference_chain(coordinate_systems_18):
    matrices = coordinate_systems_18.global_matrices()
    assert np.allclose(matrices[0][:3], _rotation_z(90))
    assert np.allclose(matrices[0][3], [1, 0, 0])
    assert np.allclose(matrices[1][:3], _rotation_z(180))
    assert np.allclose(matrices[1][3], [1, 1, 0])


def test_dataset_18_missing_reference_warns():
    dataset = Sdynpy_UFF_Dataset_18([3], [0], [7], [1], [1], ['Orphan'],
                                    origins=[[0, 0, 0]], x_axis_points=[[1, 0, 0]],
                                    xz_plane_points=[[0, 0, 1]])
    with pytest.warns(UserWarning, match='not defined'):
        matrices = dataset.global_matrices()
    assert np.allclose(matrices[0], dataset.local_matrices()[0])


def test_geometry_from_unv_with_datasets_15_and_18(tmp_path, nodes_15, coordinate_systems_18):
    path = tmp_path / 'geometry.unv'
    _write_unv(path, [coordinate_systems_18, nodes_15])
    geometry = sdpy.Geometry.from_unv(sdpy.unv.readunv(str(path)))
    assert np.all(np.sort(geometry.node.id) == [1, 2, 3])
    # Node 2 is at x = 1 in system 1 -> (1, 1, 0); node 3 is at x = 1 in system 2 -> (0, 1, 0)
    assert np.allclose(geometry.global_node_coordinate([1, 2, 3]),
                       [[0, 0, 0], [1, 1, 0], [0, 1, 0]])
    # Displacement directions use each node's displacement coordinate system
    directions = geometry.global_deflection(sdpy.coordinate_array([1, 2, 3], 'X+'))
    assert np.allclose(directions, [[1, 0, 0], [0, 1, 0], [-1, 0, 0]])


def test_duplicate_dataset_18_systems_are_combined(tmp_path, nodes_15, coordinate_systems_18):
    # Some software writes each coordinate system more than once
    duplicated = Sdynpy_UFF_Dataset_18(
        np.tile(coordinate_systems_18.cs_labels, 2),
        np.tile(coordinate_systems_18.cs_types, 2),
        np.tile(coordinate_systems_18.reference_cs_labels, 2),
        np.tile(coordinate_systems_18.cs_colors, 2),
        np.tile(coordinate_systems_18.definition_methods, 2),
        coordinate_systems_18.cs_names * 2,
        np.tile(coordinate_systems_18.origins, (2, 1)),
        np.tile(coordinate_systems_18.x_axis_points, (2, 1)),
        np.tile(coordinate_systems_18.xz_plane_points, (2, 1)))
    path = tmp_path / 'geometry.unv'
    _write_unv(path, [duplicated, nodes_15])
    geometry = sdpy.Geometry.from_unv(sdpy.unv.readunv(str(path)))
    cs_ids = geometry.coordinate_system.id
    assert np.unique(cs_ids).size == cs_ids.size
    assert np.allclose(geometry.global_node_coordinate([2, 3]), [[1, 1, 0], [0, 1, 0]])


def test_dataset_2411_still_read(tmp_path):
    # Files with the newer node dataset are not affected
    nodes = sdpy.node_array([1, 2], [[0, 0, 0], [1, 2, 3]])
    geometry = sdpy.Geometry(nodes, sdpy.coordinate_system_array(1))
    path = tmp_path / 'new.unv'
    geometry.write_to_unv(str(path))
    geometry_read = sdpy.Geometry.from_unv(sdpy.unv.readunv(str(path)))
    assert np.allclose(geometry_read.global_node_coordinate([1, 2]), [[0, 0, 0], [1, 2, 3]])


def test_dataset_164_blank_temperature_mode(tmp_path):
    # Simcenter Testlab leaves the temperature mode blank and writes D exponents
    path = tmp_path / 'units.unv'
    with open(path, 'w') as f:
        f.write('    -1\n'
                '   164\n'
                '         9USER_DEFINED\n'
                '  1.00000000000000000D+00  1.00000000000000000D+00  1.00000000000000000D+00\n'
                ' -2.73149999999999977D+02\n'
                '    -1\n')
    dataset, = sdpy.unv.readunv(str(path))[164]
    assert dataset.temperature_mode is None
    assert dataset.units_code == 9
    assert '\n' in dataset.write_string()
