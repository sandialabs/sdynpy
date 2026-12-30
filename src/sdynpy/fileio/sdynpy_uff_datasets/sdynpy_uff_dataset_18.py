# -*- coding: utf-8 -*-
"""
Coordinate Systems (older format)

This dataset defines coordinate systems in a geometry.  Unlike dataset 2420,
which stores a transformation matrix, each coordinate system is defined by
three points (its origin, a point on its +X axis and a point in its +XZ plane),
given in a reference coordinate system that may itself be defined in this
dataset.  Dataset 18 is still written by some test software, e.g. Bruel &
Kjaer Pulse and Labshop.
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

import warnings

from ..sdynpy_uff import UFFReadError, parse_uff_line, write_uff_line
import numpy as np


class Sdynpy_UFF_Dataset_18:
    """Universal file dataset 18: coordinate systems defined by three points."""

    def __init__(self, cs_labels=(), cs_types=(), reference_cs_labels=(), cs_colors=(),
                 definition_methods=(), cs_names=(),
                 origins=np.zeros((0, 3)), x_axis_points=np.zeros((0, 3)),
                 xz_plane_points=np.zeros((0, 3))):
        self.cs_labels = np.asarray(cs_labels, dtype=int)
        self.cs_types = np.asarray(cs_types, dtype=int)
        self.reference_cs_labels = np.asarray(reference_cs_labels, dtype=int)
        self.cs_colors = np.asarray(cs_colors, dtype=int)
        self.definition_methods = np.asarray(definition_methods, dtype=int)
        self.cs_names = list(cs_names)
        self.origins = np.asarray(origins, dtype=float).reshape(-1, 3)
        self.x_axis_points = np.asarray(x_axis_points, dtype=float).reshape(-1, 3)
        self.xz_plane_points = np.asarray(xz_plane_points, dtype=float).reshape(-1, 3)

    @property
    def dataset_number(self):
        return 18

    @classmethod
    def from_uff_data_array(cls, data):
        # Transform from binary to ascii
        data = [line.decode() for line in data]
        # Drop blank lines at the end of the dataset
        while data and not data[-1].strip():
            data.pop()
        if len(data) % 4 != 0:
            raise UFFReadError('Dataset 18 should have 4 lines per coordinate system, '
                               'found {:} lines'.format(len(data)))
        values = {key: [] for key in ['labels', 'types', 'references', 'colors', 'methods',
                                      'names', 'origins', 'x_points', 'xz_points']}
        for index in range(0, len(data), 4):
            #   Record 1:        FORMAT(5I10)
            #       Field 1       -- coordinate system number
            #       Field 2       -- coordinate system type
            #                        (0 = Cartesian, 1 = cylindrical, 2 = spherical)
            #       Field 3       -- reference coordinate system number
            #       Field 4       -- color
            #       Field 5       -- method of definition
            #                        (1 = origin, +x axis, +xz plane)
            label, cs_type, reference, color, method = [
                0 if value is None else value for value in parse_uff_line(data[index], 5 * ['I10'])]
            #   Record 2:        FORMAT(20A2)
            #       Field 1       -- coordinate system name
            name, = parse_uff_line(data[index + 1], ['A40'])
            #   Record 3:        FORMAT(1P6E13.5)
            #       Field 1-3     -- origin of new system specified in reference system
            #       Field 4-6     -- point on +x axis of the new system specified in
            #                        reference system
            #   Record 4:        FORMAT(1P3E13.5)
            #       Field 1-3     -- point on +xz plane of the new system specified in
            #                        reference system
            points = [0.0 if value is None else value
                      for value in (parse_uff_line(data[index + 2], 6 * ['E13.5'])
                                    + parse_uff_line(data[index + 3], 3 * ['E13.5']))]
            values['labels'].append(label)
            values['types'].append(cs_type)
            values['references'].append(reference)
            values['colors'].append(color)
            values['methods'].append(method)
            values['names'].append('' if name is None else name.strip())
            values['origins'].append(points[0:3])
            values['x_points'].append(points[3:6])
            values['xz_points'].append(points[6:9])
        return cls(values['labels'], values['types'], values['references'], values['colors'],
                   values['methods'], values['names'], values['origins'],
                   values['x_points'], values['xz_points'])

    def local_matrices(self):
        """Transformation matrices relative to each system's reference system.

        Returns
        -------
        matrices : ndarray
            Array of shape (n, 4, 3).  Rows 0-2 of each matrix are the unit X,
            Y and Z axes of the coordinate system and row 3 is its origin, all
            expressed in the reference coordinate system.  This is the matrix
            layout used by
            :py:class:`CoordinateSystemArray<sdynpy.core.sdynpy_geometry.CoordinateSystemArray>`.
        """
        if np.any(self.definition_methods != 1):
            warnings.warn('Dataset 18 coordinate systems with a method of definition other '
                          'than 1 (origin, +x axis, +xz plane) are read as method 1.')
        x_axis = self.x_axis_points - self.origins
        y_axis = np.cross(self.xz_plane_points - self.origins, x_axis)
        z_axis = np.cross(x_axis, y_axis)
        axes = np.stack((x_axis, y_axis, z_axis), axis=1)
        axes /= np.linalg.norm(axes, axis=-1, keepdims=True)
        return np.concatenate((axes, self.origins[:, np.newaxis, :]), axis=1)

    def global_matrices(self, known_matrices=None):
        """Transformation matrices relative to the global coordinate system.

        Each coordinate system is expressed in its reference system, which may
        itself be defined relative to another one.  This follows the chain of
        reference systems back to the global system (number 0).

        Parameters
        ----------
        known_matrices : dict, optional
            Global (4, 3) matrices of reference systems that are not defined in
            this dataset, keyed by coordinate system number, e.g. from dataset
            2420 or other dataset 18 blocks.  The default is None.

        Returns
        -------
        matrices : ndarray
            Array of shape (n, 4, 3) with the same layout as
            :py:meth:`local_matrices`, expressed in the global system.
        """
        local = dict(zip(self.cs_labels.tolist(), self.local_matrices()))
        references = dict(zip(self.cs_labels.tolist(), self.reference_cs_labels.tolist()))
        types = dict(zip(self.cs_labels.tolist(), self.cs_types.tolist()))
        known = {} if known_matrices is None else dict(known_matrices)
        resolved = {}

        def resolve(label, chain):
            if label in resolved:
                return resolved[label]
            matrix = local[label]
            reference = references[label]
            if reference == 0 or reference == label:
                result = matrix
            elif reference in chain:
                warnings.warn('Coordinate system {:} is part of a circular chain of reference '
                              'systems; treating it as defined in the global system'.format(label))
                result = matrix
            else:
                if reference in local:
                    if types[reference] != 0:
                        warnings.warn('Coordinate system {:} is defined in non-Cartesian '
                                      'coordinate system {:}; treating it as Cartesian'.format(
                                          label, reference))
                    reference_matrix = resolve(reference, chain | {label})
                elif reference in known:
                    reference_matrix = known[reference]
                else:
                    warnings.warn('Coordinate system {:} references coordinate system {:}, '
                                  'which is not defined; treating it as defined in the global '
                                  'system'.format(label, reference))
                    reference_matrix = None
                if reference_matrix is None:
                    result = matrix
                else:
                    reference_axes = reference_matrix[:3]
                    result = np.concatenate(
                        (matrix[:3] @ reference_axes,
                         (reference_matrix[3] + matrix[3] @ reference_axes)[np.newaxis]), axis=0)
            resolved[label] = result
            return result

        return np.array([resolve(label, set()) for label in self.cs_labels.tolist()]).reshape(-1, 4, 3)

    def __repr__(self):
        return 'Sdynpy_UFF_Dataset_18<{} coordinate system(s)>'.format(len(self.cs_labels))

    def write_string(self):
        return_string = ''
        for (label, cs_type, reference, color, method, name,
             origin, x_point, xz_point) in zip(self.cs_labels, self.cs_types,
                                               self.reference_cs_labels, self.cs_colors,
                                               self.definition_methods, self.cs_names,
                                               self.origins, self.x_axis_points,
                                               self.xz_plane_points):
            return_string += (write_uff_line([label, cs_type, reference, color, method],
                                             5 * ['I10'])
                              + write_uff_line([name], ['A40'])
                              + write_uff_line(list(origin) + list(x_point), 6 * ['E13.5'])
                              + write_uff_line(list(xz_point), 3 * ['E13.5']))
        return return_string

    def __str__(self):
        lines = self.write_string().split('\n')
        if len(lines) > 8:
            return 'Dataset 18: Coordinate Systems\n  ' + '\n  '.join(lines[0:5] + ['.', '.', '.'])
        else:
            return 'Dataset 18: Coordinate Systems\n  ' + '\n  '.join(lines)


def read(data):
    return Sdynpy_UFF_Dataset_18.from_uff_data_array(data)
