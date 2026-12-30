# -*- coding: utf-8 -*-
"""
Nodes (older format)

This dataset defines the node positions, colors, and coordinate systems in a
geometry.  It holds the same information as dataset 2411, in single precision.
Dataset 15 is still written by some test software, e.g. Bruel & Kjaer Pulse
and Labshop.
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

from ..sdynpy_uff import parse_uff_line, write_uff_line
import numpy as np


class Sdynpy_UFF_Dataset_15:
    """Universal file dataset 15: nodes.

    The attributes have the same names as those of dataset 2411, so the two
    datasets can be used interchangeably when creating a NodeArray.
    """

    def __init__(self, node_labels=np.array((1,)), export_coordinate_systems=np.array((1,)),
                 displacement_coordinate_systems=np.array((1,)), colors=np.array((1,)),
                 coordinates=np.array([(0, 0, 0)])):
        self.node_labels = node_labels
        self.export_coordinate_systems = export_coordinate_systems
        self.displacement_coordinate_systems = displacement_coordinate_systems
        self.colors = colors
        self.coordinates = coordinates

    @property
    def dataset_number(self):
        return 15

    @classmethod
    def from_uff_data_array(cls, data):
        # Transform from binary to ascii
        data = [line.decode() for line in data if line.strip()]
        nnodes = len(data)
        node_labels = np.empty(nnodes, dtype=int)
        export_coordinate_systems = np.empty(nnodes, dtype=int)
        displacement_coordinate_systems = np.empty(nnodes, dtype=int)
        coordinates = np.empty((nnodes, 3), dtype=float)
        colors = np.empty(nnodes, dtype=int)
        for i, line in enumerate(data):
            #            Record 1:        FORMAT(4I10,1P3E13.5)
            #                 Field 1       -- node label
            #                 Field 2       -- definition coordinate system number
            #                 Field 3       -- displacement coordinate system number
            #                 Field 4       -- color
            #                 Field 5-7     -- 3 - dimensional coordinates of node
            #                                  in the definition system
            (node_labels[i], export_coordinate_systems[i], displacement_coordinate_systems[i],
             colors[i], *coordinates[i, :]) = [
                 0 if value is None else value
                 for value in parse_uff_line(line, 4 * ['I10'] + 3 * ['E13.5'])]
        return cls(node_labels, export_coordinate_systems, displacement_coordinate_systems,
                   colors, coordinates)

    def __repr__(self):
        return 'Sdynpy_UFF_Dataset_15<{} node(s)>'.format(len(self.node_labels))

    def write_string(self):
        return_string = ''
        for node_label, export_coordinate_system, displacement_coordinate_system, color, coordinates in zip(
                self.node_labels, self.export_coordinate_systems,
                self.displacement_coordinate_systems, self.colors, self.coordinates):
            return_string += write_uff_line([node_label, export_coordinate_system,
                                             displacement_coordinate_system, color]
                                            + list(coordinates),
                                            4 * ['I10'] + 3 * ['E13.5'])
        return return_string

    def __str__(self):
        lines = self.write_string().split('\n')
        if len(lines) > 8:
            return 'Dataset 15: Nodes\n  ' + '\n  '.join(lines[0:5] + ['.', '.', '.'])
        else:
            return 'Dataset 15: Nodes\n  ' + '\n  '.join(lines)


def read(data):
    return Sdynpy_UFF_Dataset_15.from_uff_data_array(data)
