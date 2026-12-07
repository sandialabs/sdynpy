# -*- coding: utf-8 -*-
"""
Tools for modeling shakers, and includes commercial shaker objects.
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

# def shaker_4dof(m_armature,m_body,m_forcegauge,
#                 k_suspension,k_stinger,
#                 c_suspension,c_stinger,
#                 resistance,inductance,force_factor):
#     '''Creates a four degree of freedom electromechanical model of a shaker

#     Parameters
#     ----------
#     m_armature : float
#         Mass of the armaturesistance
#     m_body : float
#         Mass of the body and trunion of the shaker
#     m_forcegauge : float
#         Mass of the force gauge at the tip of the stinger
#     k_suspension : float
#         Stiffness of the spring between the body and armature
#     k_stinger : float
#         Stiffness of the stinger between the armature and force gauge
#     c_suspension : float
#         Damping of the spring between the body and armature
#     c_stinger : float
#         Damping of the stinger between the armature and force gauge
#     resistance : float
#         Coil resistance of the electronics portion of the shaker
#     inductance : float
#         Coil inductance of the electronics portion of the shaker
#     force_factor : float
#         Force factor BL of the magnet and coil

#     Returns
#     -------
#     M_shaker : ndarray
#         The mass matrix of the shaker
#     C_shaker : ndarray
#         The damping matrix of the shaker
#     K_shaker : ndarray
#         The stiffness matrix of the shaker

#     Notes
#     -----
#     The dof order of the responses are:
#     Displacement of Armature,
#     Displacement of Body,
#     Displacement of Force Gauge,
#     Shaker Current.

#     The dof order of the inputs are:
#     Force into Armature
#     Force into Body
#     Force into Force Gauge
#     Shaker Voltage.

#     The force imparted by the shaker can be computed as the stinger stiffness
#     times the difference in displacement of the armature and force gauge plus
#     the stinger damping times the difference in the velocity of the armature
#     and force gauge.
#     '''

#     # Create the matrices
#     M_shaker = np.array([[m_armature,  0,  0,  0],
#                          [ 0, m_body,  0,  0],
#                          [ 0,  0, m_forcegauge,  0],
#                          [ 0,  0,  0,  0]])
#     C_shaker = np.array([[(c_suspension+c_stinger), -c_suspension, -c_stinger, 0],
#                          [     -c_suspension,  c_suspension,    0, 0],
#                          [     -c_stinger,    0,  c_stinger, 0],
#                          [       force_factor,  -force_factor, 0,   inductance]])
#     K_shaker = np.array([[(k_suspension+k_stinger), -k_suspension, -k_stinger, -force_factor],
#                          [     -k_suspension,  k_suspension,    0,  force_factor],
#                          [     -k_stinger,    0,  k_stinger,   0],
#                          [        0,    0,    0,  resistance]])

#     return M_shaker,C_shaker,K_shaker

# test_shaker_dakota = shaker_4dof( m_armature = 0.227, # [kg] ~ armaturesistance mass
#                                   m_body = 24.9, # [kg] ~ body mass
#                                   k_suspension = 2312, # [N/m] ~ suspension stiffness
#                                   c_suspension = 20, # [N/(m/s)] damping ...
#                                   k_stinger = 4e6, # [N/m] stiff stinger spring
#                                   m_forcegauge = 1e-2, # [kg] force gauge mass
#                                   c_stinger = 10, # [N/(m/s)] damping
#                                   resistance = 1.3, # [ohm] ~ coil resistance
#                                   inductance = 100e-6, # [Henry] ~ coil inductance
#                                   force_factor = 30 # [-] ~ Force Factor of magnet & coil
#                                 )


class Shaker4DoF:
    """A class defining a four degree-of-freedom model of a shaker"""

    def __init__(
        self,
        m_armature,
        m_body,
        m_forcegauge,
        k_suspension,
        k_stinger,
        c_suspension,
        c_stinger,
        resistance,
        inductance,
        force_factor,
    ):
        """Creates a four degree of freedom electromechanical model of a shaker

        Parameters
        ----------
        m_armature : float
            Mass of the armature
        m_body : float
            Mass of the body and trunion of the shaker
        m_forcegauge : float
            Mass of the force gauge at the tip of the stinger
        k_suspension : float
            Stiffness of the spring between the body and armature
        k_stinger : float
            Stiffness of the stinger between the armature and force gauge
        c_suspension : float
            Damping of the spring between the body and armature
        c_stinger : float
            Damping of the stinger between the armature and force gauge
        resistance : float
            Coil resistance of the electronics portion of the shaker
        inductance : float
            Coil inductance of the electronics portion of the shaker
        force_factor : float
            Force factor BL of the magnet and coil
        """
        self.m_armature = m_armature
        self.m_body = m_body
        self.m_forcegauge = m_forcegauge
        self.k_suspension = k_suspension
        self.k_stinger = k_stinger
        self.c_suspension = c_suspension
        self.c_stinger = c_stinger
        self.resistance = resistance
        self.inductance = inductance
        self.force_factor = force_factor

    def MCK(self):
        """
        Returns mass, damping, and stiffness matrices for the shakers.

        Returns
        -------
        M : np.ndarray
            The mass matrix of the shaker
        C : np.ndarray
            The damping matrix of the shaker
        K : np.ndarray
            The stiffness matrix of the shaker

        Notes
        -----
        The dof order of the responses are:
        Displacement of Armature,
        Displacement of Body,
        Displacement of Force Gauge,
        Shaker Current.

        The dof order of the inputs are:
        Force into Armature
        Force into Body
        Force into Force Gauge
        Shaker Voltage.

        The force imparted by the shaker can be computed as the stinger stiffness
        times the difference in displacement of the armature and force gauge plus
        the stinger damping times the difference in the velocity of the armature
        and force gauge.

        """
        M = np.array(
            [
                [self.m_armature, 0, 0, 0],
                [0, self.m_body, 0, 0],
                [0, 0, self.m_forcegauge, 0],
                [0, 0, 0, 0],
            ]
        )
        C = np.array(
            [
                [
                    (self.c_suspension + self.c_stinger),
                    -self.c_suspension,
                    -self.c_stinger,
                    0,
                ],
                [-self.c_suspension, self.c_suspension, 0, 0],
                [-self.c_stinger, 0, self.c_stinger, 0],
                [self.force_factor, -self.force_factor, 0, self.inductance],
            ]
        )
        K = np.array(
            [
                [
                    (self.k_suspension + self.k_stinger),
                    -self.k_suspension,
                    -self.k_stinger,
                    -self.force_factor,
                ],
                [-self.k_suspension, self.k_suspension, 0, self.force_factor],
                [-self.k_stinger, 0, self.k_stinger, 0],
                [0, 0, 0, self.resistance],
            ]
        )
        return M, C, K

    def state_space(self):
        """
        Returns the state space formulation of the shaker model of the form

        x_dot = A@x + B@u
        y = C@x + D@u

        Returns
        -------
        A : np.ndarray
            State (system) Matrix.
        B : np.ndarray
            Input Matrix
        C : np.ndarray
            Output Matrix
        D : np.ndarray
            Feedthrough (feedforward) Matrix

        Notes
        -----
        The dof order of the state matrix is
          0. armature displacement
          1. body displacement
          2. forcegauge displacement,
          3. armature velocity
          4. body velocity
          5. forcegauge velocity
          6. current.

        The dof order of the input matrix is
          0. external force on armature
          1. external force on body
          2. external force on forcegauge
          3. shaker voltage

        The dof order for the output matries is
          0. Displacement of armature
          1. Velocity of armature
          2. Acceleration of armature
          3. External force on armature
          4. Displacement of body
          5. Velocity of body
          6. Acceleration of body
          7. External force on body
          8. Displacement of forcegauge
          9. Velocity of forcegauge
          10. Acceleration of forcegauge
          11. External force on forcegauge
          12. Shaker voltage
          13. Shaker current
          14. Current change per time
          15. Force on coil due to electronics
          16. Force in stinger
        """
        A = np.array(
            [
                [0, 0, 0, 1, 0, 0, 0],
                [0, 0, 0, 0, 1, 0, 0],
                [0, 0, 0, 0, 0, 1, 0],
                [
                    (-self.k_suspension - self.k_stinger) / self.m_armature,
                    self.k_suspension / self.m_armature,
                    self.k_stinger / self.m_armature,
                    (-self.c_suspension - self.c_stinger) / self.m_armature,
                    self.c_suspension / self.m_armature,
                    self.c_stinger / self.m_armature,
                    self.force_factor / self.m_armature,
                ],
                [
                    self.k_suspension / self.m_body,
                    -self.k_suspension / self.m_body,
                    0,
                    self.c_suspension / self.m_body,
                    -self.c_suspension / self.m_body,
                    0,
                    -self.force_factor / self.m_body,
                ],
                [
                    self.k_stinger / self.m_forcegauge,
                    0,
                    -self.k_stinger / self.m_forcegauge,
                    self.c_stinger / self.m_forcegauge,
                    0,
                    -self.c_stinger / self.m_forcegauge,
                    0,
                ],
                [
                    0,
                    0,
                    0,
                    -self.force_factor / self.inductance,
                    self.force_factor / self.inductance,
                    0,
                    -self.resistance / self.inductance,
                ],
            ]
        )
        B = np.array(
            [
                [0, 0, 0, 0],
                [0, 0, 0, 0],
                [0, 0, 0, 0],
                [1 / self.m_armature, 0, 0, 0],
                [0, 1 / self.m_body, 0, 0],
                [0, 0, 1 / self.m_forcegauge, 0],
                [0, 0, 0, 1 / self.inductance],
            ]
        )
        C = np.array(
            [
                # States: x1, x2, x3, xd1, xd2, xd3, i
                [1, 0, 0, 0, 0, 0, 0],  # Displacement of mass 1
                [0, 0, 0, 1, 0, 0, 0],  # Velocity of mass 1
                [
                    (-self.k_suspension - self.k_stinger) / self.m_armature,
                    self.k_suspension / self.m_armature,
                    self.k_stinger / self.m_armature,
                    (-self.c_suspension - self.c_stinger) / self.m_armature,
                    self.c_suspension / self.m_armature,
                    self.c_stinger / self.m_armature,
                    self.force_factor / self.m_armature,
                ],  # Acceleration of mass 1
                [0, 0, 0, 0, 0, 0, 0],  # External Force on mass 1
                [0, 1, 0, 0, 0, 0, 0],  # Displacement of mass 2
                [0, 0, 0, 0, 1, 0, 0],  # Velocity of mass 2
                [
                    self.k_suspension / self.m_body,
                    -self.k_suspension / self.m_body,
                    0,
                    self.c_suspension / self.m_body,
                    -self.c_suspension / self.m_body,
                    0,
                    -self.force_factor / self.m_body,
                ],  # Acceleration of mass 2
                [0, 0, 0, 0, 0, 0, 0],  # External Force on mass 2
                [0, 0, 1, 0, 0, 0, 0],  # Displacement of mass 3
                [0, 0, 0, 0, 0, 1, 0],  # Velocity of mass 3
                [
                    self.k_stinger / self.m_forcegauge,
                    0,
                    -self.k_stinger / self.m_forcegauge,
                    self.c_stinger / self.m_forcegauge,
                    0,
                    -self.c_stinger / self.m_forcegauge,
                    0,
                ],  # Acceleration of mass 3
                [0, 0, 0, 0, 0, 0, 0],  # External Force on mass 3
                [0, 0, 0, 0, 0, 0, 0],  # Voltage
                [0, 0, 0, 0, 0, 0, 1],  # Current
                [
                    0,
                    0,
                    0,
                    -self.force_factor / self.inductance,
                    self.force_factor / self.inductance,
                    0,
                    -self.resistance / self.inductance,
                ],  # Current change per time
                [0, 0, 0, 0, 0, 0, self.force_factor],  # Force on coil
                [
                    self.k_stinger,
                    0,
                    -self.k_stinger,
                    self.c_stinger,
                    0,
                    -self.c_stinger,
                    0,
                ],  # Force in stinger
            ]
        )

        D = np.array(
            [
                # Inputs: f_armature, f_body, f_forcegauge, e
                [0, 0, 0, 0],  # Displacement of mass 1
                [0, 0, 0, 0],  # Velocity of mass 1
                [1 / self.m_armature, 0, 0, 0],  # Acceleration of mass 1
                [1, 0, 0, 0],  # External Force on mass 1
                [0, 0, 0, 0],  # Displacement of mass 2
                [0, 0, 0, 0],  # Velocity of mass 2
                [0, 1 / self.m_body, 0, 0],  # Acceleration of mass 2
                [0, 1, 0, 0],  # External Force on mass 2
                [0, 0, 0, 0],  # Displacement of mass 3
                [0, 0, 0, 0],  # Velocity of mass 3
                [0, 0, 1 / self.m_forcegauge, 0],  # Acceleration of mass 3
                [0, 0, 1, 0],  # External Force on mass 3
                [0, 0, 0, 1],  # Voltage
                [0, 0, 0, 0],  # Current
                [0, 0, 0, 1 / self.inductance],  # Current change per time
                [0, 0, 0, 0],  # Force on coil
                [0, 0, 0, 0],  # Force in stinger
            ]
        )
        return A, B, C, D

    def transfer_function(self, frequencies):
        """
        Computes the shaker transfer function matrix

        Returns
        -------
        H : np.ndarray
            A transfer function matrix.

        """
        angular_frequencies = 2 * np.pi * frequencies[:, np.newaxis, np.newaxis]
        M, C, K = self.MCK()
        H = np.linalg.inv(
            -(angular_frequencies**2) * M + 1j * angular_frequencies * C + K
        )
        return H

    def plot_electrical_impedance(
        self, frequencies=np.arange(4000) + 1, test_data=None
    ):
        """
        Plots the electrical impedance voltage/current for the shaker model
        and compares to test data if supplied

        Parameters
        ----------
        frequencies : np.array, optional
            Frequency lines. The default is np.arange(4000).
        test_data : np.ndarray, optional
            Test data defined at frequencies. The default is None.


        """
        fig, ax = plt.subplots(2, 1, sharex=True)
        H = self.transfer_function(frequencies)[..., -1, -1]
        ax[0].plot(frequencies, np.real(1 / H))
        if test_data is not None:
            ax[0].plot(frequencies, np.real(test_data))
        ax[1].plot(frequencies, np.imag(1 / H))
        if test_data is not None:
            ax[1].plot(frequencies, np.real(test_data))

    @classmethod
    def modal_shop_100lbf(cls):
        """
        Returns a shaker model for a Modal Shop Model 2100E11 100lbf modal shaker.

        Returns
        -------
        shaker_model : Shaker4DoF
            A 4 degree of freedom model of the Modal Shop 2100E11 100lbf modal
            shaker.

        Notes
        -----
        The shaker uses the following parameters
         - m_armature = 0.44 kg
         - m_body = 15 kg
         - m_forcegauge = 1e-2 kg
         - k_suspension = 1.1e5 N/m
         - k_stinger = 9.63e6 N/m
         - c_suspension = 9.6 Ns/m
         - c_stinger = 0.42 Ns/m
         - resistance = 4 Ohm
         - inductance = 6e-4 Henry
         - force_factor = 36 (-)

        """
        return cls(
            m_armature=0.44,
            m_body=15,
            m_forcegauge=1e-2,
            k_suspension=1.1e5,
            k_stinger=9.63e6,
            c_suspension=9.6,
            c_stinger=0.42,
            resistance=4,
            inductance=6e-4,
            force_factor=36,
        )


# shaker = Shaker4DoF.modal_shop_100lbf()
# shaker.m_forcegauge = 2.6
# shaker.plot_electrical_impedance()


class MultiShakerSystem:
    """
    Multi-shaker electrodynamic system coupled to a structural table System.

    This class directly assembles a coupled electromechanical system consisting
    of an arbitrary structural/table System and multiple electrodynamic shakers.
    The structural table may be supplied either as a System or as an object with
    a ``system()`` method, such as a ShapeArray.

    The coupled internal coordinate ordering is

        [table internal coordinates,
         armature displacements,
         body displacements,
         shaker currents]

    The physical/output coordinate ordering is

        [table physical coordinates,
         armature displacement coordinates,
         body displacement coordinates,
         current/voltage pseudo-coordinates]

    Parameters
    ----------
    table : System or object with system() method
        Structural table model. If not already a System-like object, it will be
        converted using ``table.system()``.
    shaker_coordinates : CoordinateArray
        Physical table coordinates acted on by the shakers. The length of this
        array determines the number of shakers.
    m_armature : float or ndarray
        Armature mass for each shaker.
    m_body : float or ndarray
        Shaker body mass for each shaker.
    k_suspension : float or ndarray
        Suspension stiffness between armature and shaker body.
    k_interface : float or ndarray
        Mechanical stiffness between each shaker armature and the table at the
        shaker attachment coordinate. This may represent a stinger, pushrod,
        flexure, fixture, or direct armature/table attachment.
    c_suspension : float or ndarray
        Suspension damping between armature and shaker body.
    c_interface : float or ndarray
        Mechanical damping between each shaker armature and the table at the
        shaker attachment coordinate.
    resistance : float or ndarray
        Coil resistance for each shaker.
    inductance : float or ndarray
        Coil inductance for each shaker.
    force_factor : float or ndarray
        Electromechanical force/back-EMF coefficient for each shaker.
    k_support : float or ndarray, optional
        Support stiffness from each shaker body to ground. Default is 0.
    c_support : float or ndarray, optional
        Support damping from each shaker body to ground. Default is 0.
    shaker_node_offset : int, optional
        Base node number for generated shaker output coordinates. If omitted,
        an offset is chosen based on the maximum node number in the table
        coordinates.
    geometry : Geometry, optional
        A geometry of the mechanical structure represented by `table` that can be
        augmented to add shaker degrees of freedom.
    shaker_visualization_scale : float, optional
        A fraction of the size of the mechanical structure's geometry that is
        used to offset the shaker armature and body nodes from its attachment
        point.  By default, a value of 10% of the geometry will be used.
    shaker_node_color : int, optional
        The color assigned to the shaker nodes that are added in the augmented
        geometry
    shaker_traceline_color : int, optional
        The color assigned to the shaker tracelines that are added in the
        augmented geometry.

    Notes
    -----
    The shaker attachment displacement vector is

        u = A q_table

    where A is obtained from

        table.transformation_matrix_at_coordinates(shaker_coordinates)

    so this class can work with modal systems, Craig-Bampton systems, full FEM
    systems, or other System-compatible reduced models.
    """

    def __init__(
        self,
        table,
        shaker_coordinates,
        m_armature,
        m_body,
        k_suspension,
        k_interface,
        c_suspension,
        c_interface,
        resistance,
        inductance,
        force_factor,
        k_support=0.0,
        c_support=0.0,
        shaker_node_offset=None,
        geometry=None,
        shaker_visualization_scale=0.1,
        shaker_node_color=7,
        shaker_traceline_color=7,
    ):

        self.table = self._as_system(table)
        self.shaker_coordinates = np.atleast_1d(shaker_coordinates).flatten()
        self.n_shakers = self.shaker_coordinates.size

        self.m_armature = self._broadcast_parameter(m_armature, "m_armature")
        self.m_body = self._broadcast_parameter(m_body, "m_body")
        self.k_suspension = self._broadcast_parameter(k_suspension, "k_suspension")
        self.k_interface = self._broadcast_parameter(k_interface, "k_interface")
        self.c_suspension = self._broadcast_parameter(c_suspension, "c_suspension")
        self.c_interface = self._broadcast_parameter(c_interface, "c_interface")
        self.resistance = self._broadcast_parameter(resistance, "resistance")
        self.inductance = self._broadcast_parameter(inductance, "inductance")
        self.force_factor = self._broadcast_parameter(force_factor, "force_factor")
        self.k_support = self._broadcast_parameter(k_support, "k_support")
        self.c_support = self._broadcast_parameter(c_support, "c_support")

        self.shaker_node_offset = shaker_node_offset

        self.geometry = geometry
        self.shaker_visualization_scale = shaker_visualization_scale
        self.shaker_node_color = shaker_node_color
        self.shaker_traceline_color = shaker_traceline_color

    @staticmethod
    def _looks_like_system(table):
        """
        Check whether an object looks enough like a SDynPy System for this class.

        This avoids importing System at module import time, which helps avoid
        circular imports because sdynpy_system imports Shaker4DoF from this file.
        """
        required_attributes = (
            "mass",
            "stiffness",
            "damping",
            "transformation",
            "coordinate",
            "transformation_matrix_at_coordinates",
        )
        return all(hasattr(table, attr) for attr in required_attributes)

    @classmethod
    def _as_system(cls, table):
        """
        Convert table input to a System-like object.
        """
        if cls._looks_like_system(table):
            return table

        if hasattr(table, "system"):
            table_system = table.system()
            if cls._looks_like_system(table_system):
                return table_system

        raise TypeError(
            "table must be a System-like object or an object with a system() "
            "method returning a System-like object"
        )

    def _broadcast_parameter(self, value, name):
        """
        Broadcast a scalar parameter to all shakers or validate a vector.
        """
        value = np.asarray(value, dtype=float)

        if value.ndim == 0:
            return np.full(self.n_shakers, value, dtype=float)

        value = value.flatten()
        if value.size != self.n_shakers:
            raise ValueError(
                f"{name} must be scalar or have length equal to the number of "
                f"shakers ({self.n_shakers})"
            )

        return value

    def coupling_matrix(self):
        """
        Return the table-to-shaker attachment transformation matrix.

        Returns
        -------
        A : ndarray
            Matrix such that

                u = A q_table

            where u contains the table displacement along each shaker
            attachment coordinate and q_table are the internal coordinates of
            the supplied table System.
        """
        return self.table.transformation_matrix_at_coordinates(self.shaker_coordinates)

    def _shaker_node_offset(self):
        """
        Determine a node-number offset for generated shaker coordinates.
        """
        if self.shaker_node_offset is not None:
            return int(self.shaker_node_offset)

        node_ids = [np.asarray(self.table.coordinate.node).flatten()]

        if self.geometry is not None and self.geometry.node.size > 0:
            node_ids.append(np.asarray(self.geometry.node.id).flatten())

        node_ids = np.concatenate(node_ids)
        max_node = np.max(node_ids)

        shaker_node_offset = int(10 ** np.ceil(np.log10(max_node)))

        if shaker_node_offset == max_node:
            shaker_node_offset *= 10

        if shaker_node_offset < 100:
            shaker_node_offset = 100

        return shaker_node_offset

    def _geometry_global_to_node_definition_coordinates(
        self, geometry, reference_node, global_coordinates
    ):
        """
        Convert global coordinates to the definition coordinate system of a node.

        Parameters
        ----------
        geometry : Geometry
            Geometry containing the coordinate systems.
        reference_node : NodeArray
            Node whose definition coordinate system should be used.
        global_coordinates : ndarray
            Global coordinates to convert.

        Returns
        -------
        local_coordinates : ndarray
            Coordinates expressed in the reference node's definition coordinate
            system.
        """
        from ..core.sdynpy_geometry import local_coord

        return local_coord(
            geometry.coordinate_system(reference_node.def_cs), global_coordinates
        )

    def _geometry_global_shaker_directions(self, geometry):
        """
        Compute global attachment locations and global unit direction vectors for
        each shaker.

        Returns
        -------
        attachment_nodes : NodeArray
            Geometry nodes corresponding to the shaker attachment coordinates.
        attachment_global_coordinates : ndarray
            Global coordinates of the attachment nodes, shape (n_shakers, 3).
        shaker_global_directions : ndarray
            Global unit vectors in the positive shaker/table coordinate direction,
            shape (n_shakers, 3).
        """
        directions = np.abs(self.shaker_coordinates.direction)

        if np.any((directions < 1) | (directions > 3)):
            raise ValueError(
                "Geometry visualization currently requires translational "
                "shaker attachment coordinates with directions +/-1, +/-2, or +/-3."
            )

        attachment_nodes = geometry.node(self.shaker_coordinates.node)

        attachment_global_coordinates = geometry.global_node_coordinate(
            self.shaker_coordinates.node
        )

        shaker_global_directions = geometry.global_deflection(self.shaker_coordinates)

        direction_norms = np.linalg.norm(
            shaker_global_directions, axis=-1, keepdims=True
        )

        if np.any(direction_norms == 0):
            raise ValueError("One or more shaker direction vectors has zero length.")

        shaker_global_directions = shaker_global_directions / direction_norms

        return (
            attachment_nodes,
            attachment_global_coordinates,
            shaker_global_directions,
        )

    def _geometry_visualization_distance(self, geometry):
        """
        Compute a representative shaker visualization spacing from the geometry.

        The spacing is computed as

            shaker_visualization_scale * bounding_box_diagonal

        using global node coordinates.

        Returns
        -------
        distance : float
            Visualization spacing used between attachment, armature, and body nodes.
        """
        if geometry.node.size == 0:
            return 1.0

        global_coordinates = geometry.global_node_coordinate()

        if global_coordinates.size == 0:
            return 1.0

        bounding_box = np.ptp(global_coordinates, axis=0)
        diagonal = np.linalg.norm(bounding_box)

        if diagonal == 0:
            return 1.0

        return self.shaker_visualization_scale * diagonal

    def augmented_geometry(
        self,
        geometry=None,
        distance=None,
        copy=True,
        node_color=None,
        traceline_color=None,
    ):
        """
        Return a geometry augmented with shaker armature and body nodes.

        Parameters
        ----------
        geometry : Geometry, optional
            Geometry to augment. If omitted, ``self.geometry`` is used.
        distance : float or ndarray, optional
            Visualization spacing between the table attachment node and armature
            node. The body node is placed another distance beyond the armature.
            If omitted, the distance is computed from the geometry bounding-box
            diagonal using ``self.shaker_visualization_scale``.
        copy : bool, optional
            If True, return an augmented copy of the geometry. If False, modify the
            supplied geometry in-place. Default is True.
        node_color : int, optional
            Color index for the added shaker nodes. If omitted,
            ``self.shaker_node_color`` is used.
        traceline_color : int, optional
            Color index for the added shaker tracelines. If omitted,
            ``self.shaker_traceline_color`` is used.

        Returns
        -------
        geometry : Geometry
            Geometry containing the original table plus shaker visualization nodes
            and tracelines.
        """
        if geometry is None:
            geometry = self.geometry

        if geometry is None:
            raise ValueError(
                "No geometry was supplied. Pass geometry to augmented_geometry() "
                "or provide geometry when constructing MultiShakerSystem."
            )

        if copy:
            geometry = geometry.copy()

        if node_color is None:
            node_color = self.shaker_node_color

        if traceline_color is None:
            traceline_color = self.shaker_traceline_color

        armature_coordinates, body_coordinates, _ = self.shaker_output_coordinates()

        (
            attachment_nodes,
            attachment_global_coordinates,
            shaker_global_directions,
        ) = self._geometry_global_shaker_directions(geometry)

        if distance is None:
            distance = self._geometry_visualization_distance(geometry)

        distance = np.asarray(distance, dtype=float)

        if distance.ndim == 0:
            distance = np.full(self.n_shakers, distance, dtype=float)
        else:
            distance = distance.flatten()
            if distance.size != self.n_shakers:
                raise ValueError(
                    "distance must be scalar or have length equal to the number "
                    f"of shakers ({self.n_shakers})"
                )

        new_node_ids = np.concatenate(
            (
                np.asarray(armature_coordinates.node).flatten(),
                np.asarray(body_coordinates.node).flatten(),
            )
        )

        existing_node_ids = set(np.asarray(geometry.node.id).flatten())

        colliding_node_ids = [
            int(node_id)
            for node_id in new_node_ids
            if int(node_id) in existing_node_ids
        ]

        if len(colliding_node_ids) > 0:
            raise ValueError(
                "Generated shaker node ids collide with existing geometry node ids: "
                f"{colliding_node_ids}. Specify a different shaker_node_offset."
            )

        for i in range(self.n_shakers):
            attachment_node = attachment_nodes[i]
            attachment_node_id = int(attachment_node.id)

            armature_node_id = int(armature_coordinates.node[i])
            body_node_id = int(body_coordinates.node[i])

            shaker_direction = shaker_global_directions[i]
            this_distance = distance[i]

            armature_global_coordinate = (
                attachment_global_coordinates[i] - this_distance * shaker_direction
            )

            body_global_coordinate = (
                attachment_global_coordinates[i]
                - 2.0 * this_distance * shaker_direction
            )

            armature_local_coordinate = (
                self._geometry_global_to_node_definition_coordinates(
                    geometry, attachment_node, armature_global_coordinate
                )
            )

            body_local_coordinate = (
                self._geometry_global_to_node_definition_coordinates(
                    geometry, attachment_node, body_global_coordinate
                )
            )

            geometry.add_node(
                armature_local_coordinate,
                id=armature_node_id,
                color=node_color,
                def_cs=int(attachment_node.def_cs),
                disp_cs=int(attachment_node.disp_cs),
            )

            geometry.add_node(
                body_local_coordinate,
                id=body_node_id,
                color=node_color,
                def_cs=int(attachment_node.def_cs),
                disp_cs=int(attachment_node.disp_cs),
            )

            geometry.add_traceline(
                [attachment_node_id, armature_node_id, body_node_id],
                description="Shaker {:}".format(i + 1),
                color=traceline_color,
            )

        return geometry

    def shaker_output_coordinates(self):
        """
        Create physical/output coordinates for the shaker armatures, bodies,
        and currents.

        Returns
        -------
        armature_coordinates : CoordinateArray
            Coordinates for armature displacement outputs.
        body_coordinates : CoordinateArray
            Coordinates for shaker body displacement outputs.
        current_coordinates : CoordinateArray
            Pseudo-coordinates for current outputs / voltage inputs.
        """
        from ..core.sdynpy_coordinate import coordinate_array

        node_offset = self._shaker_node_offset()
        shaker_index = np.arange(self.n_shakers)

        armature_nodes = node_offset + shaker_index * 10 + 1
        body_nodes = node_offset + shaker_index * 10 + 2
        current_nodes = node_offset + shaker_index * 10 + 3

        # The armature/body displacement coordinates use the same signed
        # direction convention as the table attachment coordinate.  This makes
        # positive armature/body displacement consistent with positive table
        # displacement along the shaker axis.
        shaker_directions = self.shaker_coordinates.direction

        armature_coordinates = coordinate_array(armature_nodes, shaker_directions)
        body_coordinates = coordinate_array(body_nodes, shaker_directions)

        # Direction 0 follows the existing Shaker4DoF convention for
        # current/voltage pseudo-coordinates.
        current_coordinates = coordinate_array(
            current_nodes, np.zeros(self.n_shakers, dtype=int)
        )

        return armature_coordinates, body_coordinates, current_coordinates

    def MCK(self):
        """
        Assemble coupled mass, damping, and stiffness/electromechanical matrices.

        Returns
        -------
        M : ndarray
            Coupled mass matrix.
        C : ndarray
            Coupled damping/first-order electrical matrix.
        K : ndarray
            Coupled stiffness/electromechanical matrix.

        Notes
        -----
        The internal coordinate order is

            [q_table, x_armature, x_body, i_current].
        """
        A = self.coupling_matrix()

        n_table = self.table.mass.shape[0]
        n_shakers = self.n_shakers
        n_total = n_table + 3 * n_shakers

        table_slice = slice(0, n_table)
        armature_slice = slice(n_table, n_table + n_shakers)
        body_slice = slice(n_table + n_shakers, n_table + 2 * n_shakers)
        current_slice = slice(n_table + 2 * n_shakers, n_total)

        M = np.zeros((n_total, n_total))
        C = np.zeros((n_total, n_total))
        K = np.zeros((n_total, n_total))

        M_table = self.table.mass
        C_table = self.table.damping
        K_table = self.table.stiffness

        M_a = np.diag(self.m_armature)
        M_b = np.diag(self.m_body)

        C_ab = np.diag(self.c_suspension)
        C_at = np.diag(self.c_interface)
        C_g = np.diag(self.c_support)

        K_ab = np.diag(self.k_suspension)
        K_at = np.diag(self.k_interface)
        K_g = np.diag(self.k_support)

        Beta = np.diag(self.force_factor)
        L_e = np.diag(self.inductance)
        R_e = np.diag(self.resistance)

        # Mass matrix
        M[table_slice, table_slice] = M_table
        M[armature_slice, armature_slice] = M_a
        M[body_slice, body_slice] = M_b
        # Current/electrical rows have zero second-order mass.

        # Damping / first-order electrical matrix
        C[table_slice, table_slice] = C_table + A.T @ C_at @ A
        C[table_slice, armature_slice] = -A.T @ C_at

        C[armature_slice, table_slice] = -C_at @ A
        C[armature_slice, armature_slice] = C_ab + C_at
        C[armature_slice, body_slice] = -C_ab

        C[body_slice, armature_slice] = -C_ab
        C[body_slice, body_slice] = C_ab + C_g

        C[current_slice, armature_slice] = Beta
        C[current_slice, body_slice] = -Beta
        C[current_slice, current_slice] = L_e

        # Stiffness / electromechanical matrix
        K[table_slice, table_slice] = K_table + A.T @ K_at @ A
        K[table_slice, armature_slice] = -A.T @ K_at

        K[armature_slice, table_slice] = -K_at @ A
        K[armature_slice, armature_slice] = K_ab + K_at
        K[armature_slice, body_slice] = -K_ab
        K[armature_slice, current_slice] = -Beta

        K[body_slice, armature_slice] = -K_ab
        K[body_slice, body_slice] = K_ab + K_g
        K[body_slice, current_slice] = Beta

        K[current_slice, current_slice] = R_e

        return M, C, K

    def output_transformation_and_coordinates(self):
        """
        Assemble the output transformation and physical coordinates.

        Returns
        -------
        coordinates : CoordinateArray
            Physical/output coordinates for the coupled system.
        transformation : ndarray
            Transformation from coupled internal coordinates to physical/output
            coordinates.
        """
        armature_coordinates, body_coordinates, current_coordinates = (
            self.shaker_output_coordinates()
        )

        n_table_internal = self.table.mass.shape[0]
        n_table_output = self.table.coordinate.size
        n_shakers = self.n_shakers
        n_total_internal = n_table_internal + 3 * n_shakers

        transformation = np.zeros((n_table_output + 3 * n_shakers, n_total_internal))

        # Table physical outputs
        transformation[:n_table_output, :n_table_internal] = self.table.transformation

        # Armature displacement outputs
        row_start = n_table_output
        row_end = row_start + n_shakers
        col_start = n_table_internal
        col_end = col_start + n_shakers
        transformation[row_start:row_end, col_start:col_end] = np.eye(n_shakers)

        # Body displacement outputs
        row_start = row_end
        row_end = row_start + n_shakers
        col_start = col_end
        col_end = col_start + n_shakers
        transformation[row_start:row_end, col_start:col_end] = np.eye(n_shakers)

        # Current outputs
        row_start = row_end
        row_end = row_start + n_shakers
        col_start = col_end
        col_end = col_start + n_shakers
        transformation[row_start:row_end, col_start:col_end] = np.eye(n_shakers)

        coordinates = np.concatenate(
            (
                self.table.coordinate,
                armature_coordinates,
                body_coordinates,
                current_coordinates,
            )
        )

        return coordinates, transformation

    def system(self):
        """
        Return the coupled SDynPy System object.

        Returns
        -------
        system : System
            Coupled table/multi-shaker System.
        """
        from ..core.sdynpy_system import System

        M, C, K = self.MCK()
        coordinates, transformation = self.output_transformation_and_coordinates()

        # System constructor order is coordinate, mass, stiffness, damping.
        # enforce_symmetry=False is required because the electromechanical
        # coupling terms make the assembled K/C matrices nonsymmetric.
        return System(
            coordinates, M, K, C, transformation=transformation, enforce_symmetry=False
        )
