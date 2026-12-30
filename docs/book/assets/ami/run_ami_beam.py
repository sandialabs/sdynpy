# -*- coding: utf-8 -*-
"""Experimental modal analysis with AMI: load FRFs, run AMI, plot the modes of a simple beam.

This is the script version of Part 1 of the SDynPy example "Experimental Modal
Analysis with AMI".  Put it in a folder with the example data file:

    ffbeam_20input_MIMO.npz         free-free beam FRFs, 20 responses x 2 inputs

The beam has two rows of 10 accelerometers in the Z direction: points 1-10 run
along one edge and points 11-20 run back along the other edge, so point 11 is
opposite point 10.  The beam was excited at points 10 and 11.

By default the script repeats the AMI session in the example without opening
the AMI window, using a ScriptedUI that gives the same answers to AMI's
questions as a user would.  Set USE_GUI = True to identify the modes yourself
in the AMI window instead.  The script then waits while the AMI window is open,
whether it is run from a terminal, the VS Code Interactive Window, Spyder or
Jupyter; choose AMI-Menu > Finished (or close the window) to continue to the
results and plots.

M.S. Allen and R.J. Kuether, December 2011 (MATLAB); Python and SDynPy, 2026.
"""
# %% Imports
import os

import sdynpy as sdpy
import numpy as np
import matplotlib.pyplot as plt
from sdynpy.modal.ami import ScriptedUI

USE_GUI = False  # True: open the AMI window; False: repeat the example's session

try:
    HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:  # run as a cell (VS Code Interactive Window, Jupyter): no __file__
    HERE = os.getcwd()

# %% Load FRF Data
frfs_beam = sdpy.data.load(os.path.join(HERE, 'ffbeam_20input_MIMO.npz'))
print(f'Loaded {frfs_beam.size} FRFs, {frfs_beam.num_elements} frequency lines, '
      f'{frfs_beam.abscissa.min():.0f} to {frfs_beam.abscissa.max():.0f} Hz')

# %% Detect close modes with the CMIF
# Two singular values with peaks at the same frequency show a pair of close modes.
ax = frfs_beam.compute_cmif().plot()
ax.set_yscale('log')
ax.set_xlabel('Frequency (Hz)')
ax.set_ylabel('CMIF')

# %% AMI settings
settings = sdpy.AMISettings(DVA='A',          # the data are acceleration/force FRFs
                            FRF_RF=10,        # minimal reduction factor, used to prompt a higher order fit
                            AutoSubLevel=0.5) # subtract automatically until the peak is half its height

# %% Run AMI
if USE_GUI:
    # block=True: wait here until AMI-Menu > Finished is chosen or the window is
    # closed.  (Without it, AMI_GUI returns immediately in IPython and the
    # window stays open while you keep working at the prompt.)
    ami_beam = sdpy.AMI_GUI(frfs_beam, settings, block=True)
    if ami_beam.n_modes == 0:
        raise SystemExit('No modes were identified in the AMI window.')
else:
    answers = (
        ['No', 'Quit']                                 # Autosub: stop at the close modes near 385 Hz
        + [(370, 390), 'Yes', '2', 'Yes', 'No']        # Manual Sub: two-mode fit from 370 to 390 Hz
        + ['No', 'Yes', 'Yes'] * 5 + ['No', 'Quit']    # Autosub: accept modes until 1135 Hz comes up again
        + ['10']                                       # Eliminate Modes: remove mode 10 (1135 Hz)
        + [(1115, 1155), 'Yes', '2', 'Yes', 'No'])     # Manual Sub: two-mode fit from 1115 to 1155 Hz

    ami_beam = sdpy.AMI(frfs_beam, settings, ui=ScriptedUI(answers))
    ami_beam.ami_autosub('auto')   # Autosub
    ami_beam.ami_autosub('man')    # Manual Sub
    ami_beam.ami_autosub('auto')   # Autosub
    ami_beam.ami_isolate()         # Isolate
    ami_beam.ami_elimmodes()       # Eliminate Modes (isolates again)
    ami_beam.ami_autosub('man')    # Manual Sub
    ami_beam.ami_isolate()         # Isolate

# %% Results: natural frequencies and damping ratios
shapes_beam = ami_beam.shapes()  # real, unit-normalized shapes
shapes_beam = shapes_beam[np.argsort(shapes_beam.frequency)]
print(' Mode    Freq (Hz)   Damping (%)')
for k, shape in enumerate(shapes_beam):
    print(f'{k + 1:5d} {shape.frequency:12.2f} {100 * shape.damping:13.3f}')

# %% Mode shapes along the beam
# Points 1-10 run along one edge; points 11-20 run back along the other edge,
# so point 11 is opposite point 10 and point 20 is opposite point 1.
# Bending modes: the two edges move together.  Torsion modes: they move opposite.
rows = [sdpy.coordinate_array(np.arange(1, 11), 'Z+'),
        sdpy.coordinate_array(np.arange(20, 10, -1), 'Z+')]
ncols = 4
nrows = int(np.ceil(shapes_beam.size / ncols))
fig, axes = plt.subplots(nrows, ncols, sharex=True, sharey=True, squeeze=False,
                         figsize=(10, 2 * nrows))
for ax, shape in zip(axes.flat, shapes_beam):
    ax.plot(np.arange(1, 11), shape[rows[0]], 'o-', markersize=4, label='Points 1-10')
    ax.plot(np.arange(1, 11), shape[rows[1]], 'o--', markersize=4, markerfacecolor='none',
            label='Points 20-11')
    ax.set_title(f'{shape.frequency:.1f} Hz', fontsize='medium')
    ax.grid(True)
for ax in axes.flat[shapes_beam.size:]:
    ax.set_visible(False)
axes[0, 0].legend(fontsize='small')
fig.supxlabel('Point along the beam')
fig.tight_layout()

# %% Compare the AMI fit with the measured FRFs at the drive points
frfs_fit = ami_beam.resynthesize()
measured = frfs_beam.reshape_to_matrix()
fig, axes = plt.subplots(2, 1, sharex=True, figsize=(8, 6))
for ax, (i, j) in zip(axes, [(9, 0), (10, 1)]):  # 10Z+/10Z+ and 11Z+/11Z+
    ax.semilogy(measured[i, j].abscissa, np.abs(measured[i, j].ordinate), label='Measured')
    ax.semilogy(frfs_fit[i, j].abscissa, np.abs(frfs_fit[i, j].ordinate), '--', label='AMI fit')
    ax.set_title(f'Drive point {measured[i, j].coordinate[0].string_array()}')
    ax.set_ylabel('Accelerance')
    ax.set_ylim(0.1, 2e3)
axes[0].legend()
axes[-1].set_xlabel('Frequency (Hz)')
fig.tight_layout()

# %% Save the results
# shapes_beam.save('shapes_beam.npy')   # the shapes, for use elsewhere in SDynPy
# ami_beam.save('ami_beam.pkl')         # the whole AMI session, to reload with sdpy.AMI.load

plt.show()
