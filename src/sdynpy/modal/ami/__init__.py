"""The Algorithm of Mode Isolation (AMI) for experimental modal analysis.

This subpackage holds the AMI algorithm, which works on numpy arrays:
FRFs ``H`` of shape (Nf, No, Ni) and frequencies ``ws`` in rad/s.  Most users
should use :py:class:`sdynpy.modal.sdynpy_ami.AMI` (``sdpy.AMI``), which takes
a :py:class:`TransferFunctionArray<sdynpy.core.sdynpy_data.TransferFunctionArray>`
and returns SDynPy objects.

AMI was introduced by Drexel and Ginsberg and extended to global, multi-input
identification by Allen and Ginsberg.  This is a Python port of M.S. Allen's
MATLAB implementation (AMIOBJ).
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

from .settings import AMISettings, amig_def_opts
from .utils import (mimo2simo_rs, simo2mimo_rs, hdm, comp_frf, mfrfcond,
                    sum_modes, lms_sum_frfs, cmif)
from .models import ss_model, csd_model
from .findpeak import ami_findpeak
from .fitting import (rfpm, rfpm_real, cf_msa, ssi_fd_amig,
                      rfp_extract_residues, ami_resreduce)
from .residuals import find_ur_ami
from .ui import AMIUI, ScriptedUI, AMIAbort
from .ami import AMIOBJ, amio
from .io import save_mat, load_mat, ami_restart
