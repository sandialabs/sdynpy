"""amip - Algorithm of Mode Isolation (AMI) for experimental modal analysis.

Python port of the MATLAB AMIOBJ package by M.S. Allen.  See PLAN.md.
"""

from .settings import AMISettings, amig_def_opts
from .utils import (mimo2simo_rs, simo2mimo_rs, hdm, comp_frf, mfrfcond,
                    sum_modes)
from .models import ss_model, csd_model
from .findpeak import ami_findpeak
from .fitting import (rfpm, rfpm_real, cf_msa, ssi_fd_amig,
                      rfp_extract_residues, ami_resreduce)
from .residuals import find_ur_ami
from .ui import AMIUI, ScriptedUI, AMIAbort
from .ami import AMIOBJ, amio
from .io import load_uff, save_mat, load_mat, ami_restart

__version__ = '0.1.0'
