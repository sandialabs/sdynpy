"""AMI settings (Python version of AMIG_def_opts.m and the checks in amio.m)."""

import warnings
from dataclasses import dataclass, field, asdict, fields
from typing import Optional, Sequence

import numpy as np


@dataclass
class AMISettings:
    """Options for AMI.  ``AMISettings()`` gives the defaults of AMIG_def_opts.m.

    Individual options can be modified as attributes, e.g.
    ``S = AMISettings(); S.FRF_RF = 10``, or passed as keywords,
    ``AMISettings(FRF_RF=10, DVA='A')``.

    Data description
    ----------------
    DVA : {'D', 'V', 'A'}
        Displacement/Force, Velocity/Force or Acceleration/Force data.
    OMA : bool
        False: FRF data (EMA).  True: data are output spectra for operational
        modal analysis.

    Critical & semi-critical options
    --------------------------------
    NumPoints : float
        Points on each side of max(abs(H)) to use for fits during subtraction.
        If < 1 it is a level: all points with abs(H) > level*max(abs(H)).
    NumPointsIsol : float
        As NumPoints, for the isolation stage (BandMode='auto' only).
    IsolIter : int
        Maximum number of iterations in the Mode Isolation & Refinement stage.
    NoisePoints : int
        Approximate noise width in the FRFs.  When finding the points around a
        peak, AMI steps down until this many points beyond the peak are also
        below the given level.
    FRF_RF : float
        Minimum acceptable reduction factor; AMI prompts for a higher order
        fit if this is not achieved during subtraction.
    FRF_RF_full : float
        Minimum acceptable reduction factor for the full rank residue model.
    MaxFitStepIter : int
        Maximum iterations of the Sanathanan-Koerner reweighting (cf_msa).
    NumeratorTerms : int
        Extra numerator terms in least squares fits.
    SDOFAlg : {0, 1, 2}
        0 - rfpm (total least squares RFP, allows numerator terms),
        1 - cf_msa (faster, no numerator terms), 2 - rfpm_real (real modes).
    BandMode : {'fixed', 'auto'}
        'fixed' uses the bands from the subtraction stage during isolation;
        'auto' re-identifies the peak data with NumPointsIsol in each fit.
    Smin : float
        Relative singular value S(j)/S(1) above which other modes might be
        present in the data.
    AutoMode : {'manual', 'auto'}
        Manual or automatic termination of the subtraction stage.
    Zeroing : {'off', 'fb', 'xfb'}
        Zero the fit band ('fb') or an extended band ('xfb') of each mode
        during subtraction.
    LM : {'on', 'off'}
        Large model mode: 'on' does not store the FRF model of each mode.
    ResReduce : {'R1', 'raw', 'phi'}
        Reduce residues to rank 1, keep raw residues, or enforce reciprocity
        ('phi' requires Ps).
    Ts : float or None
        Sample increment.  None fits a continuous-time model H(w); otherwise a
        discrete-time model H(z), z = exp(i*w*Ts), is fit.
    LRUR : {'off', 'on'}
        Fit lower and upper residuals.
    LRUR_dfrac : float
        Fraction of the data to treat as outliers in the LRUR fit.
    OMARealRes : bool
        Force real residues for OMA.
    Ps : sequence of int or None
        Drive point (output) indices, 0-based, needed for ResReduce='phi'.

    Interaction & display
    ---------------------
    FreqScale : float
        Frequency axis scale: 1 -> rad/s, 2*pi -> Hz.
    FigDisp : int
        1 = all figures, 2 = convergence figure only, other = off.
    ShowIsolSteps : {'y', 'n'}
        Display each isolation step interactively.
    Refs : sequence of int
        Reference FRF indices for monitoring.
    AutoSubLevel : float
        Subtraction continues automatically until
        max(abs(H_current)) < AutoSubLevel*max(abs(H_original)).
    MaxModes : int
        Maximum number of modes to identify during subtraction.
    SubDataFile, SaveSub, SaveSubName :
        Options for saving subtraction data.
    """

    # Data description
    DVA: str = 'A'
    OMA: bool = False
    # Critical & semi-critical
    NumPoints: float = 0.707
    NumPointsIsol: float = 0.707
    IsolIter: int = 50
    NoisePoints: int = 0
    FRF_RF: float = 3.0
    FRF_RF_full: float = 1.0
    MaxFitStepIter: int = 1
    NumeratorTerms: int = 0
    SDOFAlg: int = 0
    BandMode: str = 'fixed'
    Smin: float = 0.25
    AutoMode: str = 'manual'
    Zeroing: str = 'off'
    LM: str = 'on'
    ResReduce: str = 'R1'
    Ts: Optional[float] = None
    LRUR: str = 'off'
    LRUR_dfrac: float = 0.25
    OMARealRes: bool = False
    Ps: Optional[Sequence[int]] = None
    # Interaction & display
    FreqScale: float = 2 * np.pi
    FigDisp: int = 1
    ShowIsolSteps: str = 'n'
    Refs: Sequence[int] = field(default_factory=lambda: [1, 1])
    AutoSubLevel: float = 0.2
    MaxModes: int = 30
    SubDataFile: Optional[str] = None
    SaveSub: str = 'n'
    SaveSubName: Optional[str] = None
    # Derived (set by validate)
    flabel: str = field(default='Hz', repr=False)
    fl2: str = field(default='f', repr=False)

    def validate(self):
        """Check and normalize the settings (the checks done in amio.m)."""
        self.DVA = self.DVA.upper()
        if self.DVA not in ('D', 'V', 'A'):
            raise ValueError(f"DVA string not recognized, valid values are 'D', 'V', 'A': {self.DVA}")

        if self.FreqScale == 1:
            self.flabel, self.fl2 = 'rad/s', 'w'
        elif self.FreqScale == 2 * np.pi:
            self.flabel, self.fl2 = 'Hz', 'f'
        else:
            self.flabel, self.fl2 = '?', '?'

        if self.Ts is not None and self.SDOFAlg != 0:
            raise ValueError('Must Use SDOFAlg = 0 with Discrete Time Data')
        if self.SDOFAlg == 1 and self.NumeratorTerms != 0:
            warnings.warn('cf_msa algorithm does not allow extra numerator terms, '
                          'overriding request and using zero')
            self.NumeratorTerms = 0
        if self.SDOFAlg in (1, 2) and self.OMA:
            raise ValueError('OMA only works with the rfpm algorithm, set SDOFAlg=0.')

        self.Zeroing = self.Zeroing.lower()
        if self.Zeroing not in ('off', 'fb', 'xfb'):
            warnings.warn(f'Unrecognized zeroing option: Zeroing = {self.Zeroing}')

        if self.ResReduce.lower() == 'phi' and self.Ps is None:
            raise ValueError("Must Supply Drive Point Indices 'Ps' for mode vector 'phi' output")
        if self.SDOFAlg == 2:
            warnings.warn('THIS HAS NOT BEEN OPTIMIZED!!! - See notes on complex modes to real.')
        return self

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        """Create settings from a dict (e.g. a MATLAB AMISET struct), ignoring unknown keys."""
        defaults = cls()
        kw = {}
        for f in fields(cls):
            if f.name not in d:
                continue
            v = d[f.name]
            ref = getattr(defaults, f.name)
            # MATLAB stores all numbers as doubles; restore the Python types
            if isinstance(ref, bool):
                v = bool(v)
            elif isinstance(ref, int) and v is not None:
                v = int(round(float(v)))
            elif isinstance(ref, float) and v is not None:
                v = float(v)
            kw[f.name] = v
        return cls(**kw)


def amig_def_opts():
    """Return the default AMI settings (equivalent of AMIG_def_opts.m)."""
    return AMISettings()
