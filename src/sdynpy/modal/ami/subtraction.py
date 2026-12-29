"""Mode identification & subtraction stage (ami_autosub.m, ami_subsdof.m,
ami_addmodes.m, ami_zero_frf.m)."""

import copy

import numpy as np

from .utils import comp_frf, hdm, sum_modes, matlab_round
from .findpeak import ami_findpeak
from .fitting import rfpm, rfpm_real, cf_msa, ssi_fd_amig, ami_resreduce
from .ui import AMIAbort, parse_numbers


def _set_rows(arr, start, vals):
    """arr[start:start+len(vals)] = vals, growing arr (with zeros) as MATLAB does."""
    vals = np.asarray(vals)
    stop = start + vals.shape[0]
    if arr is None or len(arr) == 0:
        arr = np.zeros((0,) + vals.shape[1:], dtype=vals.dtype)
    if stop > arr.shape[0]:
        pad = np.zeros((stop - arr.shape[0],) + arr.shape[1:],
                       dtype=np.result_type(arr, vals))
        arr = np.concatenate([arr.astype(pad.dtype), pad])
    elif np.result_type(arr, vals) != arr.dtype:
        arr = arr.astype(np.result_type(arr, vals))
    arr[start:stop] = vals
    return arr


def _yes(ans):
    return 'y' if ans.lower().startswith('y') else 'n'


class SubtractionMixin:
    """Subtraction stage methods of AMIOBJ."""

    # ------------------------------------------------------------ helpers
    def _peak_data(self, lb, ub, X=None, ws_full=None):
        """Peak data X[lb:ub+1] and frequencies; z/i (and H/z) for discrete time."""
        X = self.D.X if X is None else X
        Hpeak = X[lb:ub + 1]
        if self.S.Ts is not None:
            zs = self.D.zs if ws_full is None else ws_full
            wpeak = zs[lb:ub + 1]
            Hpeak = hdm(Hpeak, (1j * wpeak) ** -1)  # fit a 1/(z - lambda) model
        else:
            ws = self.D.ws if ws_full is None else ws_full
            wpeak = ws[lb:ub + 1]
        return Hpeak, wpeak

    def _to_continuous(self, mode_params):
        """Convert z-domain eigenvalues returned by the fitters to continuous time."""
        if self.S.Ts is None:
            return mode_params
        lamc = np.log(mode_params[:, 2]) / self.S.Ts
        return np.column_stack([np.abs(lamc), -lamc.real / np.abs(lamc), lamc]).astype(complex)

    def _sdof_fit(self, Hpeak, wpeak):
        """Single mode fit with the algorithm selected by S.SDOFAlg.

        Returns mode_params (continuous time), A_fit_Rf, B_fit_Rf (OMA) or None."""
        S = self.S
        B = None
        if S.SDOFAlg == 1:
            mp, A = cf_msa(Hpeak, wpeak, S.DVA, S.Ts, S.MaxFitStepIter)
        elif S.SDOFAlg == 0:
            mp, A, B = rfpm(Hpeak, wpeak, 1, S.DVA, S.NumeratorTerms, S.OMA,
                            S.OMARealRes, S.Ts)
        elif S.SDOFAlg == 2:
            mp, A = rfpm_real(Hpeak, wpeak, 1, S.DVA, S.Ts)
        else:
            raise ValueError(f'Unknown SDOFAlg {S.SDOFAlg}')
        return self._to_continuous(mp), A, B

    def _red_factor(self, lbub, X_fit):
        """Reduction of the composite near a fit band: max(Xc)/max(comp(X - fit))."""
        lb, ub = lbub
        db = int(matlab_round((ub - lb) / 2))
        lb, ub = max(lb - db, 0), min(ub + db, len(self.D.Xc) - 1)
        sl = slice(lb, ub + 1)
        return self.D.Xc[sl].max() / comp_frf(np.abs(self.D.X[sl] - sum_modes(X_fit)[sl])).max()

    def _rf_message(self, name, redfact):
        D, M = self.D, self.M
        return (f'RFtotal = {D.Xc.max() / D.Hc.max():.5g}, {name} = {redfact:.5g} '
                f'RF_SDOF_full = {M.SDOFSub.frf_rf_full:.5g}')

    def _mode_line(self, num, mp):
        S = self.S
        return (f'{num:g} \t {mp[0].real / S.FreqScale:8.5g} \t {mp[1].real:8.5g} \t '
                f'{mp[2].real:8.5g} + i*{mp[2].imag:8.5g} ')

    # ------------------------------------------------------- main stage
    def ami_autosub(self, mode='auto'):
        """Mode identification & subtraction stage (GUI buttons Autosub,
        Manual Sub, In Band Sub).

        Parameters
        ----------
        mode : {'auto', 'man', 'inband'}
            'auto' always fits the highest peak; 'man' prompts the user to pick
            the band around each peak; 'inband' looks for peaks only within a
            frequency range given by the user.
        """
        D, M, S, ui = self.D, self.M, self.S, self.ui

        # Working data for subtraction
        if self.n_modes == 0:
            D.X = D.H.copy()
        elif S.LM == 'off' and 'X_model' in M:
            D.X = D.H - sum_modes(M.X_model)
        else:
            D.X = D.H - self.model()
        D.Xc = comp_frf(D.X)

        ui.status('Mode Identification & Subtraction Stage')

        M.CurrSub.InBand = None
        if mode == 'inband':
            txt = ui.get_text('Input the frequency range (ex. 600,675) you would like to '
                              'search for modes in.')
            f = parse_numbers(txt)
            if len(f) < 2:
                ui.status('Invalid frequency range.  Click "In Band Sub" to try again.')
                return
            idx = np.nonzero((D.wsplot >= min(f[:2])) & (D.wsplot <= max(f[:2])))[0]
            if len(idx) < 3:
                ui.status('Too few frequency lines in that range.  Click "In Band Sub" to try again.')
                return
            M.CurrSub.InBand = idx

        cont_sub = 'y'
        M.zero_pts = []
        n_sub_figs = 1
        while cont_sub == 'y':
            M.CurrSub.NumPoints = S.NumPoints
            self.ami_subsdof(mode)
            sd = M.SDOFSub
            keep_mode = 'n'

            if S.FigDisp == 1:
                self.V.title_str = (f'Semi-Auto Subtraction Mode # {M.CurrSub.curr_mode}, '
                                    f'Freq. = {sd.mode_params[0, 0].real / S.FreqScale:.4g} '
                                    f'{S.flabel},  ζ = {sd.mode_params[0, 1].real:.3g}')
                ui.plot_main('SDOFSub', sd.fit_band, 'sub')
                ui.process_events()
                if S.SaveSub == 'y' and S.SaveSubName:
                    self._save_sub(n_sub_figs)
                    n_sub_figs += 1

            # Prompt the user once the automatic criteria are met
            if (D.Xc.max() < S.AutoSubLevel * D.Hc.max() or sd.unreas_flag
                    or sd.SR[1] > S.Smin or sd.frf_redfact < S.FRF_RF):
                ui.log('')
                ui.log('Good Modes So Far:')
                ui.log(f'Mode: \t {S.fl2}n = \t zeta = \t lambda = ')
                for ii in range(M.CurrSub.curr_mode - 1):
                    ui.log(self._mode_line(ii + 1, M.mode_store[ii]))
                ui.log('Current Mode:')
                ui.log(self._mode_line(M.CurrSub.curr_mode, sd.mode_params[0]))
                if sd.unreas_flag:
                    ui.log(sd.fit_warnings)

                if (sd.frf_redfact < S.FRF_RF or sd.SR[1] > S.Smin) and not S.OMA:
                    # Hybrid SDOF/MDOF: offer a higher order fit (disabled for OMA)
                    ui.status('Current mode has not reduced the FRF Substantially, '
                              'or a second singular value may be significant.')
                    ui.log('     ' + self._rf_message('RF_SDOF', sd.frf_redfact))
                    ui.log('     Singular Value Ratios Sj/S1')
                    ui.log('     ' + '  '.join(f'{v:.4g}' for v in sd.SR))
                    if S.AutoMode == 'manual':
                        try_higher_order = _yes(ui.ask('Do you want to try a higher order fit?',
                                                       ['Yes', 'No']))
                    else:
                        try_higher_order = 'y'

                    if try_higher_order == 'y':
                        cont_sub = self._try_mdof()
                    else:
                        ui.log(self._rf_message('RF_SDOF', sd.frf_redfact))
                        keep_mode, cont_sub = self._ask_keep(default_keep='n')
                else:
                    # SDOF reduction is satisfactory - prompt to keep the mode
                    ui.log(self._rf_message('RF_SDOF', sd.frf_redfact))
                    ui.log('Singular Value Ratios Sj/S1')
                    ui.log('  ' + '  '.join(f'{v:.4g}' for v in sd.SR))
                    keep_mode, cont_sub = self._ask_keep(
                        default_keep='n' if sd.unreas_flag else 'y')
            else:
                keep_mode = 'y'  # always accept modes until the reduction criteria are met

            if keep_mode == 'y':
                if self.ami_addmodes('SDOF'):
                    ui.log('Maximum Number of Modes Found')
                    cont_sub = 'n'
            elif keep_mode == 'z':
                ui.status('User Requests to Zero data')
                self.ami_zero_frf(D.wsplot[list(sd.lbub)])

        M.remove('SDOFSub', 'MDOFSub')
        if mode == 'man':
            ui.status('AMI Manual Subtraction Finished! You should now refine the Modal '
                      'Parameters by Isolating.')
        else:
            ui.status('AMI Automatic Subtraction Finished! You should now refine the Modal '
                      'Parameters by Isolating')

    def _ask_keep(self, default_keep):
        """'Keep the last mode?' Yes/Zero/Quit, then 'Continue Subtraction?'.

        Returns (keep_mode, cont_sub)."""
        S, ui, sd = self.S, self.ui, self.M.SDOFSub
        if S.AutoMode == 'manual':
            ans = ui.ask('Keep the last mode?', ['Yes', 'Zero', 'Quit'])
            keep_mode = {'Yes': 'y', 'Zero': 'z', 'Quit': 'n'}[ans]
        else:
            keep_mode = default_keep
        if keep_mode == 'z':
            return keep_mode, 'y'
        if keep_mode == 'n':  # "Quit"
            return keep_mode, 'n'
        if S.AutoMode == 'manual':
            cont_sub = _yes(ui.ask('Continue Subtraction?', ['Yes', 'No']))
        else:
            cont_sub = 'n' if sd.unreas_flag else 'y'
        return keep_mode, cont_sub

    def _try_mdof(self):
        """Higher order (MDOF) fit over the SDOF band.  Returns cont_sub."""
        D, M, S, ui = self.D, self.M, self.S, self.ui
        sd = M.SDOFSub
        if S.AutoMode == 'manual':
            txt = ui.get_text('Order to try (2 or 3 typical)?', '2')
            vals = parse_numbers(txt)
            N_dof = int(matlab_round(vals[0])) if vals else 0
            if N_dof <= 0:
                ui.status('Invalid Entry, Type a Number.  Hit "AutoSub" to start again.')
                raise AMIAbort('Invalid Entry, Type a Number.  Hit "AutoSub" to start again.')
        else:
            N_dof = max(int(np.sum(sd.SR > S.Smin)), 1)

        md = M.MDOFSub = type(sd)()
        md.N_dof = N_dof
        md.lbub = sd.lbub
        lb, ub = md.lbub
        Hpeak, wpeak = self._peak_data(lb, ub)
        mp, A = ssi_fd_amig(Hpeak, wpeak, N_dof, S.DVA, S.Ts)
        md.mode_params = self._to_continuous(mp)
        md.A_fit = A
        md.X_fit = self.model_from(md.mode_params[:, 2], md.A_fit, sum_flag='i')
        md.fit_band = np.arange(lb, ub + 1)

        N_fit = md.mode_params.shape[0]
        ui.log(f'MDOF Mode Parameters, {N_fit} DOF:')
        for ii in range(N_fit):
            ui.log(self._mode_line(ii + 1, md.mode_params[ii]))

        if S.FigDisp == 1:
            nums = ' '.join(str(M.CurrSub.curr_mode + k) for k in range(N_dof))
            self.V.title_str = f'Semi-Auto Subtraction Modes # {nums}, From MDOF'
            ui.plot_main('MDOFSub', md.fit_band, 'sub')

        # Has the MDOF fit reduced the data more than the SDOF fit?
        md.frf_redfact = self._red_factor(md.lbub, md.X_fit)

        if S.AutoMode == 'manual':
            keep = _yes(ui.ask('Keep these modes?', ['Yes', 'No']))
            ui.log('(' + self._rf_message('RF_MDOF', md.frf_redfact) + ')')
        else:
            ui.log('     ' + self._rf_message('RF_MDOF', md.frf_redfact) + '...')
            zt = md.mode_params[:, 1].real
            if (md.frf_redfact > sd.frf_redfact and md.frf_redfact > S.FRF_RF
                    and np.all((zt > 0) & (zt < 1))):
                keep = 'y'  # better reduction and the modes are stable & underdamped
                ui.log('modes kept')
            else:
                keep = 'n'
                ui.log('modes discarded')

        if keep == 'y':
            if self.ami_addmodes('MDOF'):
                ui.log('Maximum Number of Modes Found')
                return 'n'

        if S.AutoMode == 'manual':
            return _yes(ui.ask('Continue Subtraction?', ['Yes', 'No']))
        if sd.unreas_flag or sd.frf_rf_full < S.FRF_RF_full:
            return 'n'
        return 'y'

    def _save_sub(self, n):
        """Save the data for the current subtraction figure (S.SaveSub = 'y')."""
        sd, D = self.M.SDOFSub, self.D
        np.savez(f'{self.S.SaveSubName}_{n}.npz', mode_params=sd.mode_params, A_fit=sd.A_fit,
                 fit_band=sd.fit_band, wsplot=D.wsplot, Xc=D.Xc, Xfc=comp_frf(sd.X_fit),
                 XfcRf=comp_frf(sd.X_fit_Rf), XwmXfc=comp_frf(D.X - sd.X_fit))

    # ------------------------------------------------------- one step
    def ami_subsdof(self, mode='auto'):
        """Single subtraction step: find the peak data and fit one mode."""
        D, M, S, ui = self.D, self.M, self.S, self.ui
        sd = M.SDOFSub = type(M)()
        sd.unreas_flag = 0

        # Identify peak data for the curve fit
        if mode == 'man':
            self.V.title_str = 'Composite of Residual and Original Data'
            if M.Status.Isol == 'current':
                ui.plot_main(None, None, 'AfterIsol')
            while True:
                band = ui.pick_band('Select the fitting band: click on the plot at the lower '
                                    'and upper limits you want to fit.')
                if band is None:
                    raise AMIAbort('Band selection cancelled.')
                f1, f2 = sorted(band)
                above = np.nonzero(D.wsplot > f1)[0]
                below = np.nonzero(D.wsplot < f2)[0]
                if len(above) and len(below) and below.max() - above.min() >= 2:
                    lowbnd, upbnd = int(above.min()), int(below.max())
                    break
                ui.log('Insufficient Number of Points in Fit Band, Try again')
        elif mode == 'inband' and M.CurrSub.get('InBand') is not None:
            idx = M.CurrSub.InBand
            lowbnd, upbnd, _, _ = ami_findpeak(D.Xc[idx], D.ws[idx], M.CurrSub.NumPoints,
                                               S.NoisePoints)
            lowbnd, upbnd = int(idx[lowbnd]), int(idx[upbnd])
        else:
            lowbnd, upbnd, _, _ = ami_findpeak(D.Xc, D.ws, M.CurrSub.NumPoints, S.NoisePoints)
        sd.lbub = (lowbnd, upbnd)

        Hpeak, wpeak = self._peak_data(lowbnd, upbnd)
        try:
            alg = {0: 'Using Total Least Squares RFP Alg.', 1: 'Using CF_etrue algorithm',
                   2: 'Using Real Residue Total Least Squares RFP Alg.'}.get(S.SDOFAlg, '')
            ui.status(alg)
            mode_params, A_fit_Rf, B_fit_Rf = self._sdof_fit(Hpeak, wpeak)

            # Process residues to determine the number of modes active
            if S.OMA:
                sd.B_fit, sd.SR_B, _ = ami_resreduce(B_fit_Rf, mode_params, S.ResReduce, S.Ps)
            sd.A_fit, sd.SR, _ = ami_resreduce(A_fit_Rf, mode_params, S.ResReduce, S.Ps)

            lam = mode_params[:1, 2]
            sd.X_fit = self.model_from(lam, sd.A_fit, sd.get('B_fit'))
            sd.X_fit_Rf = self.model_from(lam, A_fit_Rf, B_fit_Rf)
            sd.mode_params = mode_params
        except AMIAbort:
            raise
        except Exception as err:
            w = np.abs(wpeak)
            msg = (f'Error Curve Fitting in Band: {w.min():g} to {w.max():g} ({err}). '
                   'Try skipping that frequency range?')
            ui.log(msg)
            raise AMIAbort(msg) from err

        sd.fit_band = np.arange(lowbnd, upbnd + 1)
        sd.frf_redfact = self._red_factor(sd.lbub, sd.X_fit)
        sd.frf_rf_full = self._red_factor(sd.lbub, sd.X_fit_Rf)

        # Check whether the curve fit results are reasonable
        overlap_msg = ''
        if S.BandMode == 'fixed' and 'm_bands' in M:
            for k in range(len(M.m_bands)):
                a, b = M.m_bands[k]
                if len(np.intersect1d(sd.fit_band, np.arange(a, b + 1))) > 1:
                    overlap_msg = (
                        'Frequency band selected to fit this mode overlaps the band for a '
                        'previous mode.\nThis may result in a failure to converge during mode '
                        'isolation.\nTry using a narrower frequency band for this mode, or use '
                        'a MDOF fit \nto identify modes whose half power bandwidths overlap '
                        f'significantly.\nCurrent Overlaps with Mode at:  {S.fl2}n = '
                        f'{M.mode_store[k, 0].real / S.FreqScale:g} \n')

        wn, zt = mode_params[0, 0].real, mode_params[0, 1].real
        isnan = np.any(np.isnan(mode_params[0, :3]))
        if wn < 0 or wn > D.ws.max() or zt < 0 or zt >= 1 or isnan or overlap_msg:
            sd.unreas_flag = 1
            w = '*********************Fit Warnings:**********************\n'
            if wn < D.ws.min() or wn > D.ws.max():
                w += 'Natural Frequency outside of frequency band\n'
            if zt < 0:
                w += 'Unstable Mode\n'
            if zt >= 1:
                w += 'Overdamped Mode\n'
            if isnan:
                w += 'Fit Algorithm Returned NAN\n'
            w += overlap_msg
            w += '********************************************************'
            sd.fit_warnings = w

    # ------------------------------------------------------- keep modes
    def ami_addmodes(self, kind):
        """Store the current SDOF or MDOF fit and subtract it from the data.

        Returns True if the maximum number of modes (S.MaxModes) is reached."""
        D, M, S, ui = self.D, self.M, self.S, self.ui
        cm, step = M.CurrSub.curr_mode, M.CurrSub.curr_step
        i0 = cm - 1  # 0-based row of the first new mode

        if kind.upper() == 'MDOF':
            fit = M.MDOFSub
            N_dof = fit.N_dof
            mp = fit.mode_params[:N_dof]
            groups = np.full((N_dof, 1), step)
        else:
            fit = M.SDOFSub
            N_dof = 1
            mp = fit.mode_params[:1, :3]
            groups = np.array([[step]])
        M.mode_store = _set_rows(M.get('mode_store'), i0,
                                 np.hstack([mp[:, :3], groups]).astype(complex))
        M.A_store = _set_rows(M.get('A_store'), i0, fit.A_fit[:N_dof])
        if S.OMA and kind.upper() != 'MDOF':
            M.B_store = _set_rows(M.get('B_store'), i0, fit.B_fit[:1])

        if S.BandMode == 'fixed' or kind.upper() == 'MDOF':
            bands = np.tile(np.asarray(fit.lbub, dtype=int), (N_dof, 1))
        else:
            bands = np.array([[0, len(D.ws) - 1]])
        M.m_bands = _set_rows(M.get('m_bands'), i0, bands)
        if S.BandMode != 'fixed':
            Xf = fit.X_fit if fit.X_fit.ndim == 4 else fit.X_fit[..., np.newaxis]
            Xm = M.get('X_model')
            if Xm is None or np.ndim(Xm) != 4:
                Xm = np.zeros(D.H.shape + (0,), dtype=complex)
            if Xm.shape[3] < i0 + N_dof:
                Xm = np.concatenate([Xm, np.zeros(D.H.shape + (i0 + N_dof - Xm.shape[3],),
                                                  dtype=complex)], axis=3)
            Xm[..., i0:i0 + N_dof] = Xf[..., :N_dof]
            M.X_model = Xm

        for k in range(i0, i0 + N_dof):
            ui.log(f'Mode Added:  {S.fl2}n = {M.mode_store[k, 0].real / S.FreqScale:g} '
                   f'\t\t Zeta = {M.mode_store[k, 1].real:g} ')

        # Subtract out the modal contributions
        D.X = D.X - sum_modes(fit.X_fit)

        # Save all data from the fit
        saved = copy.copy(fit)
        saved.remove('X_fit', 'X_fit_Rf')
        if 'SubData' not in M:
            M.SubData = []
        while len(M.SubData) < step:
            M.SubData.append(None)
        M.SubData[step - 1] = saved

        # Zero out data within the bandwidth of the mode
        if S.Zeroing == 'fb':
            M.zero_pts = list(M.zero_pts) + list(fit.fit_band)
            D.X[np.asarray(M.zero_pts, dtype=int)] = 0
        elif S.Zeroing == 'xfb' and kind.upper() != 'MDOF':
            lam = fit.mode_params[0, 2]
            z_xws = np.array([-10, 10]) * abs(lam.real) + fit.mode_params[0, 0].real
            below = np.nonzero(D.ws < z_xws[0])[0]
            above = np.nonzero(D.ws > z_xws[1])[0]
            z0 = below.max() if len(below) else 0
            z1 = above.min() if len(above) else len(D.ws) - 1
            M.zero_pts = list(M.zero_pts) + list(range(z0, z1 + 1))
            D.X[np.asarray(M.zero_pts, dtype=int)] = 0

        D.Xc = comp_frf(D.X)
        M.Status.Isol = 'notcurrent'
        M.CurrSub.curr_mode = cm + N_dof
        M.CurrSub.curr_step = step + 1
        M.remove('MDOFSub', 'SDOFSub')
        return M.CurrSub.curr_mode > S.MaxModes

    # ------------------------------------------------------------ zeroing
    def ami_zero_frf(self, def_limits=None):
        """Prompt the user and zero out a band of the working data D.X.

        Returns the [first, last] 0-based indices zeroed, or None."""
        D, S, ui = self.D, self.S, self.ui
        if def_limits is not None:
            ui.log(f'Default Zero Band: [{def_limits[0]:g},{def_limits[1]:g}] {S.flabel}')
        band = ui.pick_band('Select the band to zero: click on the plot at the lower and '
                            'upper limits you want to zero.')
        if band is None:
            if def_limits is None:
                return None
            band = def_limits
        f1, f2 = sorted(band)
        zb = np.nonzero((D.wsplot >= f1) & (D.wsplot <= f2))[0]
        if len(zb) == 0:
            ui.log('No frequency lines in the zero band; nothing zeroed.')
            return None
        zero_band = [int(zb[0]), int(zb[-1])]
        ui.log(f'Zeroing: {D.wsplot[zero_band[0]]:g} {S.flabel} to '
               f'{D.wsplot[zero_band[1]]:g} {S.flabel}')
        D.X[zero_band[0]:zero_band[1] + 1] = 0
        D.Xc = comp_frf(D.X)
        return zero_band
