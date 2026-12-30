"""Mode isolation & refinement stage and related actions (ami_isolate.m,
ami_elimmodes.m, ami_lrur.m, ami_isol_lrur.m, ami_plotisolresid.m)."""

import time

import numpy as np

from .utils import comp_frf, sum_modes, hdm
from .models import ss_model
from .findpeak import ami_findpeak
from .fitting import ssi_fd_amig, ami_resreduce
from .residuals import find_ur_ami
from .ui import AMIAbort, parse_numbers


def _signed_max(x):
    """MATLAB max (ignores NaN; NaN if all NaN)."""
    x = np.asarray(x, dtype=float).ravel()
    x = x[~np.isnan(x)]
    return x.max() if len(x) else np.nan


class IsolationMixin:
    """Isolation stage methods of AMIOBJ."""

    def ami_isolate(self):
        """Mode Isolation & Refinement: iteratively refit each mode (or group of
        modes identified together) with all other modes subtracted."""
        D, M, S, ui = self.D, self.M, self.S, self.ui
        if self.n_modes == 0:
            ui.status('You must identify at least one mode first. Start by running '
                      'Automatic or Manual Subtraction.')
            return
        t0 = t_print = time.time()
        show_steps = S.ShowIsolSteps
        Isol = M.Isol = type(M)()
        groups = M.mode_store[:, 3].real.astype(int)
        lm_off = S.LM == 'off'

        # Band used for isolation
        if S.BandMode == 'fixed':
            ui.log('')
            ui.log('Bands for Identified Modes')
            for b in M.m_bands:
                ui.log(f'{b[0] + 1:8d} {b[1] + 1:8d}')
            mir = []
            for k in range(1, groups.max() + 1):
                k_s = np.nonzero(groups == k)[0]
                if len(k_s):
                    mir.extend(range(M.m_bands[k_s[0], 0], M.m_bands[k_s[0], 1] + 1))
            Isol.mir_band = np.unique(mir)
            if lm_off:
                M.X_model = self.model(idx=Isol.mir_band, sum_flag='i')
        else:
            Isol.mir_band = np.arange(len(D.ws))
        mir = Isol.mir_band

        ui.status('Mode Isolation and Refinement')
        D.remove('X', 'Xc')
        D.X_sum = sum_modes(M.X_model) if lm_off else self.model(idx=mir)

        D.X_MIR = D.H[mir]
        if 'X_LRUR' in M:
            M.X_LRUR_MIR = M.X_LRUR[mir]
            D.X_MIR = D.X_MIR - M.X_LRUR_MIR
        D.ws_MIR = D.zs[mir] if S.Ts is not None else D.ws[mir]
        D.wsplot_MIR = D.ws[mir] / S.FreqScale
        ws_real_mir = D.ws[mir]

        n = 0
        Isol.pchng = 1.0
        isol_tol = 1e-5
        eig_conv, A_conv = [], []
        while n <= S.IsolIter and Isol.pchng > isol_tol:
            n += 1
            for isol_step in range(1, groups.max() + 1):
                m_inds = np.nonzero(groups == isol_step)[0]
                n_fit = len(m_inds)
                if n_fit == 0:
                    continue

                # Isolation residual: data minus all other modes
                if lm_off:
                    X_sub = D.X_sum - M.X_model[..., m_inds].sum(axis=3)
                else:
                    X_sub = D.X_sum - self.model(m_inds, idx=mir)
                D.X = D.X_MIR - X_sub
                D.Xc = comp_frf(D.X)

                # Identify peak data
                st = M.IsolStep = type(M)()
                if S.BandMode == 'fixed':
                    st.NumPoints = 0  # use all points in the band
                    a, b = M.m_bands[m_inds[0]]
                    st.SrchBand = np.arange(np.searchsorted(mir, a), np.searchsorted(mir, b) + 1)
                else:
                    st.NumPoints = S.NumPointsIsol
                    st.SrchBand = np.arange(len(mir))
                lams = M.mode_store[m_inds, 2]
                lam_prev = lams.real.max() + 1j * lams.imag.mean()
                lb, ub, _, _ = ami_findpeak(D.Xc[st.SrchBand], ws_real_mir[st.SrchBand],
                                            st.NumPoints, S.NoisePoints, lam_prev)
                lb, ub = int(st.SrchBand[lb]), int(st.SrchBand[ub])
                st.lbub = (lb, ub)
                Hpeak, wpeak = self._peak_data(lb, ub, D.X, D.ws_MIR)

                B_fit_Rf = None
                if n_fit == 1:
                    st.mode_params, A_fit_Rf, B_fit_Rf = self._sdof_fit(Hpeak, wpeak)
                    if S.ResReduce.lower() == 'r1':
                        st.A_fit, st.SR, _ = ami_resreduce(A_fit_Rf, st.mode_params)
                        if S.OMA:
                            st.B_fit, st.SR, _ = ami_resreduce(B_fit_Rf, st.mode_params)
                    else:
                        st.A_fit = A_fit_Rf
                        if S.OMA:
                            st.B_fit = B_fit_Rf
                else:
                    mp, st.A_fit = ssi_fd_amig(Hpeak, wpeak, n_fit, S.DVA, S.Ts)
                    st.mode_params = self._to_continuous(mp)

                st.X_fit = self.model_from(st.mode_params[:, 2], st.A_fit, st.get('B_fit'),
                                           idx=mir, sum_flag='i')

                if show_steps == 'y':
                    self.V.title_str = (f'Isolation Stage: Modes # '
                                        f'{" ".join(str(k + 1) for k in m_inds)}, From MDOF')
                    ui.plot_main('IsolStep', np.arange(lb, ub + 1), 'isol')
                    show_steps = 'y' if ui.ask('Continue Showing Isolation Steps?',
                                               ['Yes', 'No']) == 'Yes' else 'n'

                # Update parameters
                for k in range(n_fit):
                    if lm_off:
                        M.X_model[..., m_inds[k]] = st.X_fit[..., k]
                    M.mode_store[m_inds[k]] = np.append(st.mode_params[k, :3], isol_step)
                    M.A_store[m_inds[k]] = st.A_fit[k]
                    if S.OMA:
                        M.B_store[m_inds[k]] = st.B_fit[k]

                # New sum of models
                if lm_off:
                    D.X_sum = sum_modes(M.X_model)
                else:
                    D.X_sum = X_sub + self.model(m_inds, idx=mir)

            if n < S.IsolIter and time.time() - t_print > 30:
                self.print_modes(f'Results after {n} Iterations')
                t_print = time.time()
                ui.process_events()

            # Watch convergence
            eig_conv.append(M.mode_store[:, 2].copy())
            A_conv.append(M.A_store.copy())
            if n > 1:
                e1, e0 = eig_conv[-1], eig_conv[-2]
                A1, A0 = A_conv[-1], A_conv[-2]
                with np.errstate(divide='ignore', invalid='ignore'):
                    repchng = _signed_max((e1 - e0).real / e1.real)
                    impchng = _signed_max((e1 - e0).imag / e1.imag)
                    reApchng = 0.0 if S.SDOFAlg == 2 else _signed_max((A1 - A0).real / A1.real)
                    imApchng = _signed_max((A1 - A0).imag / A1.imag)
                Isol.pchng = _signed_max(np.abs([repchng, impchng, reApchng, imApchng]))

        eig_conv = np.array(eig_conv).T
        M.IsolConv = type(M)(wn_conv=np.abs(eig_conv), z_conv=-eig_conv.real / np.abs(eig_conv),
                             eig_conv=eig_conv, n_its=n)

        if Isol.pchng < isol_tol:
            ui.status(f'Mode Isolation Complete - Minimum Change Reached in {n} iterations')
        else:
            ui.status(f'Ceasing Mode Isolation - Maximum # of Iterations Reached: {n} iterations')

        # MIR complete - clear variables
        D.remove('X_sum', 'X_MIR', 'ws_MIR', 'wsplot_MIR', 'X', 'Xc')
        M.remove('IsolStep', 'Isol', 'X_LRUR_MIR')

        # Create a new model over the full band
        if S.BandMode == 'fixed' or not lm_off:
            if not lm_off:
                M.X_model = self.model()
            else:
                if D.H.size * self.n_modes > 1e7:
                    ui.log('Warning: You may run out of memory - switch to Large Model mode')
                M.X_model = self.model(sum_flag='i')

        # Sort modes by ascending wn
        indx = np.argsort(M.mode_store[:, 0].real, kind='stable')
        M.mode_store = M.mode_store[indx]
        M.A_store = M.A_store[indx]
        if S.OMA:
            M.B_store = M.B_store[indx]
        M.m_bands = M.m_bands[indx]
        if np.ndim(M.X_model) == 4 and M.X_model.shape[3] > 1:
            M.X_model = M.X_model[..., indx]

        self.print_modes(f'Results of Isolation Stage:\nResults after {n} Iterations')
        ui.log(f'Time Elapsed in Mode Isolation: {time.time() - t0:g}')

        if S.FigDisp in (1, 2) and S.IsolIter > 0:
            # convergence history is stored before sorting; sort it too
            ui.plot_convergence(M.IsolConv.wn_conv[indx], M.IsolConv.z_conv[indx])
            self.V.title_str = 'Composite of Residual After Mode Isolation & Refinement'
            ui.plot_main(None, None, 'AfterIsol')

        M.Status.Isol = 'current'

    # ----------------------------------------------------------- eliminate
    def ami_elimmodes(self, m_elim=None):
        """Eliminate modes (1-based mode numbers, as listed in the log).

        If m_elim is None the user is prompted, e.g. '[1,5,8]'."""
        D, M, S, ui = self.D, self.M, self.S, self.ui
        if self.n_modes == 0:
            ui.status('There are no modes to eliminate.')
            return
        if M.Status.Isol != 'current':
            ui.status('You need to isolate first. Starting isolation now...')
            self.ami_isolate()
        self.print_modes('Current Mode List:')

        if m_elim is None:
            txt = ui.get_text('Which modes do you want to discard (ex. [1,5,8])?')
            if txt is None:
                return
            m_elim = parse_numbers(txt)
        m_elim = np.unique(np.round(np.atleast_1d(m_elim)).astype(int))
        if len(m_elim) == 0 or m_elim.min() <= 0 or m_elim.max() > self.n_modes:
            ui.status('Invalid entry for modes to eliminate. Type mode numbers from the list, '
                      'e.g. [1,5,8].')
            raise AMIAbort('Invalid entry for modes to eliminate.')
        ui.status('Eliminating modes: ' + ' '.join(str(k) for k in m_elim))
        elim = m_elim - 1
        keep = np.setdiff1d(np.arange(self.n_modes), elim)

        ms_elim, As_elim = M.mode_store[elim], M.A_store[elim]
        Bs_elim = M.B_store[elim] if S.OMA else None
        M.mode_store = M.mode_store[keep]
        M.A_store = M.A_store[keep]
        if S.OMA:
            M.B_store = M.B_store[keep]
        M.m_bands = M.m_bands[keep]

        # Renumber groups
        g = M.mode_store[:, 3].real.astype(int)
        g_num = 1
        for k in range(1, (g.max() if len(g) else 0) + 1):
            c = np.nonzero(g == k)[0]
            if len(c):
                M.mode_store[c, 3] = g_num
                g_num += 1
        M.CurrSub.curr_mode -= len(elim)
        M.CurrSub.curr_step = int(M.mode_store[:, 3].real.max()) + 1 if len(keep) else 1

        if S.LM == 'off':
            M.X_model = M.X_model[..., keep]
        else:
            M.X_model = M.X_model - self.model_from(ms_elim[:, 2], As_elim, Bs_elim)

        self.V.title_str = 'Composite of Residual After Mode Elimination'
        ui.plot_main(None, None, 'AfterIsol')

    # ---------------------------------------------------------------- LRUR
    def ami_lrur(self):
        """Fit the upper residual (out of band modes) to the data minus the model."""
        D, M, S, ui = self.D, self.M, self.S, self.ui
        if self.n_modes:
            X_sum = sum_modes(M.X_model) if 'X_model' in M else self.model()
        else:
            X_sum = np.zeros_like(D.H)
        fig = ui.new_figure('Upper Residual Fit')
        ax = fig.add_subplot(1, 1, 1) if fig is not None else None
        M.LRUR = find_ur_ami(D.H - X_sum, D.ws, S.LRUR_dfrac, ax=ax)
        if fig is not None:
            ax.set_title('Residual data and the points kept (green) for the UR fit')
            ui.show_figure(fig)
        M.X_LRUR = ss_model([], [], D.ws, S.DVA, 's', M.LRUR)
        self.V.title_str = 'Composite of Residual with Upper Residual'
        ui.plot_main(None, None, 'lrur')

    def ami_isol_lrur(self, n_isol=None, n_loops=None):
        """Alternate between LRUR fits and isolation to refine both."""
        S, ui = self.S, self.ui
        if n_isol is None or n_loops is None:
            ans = ui.get_values('Number of Iterations',
                                ['Number of Isolation Steps Per LRUR Update:',
                                 'Number of LRUR Updates:'],
                                [str(S.IsolIter), '10'])
            if ans is None:
                return
            n_isol, n_loops = int(float(ans[0])), int(float(ans[1]))
        old_ii, old_sis = S.IsolIter, S.ShowIsolSteps
        S.IsolIter, S.ShowIsolSteps = n_isol, 'n'
        try:
            for _ in range(n_loops):
                self.ami_lrur()
                self.ami_isolate()
        finally:
            S.IsolIter, S.ShowIsolSteps = old_ii, old_sis
        ui.log('Done Isolating LR and UR')

    # --------------------------------------------------- isolation resid.
    def ami_plotisolresid(self, muse=None):
        """Plot each mode's isolation residual and composite Nyquist plot."""
        from . import plotting
        if self.n_modes == 0:
            self.ui.status('No modes identified yet.')
            return
        muse = range(self.n_modes) if muse is None else muse
        for k in muse:
            fig = self.ui.new_figure(f'Isolation residual, mode {k + 1}')
            if fig is None:
                continue
            plotting.isol_resid_plot(fig, self, k)
            self.ui.show_figure(fig)
