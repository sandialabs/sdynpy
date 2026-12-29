"""Qt GUI for AMI (ami_setup_display.m, ami_guiButtons.m, ami_viewfrfs.m).

The main window reproduces the layout of the MATLAB AMI figure: composite FRF
on the left, composite Nyquist plot at the top right, the action buttons in the
middle, the message log at the bottom, and the status/prompt area at the bottom
right.  Widgets are placed with the same normalized positions as the MATLAB
uicontrols.  Prompts block (like MATLAB's waitfor) using a nested Qt event loop
while the rest of the GUI stays responsive.
"""

import os
import sys
import traceback

import numpy as np
from qtpy import QtCore, QtGui, QtWidgets
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure

from . import plotting
from .ui import AMIUI, AMIAbort

Qt = QtCore.Qt


def _exec(obj):
    return obj.exec() if hasattr(obj, 'exec') else obj.exec_()


def get_app():
    """Return the QApplication, creating one if needed."""
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication(sys.argv[:1] or ["sdynpy"])
    return app


class NormalizedPanel(QtWidgets.QWidget):
    """Widget that places its children at normalized [x, y, w, h] positions
    measured from the bottom-left corner, like MATLAB 'Units','normalized'."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._items = []

    def place(self, widget, rect):
        widget.setParent(self)
        self._items.append((widget, rect))
        self._position(widget, rect)
        widget.show()
        return widget

    def unplace(self, widget):
        self._items = [(w, r) for w, r in self._items if w is not widget]
        widget.hide()
        widget.deleteLater()

    def _position(self, widget, rect):
        W, H = self.width(), self.height()
        x, y, w, h = rect
        widget.setGeometry(int(x * W), int((1 - y - h) * H), max(int(w * W), 1), max(int(h * H), 1))

    def resizeEvent(self, event):
        for w, r in self._items:
            self._position(w, r)
        super().resizeEvent(event)


class FigureWindow(QtWidgets.QMainWindow):
    """Window holding a matplotlib figure with the navigation toolbar."""

    def __init__(self, title, size=(1000, 550), parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.figure = Figure()
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        self.addToolBar(self.toolbar)
        self.panel = NormalizedPanel()
        self.panel.place(self.canvas, (0, 0, 1, 1))
        self.setCentralWidget(self.panel)
        self.resize(*size)

    def draw(self):
        self.canvas.draw_idle()


class ViewFRFsWindow(FigureWindow):
    """Individual FRFs vs. the fit, with << >> Ni>> buttons (ami_viewfrfs.m)."""

    def __init__(self, obj, parent=None):
        super().__init__('AMI - View FRFs', (1300, 650), parent)
        self.obj = obj
        f = self.figure
        # Positions follow ami_viewfrfs.m
        self.ax_mag = f.add_axes([0.065, 0.36, 0.535, 0.565])
        self.ax_ph = f.add_axes([0.065, 0.11, 0.535, 0.17])
        self.ax_nyq = f.add_axes([0.65, 0.16, 0.335, 0.765])
        self.no, self.ni = 0, 0
        for label, rect, step in [('<<', (0.451, 0.01, 0.05, 0.04), 'backward'),
                                  ('>>', (0.501, 0.01, 0.05, 0.04), 'forward'),
                                  ('Ni>>', (0.551, 0.01, 0.05, 0.04), 'niforward')]:
            b = QtWidgets.QPushButton(label)
            b.clicked.connect(lambda _=False, s=step: self.advance(s))
            self.panel.place(b, rect)
        self.update_plot()

    def advance(self, how):
        """Step through the FRFs (advance_viewfrfs_plot.m)."""
        No, Ni = self.obj.D.No, self.obj.D.Ni
        if how == 'forward':
            self.no += 1
            if self.no >= No:
                self.no = 0
                self.ni = (self.ni + 1) % Ni
        elif how == 'backward':
            self.no -= 1
            if self.no < 0:
                self.no = No - 1
                self.ni = (self.ni - 1) % Ni
        elif how == 'niforward':
            self.ni = (self.ni + 1) % Ni
        self.update_plot()

    def update_plot(self):
        plotting.viewfrfs_plot(self.ax_mag, self.ax_ph, self.ax_nyq, self.obj, self.no, self.ni)
        self.draw()


class AMIMainWindow(QtWidgets.QMainWindow):
    """Main AMI window (MATLAB figure 1000)."""

    def __init__(self, ui):
        super().__init__()
        self.ui = ui
        self.setWindowTitle('AMI - Algorithm of Mode Isolation')
        self.figure = Figure()
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        self.addToolBar(self.toolbar)
        # Axes positions: MATLAB subplot(1,2,k) positions plus the offsets in ami_setup_display.m
        self.ax1 = self.figure.add_axes([0.04, 0.14, 0.4847, 0.815])
        self.ax2 = self.figure.add_axes([0.6703, 0.435, 0.2847, 0.515])

        p = self.panel = NormalizedPanel()
        p.place(self.canvas, (0, 0, 1, 1))
        self.setCentralWidget(p)

        self.action_widgets = []
        for label, y, slot in [('Autosub', 0.90, lambda: ui.run(lambda o: o.ami_autosub('auto'))),
                               ('Manual Sub', 0.78, lambda: ui.run(lambda o: o.ami_autosub('man'))),
                               ('In Band Sub', 0.66, lambda: ui.run(lambda o: o.ami_autosub('inband'))),
                               ('Isolate', 0.54, lambda: ui.run(lambda o: o.ami_isolate())),
                               ('Eliminate Modes', 0.42, lambda: ui.run(lambda o: o.ami_elimmodes()))]:
            b = QtWidgets.QPushButton(label)
            b.clicked.connect(slot)
            p.place(b, (0.55, y, 0.07, 0.045))
            self.action_widgets.append(b)

        st = QtWidgets.QLabel('Status')
        st.setAlignment(Qt.AlignHCenter | Qt.AlignBottom)
        font = st.font()
        font.setBold(True)
        font.setPointSize(10)
        st.setFont(font)
        p.place(st, (0.83, 0.325, 0.125, 0.04))

        self.displaytext = QtWidgets.QLabel('')
        self.displaytext.setWordWrap(True)
        self.displaytext.setAlignment(Qt.AlignCenter)
        self.displaytext.setStyleSheet('background-color: rgb(230,230,230); padding: 3px;')
        p.place(self.displaytext, (0.83, 0.175, 0.125, 0.15))

        # Prompt area (Yes/No/Zero/Quit buttons and edit boxes appear here)
        self.prompt_area = QtWidgets.QWidget()
        lay = QtWidgets.QHBoxLayout(self.prompt_area)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        p.place(self.prompt_area, (0.83, 0.085, 0.125, 0.075))

        self.hLog = QtWidgets.QPlainTextEdit()
        self.hLog.setReadOnly(True)
        self.hLog.setFont(QtGui.QFont('Courier New', 9))
        self.hLog.setLineWrapMode(QtWidgets.QPlainTextEdit.NoWrap)
        p.place(self.hLog, (0.55, 0.03, 0.27, 0.30))

        self._make_menu()
        screen = get_app().primaryScreen().availableGeometry()
        self.setGeometry(int(screen.x() + 0.02 * screen.width()),
                         int(screen.y() + 0.25 * screen.height()),
                         int(0.95 * screen.width()), int(0.65 * screen.height()))

    def _make_menu(self):
        ui = self.ui
        m = self.menuBar().addMenu('AMI-Menu')
        acts = []

        def add(label, slot, sep=False, action=True):
            if sep:
                m.addSeparator()
            a = m.addAction(label)
            a.triggered.connect(slot)
            if action:
                acts.append(a)
            return a

        add('Auto Subtract', lambda: ui.run(lambda o: o.ami_autosub('auto')))
        add('Manual Subtract', lambda: ui.run(lambda o: o.ami_autosub('man')))
        add('Plot Isol. Resid.', lambda: ui.run(lambda o: o.ami_plotisolresid()), action=False)
        add('Isolate', lambda: ui.run(lambda o: o.ami_isolate()), sep=True)
        add('Eliminate Modes', lambda: ui.run(lambda o: o.ami_elimmodes()))
        add('Out of Band', lambda: ui.run(lambda o: o.ami_lrur()), sep=True)
        add('Isolate Out of Band', lambda: ui.run(lambda o: o.ami_isol_lrur()))
        add('View FRFs', ui.view_frfs, sep=True, action=False)
        add('View CMIF', ui.view_cmif, action=False)
        add('View CompDPs', ui.view_compdps, action=False)
        add('Plot Shapes on Geometry', ui.plot_shapes_on_geometry, action=False)
        add('Finished', ui.finished, sep=True, action=False)
        add('Save', ui.save_dialog, sep=True, action=False)
        self.action_widgets_menu = acts

    def closeEvent(self, event):
        self.ui._on_close()
        super().closeEvent(event)


class QtUI(AMIUI):
    """Qt implementation of the AMI user interface."""

    def __init__(self):
        super().__init__()
        self.app = get_app()
        self.win = AMIMainWindow(self)
        self._loop = None
        self._answer = None
        self._closed = False
        self._busy = False
        self._blocking = False
        self.windows = {}

    # ---------------------------------------------------------- window
    def show(self, block=None):
        """Show the AMI window.  If block, run the Qt event loop until AMI is
        finished (window closed or AMI-Menu > Finished)."""
        self.win.show()
        self.win.raise_()
        if block is None:
            block = not _ipython_qt_loop()
        if block:
            self._blocking = True
            _exec(self.app)
            self._blocking = False

    def _on_close(self):
        self._closed = True
        if self._loop is not None:
            self._loop.quit()
        for w in list(self.windows.values()):
            w.close()
        if self._blocking:
            # Return to the calling script even if other windows (e.g. a geometry
            # plot opened by the script) are still open.
            self.app.quit()

    def run(self, action):
        """Run an AMI action from a button/menu, reporting aborts and errors."""
        if self._busy:
            self.status('AMI is busy - finish the current step first.')
            return
        self._set_busy(True)
        try:
            action(self.obj)
        except AMIAbort as err:
            if not self._closed:
                self.status(str(err))
        except Exception as err:  # keep the GUI alive, show what happened
            self.log(traceback.format_exc())
            if not self._closed:
                self.status(f'Error: {err}')
        finally:
            if not self._closed:
                self._set_busy(False)

    def _set_busy(self, busy):
        self._busy = busy
        for w in self.win.action_widgets + self.win.action_widgets_menu:
            w.setEnabled(not busy)

    # ------------------------------------------------------------ text
    def status(self, msg):
        self.win.displaytext.setText(msg)
        self.process_events()

    def log(self, msg=''):
        for line in str(msg).split('\n'):
            self.win.hLog.appendPlainText(line.expandtabs(4))
        sb = self.win.hLog.verticalScrollBar()
        sb.setValue(sb.maximum())
        self.process_events()

    def process_events(self):
        self.app.processEvents()

    # --------------------------------------------------------- prompts
    def _clear_prompt(self):
        lay = self.win.prompt_area.layout()
        while lay.count():
            w = lay.takeAt(0).widget()
            if w is not None:
                w.hide()  # deleteLater only runs when control returns to the event loop
                w.deleteLater()

    def _wait(self):
        """Block until a prompt widget sets self._answer (MATLAB waitfor)."""
        self._answer = None
        self._loop = QtCore.QEventLoop()
        _exec(self._loop)
        self._loop = None
        self._clear_prompt()
        if self._closed:
            raise AMIAbort('AMI window closed')
        return self._answer

    def _answer_with(self, value):
        self._answer = value
        if self._loop is not None:
            self._loop.quit()

    def _buttons(self, options):
        lay = self.win.prompt_area.layout()
        for o in options:
            b = QtWidgets.QPushButton(o)
            b.clicked.connect(lambda _=False, v=o: self._answer_with(v))
            lay.addWidget(b)
        return self._wait()

    def ask(self, question, options):
        self.status(question)
        return self._buttons(options)

    def get_text(self, prompt, default=''):
        self.status(prompt)
        lay = self.win.prompt_area.layout()
        ed = QtWidgets.QLineEdit(str(default))
        ok = QtWidgets.QPushButton('OK')
        cancel = QtWidgets.QPushButton('Cancel')
        ed.returnPressed.connect(lambda: self._answer_with(('ok', ed.text())))
        ok.clicked.connect(lambda: self._answer_with(('ok', ed.text())))
        cancel.clicked.connect(lambda: self._answer_with(None))
        lay.addWidget(ed, 2)
        lay.addWidget(ok, 1)
        lay.addWidget(cancel, 1)
        ed.setFocus()
        ed.selectAll()
        ans = self._wait()
        return None if ans is None else ans[1]

    def get_values(self, title, prompts, defaults):
        dlg = QtWidgets.QDialog(self.win)
        dlg.setWindowTitle(title)
        form = QtWidgets.QFormLayout(dlg)
        edits = []
        for p, d in zip(prompts, defaults):
            e = QtWidgets.QLineEdit(str(d))
            form.addRow(p, e)
            edits.append(e)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok |
                                        QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        form.addRow(bb)
        if _exec(dlg) != QtWidgets.QDialog.Accepted:
            return None
        return [e.text() for e in edits]

    def pick_band(self, prompt, button=None):
        """Wait for the user to click 'BandSel' (so they can zoom first), then
        take two clicks on the composite plot (MATLAB ginput(2))."""
        zero = 'zero' in prompt.lower()
        button = button or ('Zero' if zero else 'BandSel')
        what = 'zero band' if zero else 'fitting band'
        self.status(f"Click on the '{button}' button when you are ready to select the {what}, "
                    "then click on the plot at the lower and upper limits.")
        if self._buttons([button, 'Cancel']) != button:
            return None

        win = self.win
        tb = win.toolbar
        if tb.mode == 'zoom rect':
            tb.zoom()
        elif tb.mode == 'pan/zoom':
            tb.pan()
        self.status(prompt)
        clicks, lines = [], []

        def on_click(ev):
            if ev.inaxes is not win.ax1 or ev.button != 1 or tb.mode != '':
                return
            clicks.append(ev.xdata)
            lines.append(win.ax1.axvline(ev.xdata, color='m', ls='--'))
            win.canvas.draw_idle()
            if len(clicks) == 2:
                self._answer_with(tuple(clicks))

        cid = win.canvas.mpl_connect('button_press_event', on_click)
        win.canvas.setCursor(QtGui.QCursor(Qt.CrossCursor))
        cancel = QtWidgets.QPushButton('Cancel')
        cancel.clicked.connect(lambda: self._answer_with(None))
        win.prompt_area.layout().addWidget(cancel)
        try:
            ans = self._wait()
        finally:
            win.canvas.mpl_disconnect(cid)
            win.canvas.unsetCursor()
            for l in lines:
                l.remove()
            win.canvas.draw_idle()
        return ans

    # ------------------------------------------------------- plotting
    def plot_main(self, plot_what, fit_band, ptype):
        plotting.main_plot(self.win.ax1, self.win.ax2, self.obj, plot_what, fit_band, ptype)
        self.win.canvas.draw_idle()
        self.process_events()

    def _window(self, name, cls=FigureWindow, *args):
        w = self.windows.get(name)
        if w is None or not w.isVisible():
            w = cls(*args) if args else cls(name)
            self.windows[name] = w
        return w

    def plot_convergence(self, wn_conv, z_conv):
        w = self._window('AMI - Isolation Convergence')
        w.resize(700, 800)
        plotting.convergence_plot(w.figure, wn_conv, z_conv, self.obj.S.FreqScale)
        w.show()
        w.draw()

    def new_figure(self, name):
        w = FigureWindow(name)
        self.windows[name] = w
        return w.figure

    def show_figure(self, fig):
        for w in self.windows.values():
            if getattr(w, 'figure', None) is fig:
                w.show()
                w.raise_()
                w.draw()

    # --------------------------------------------------- menu actions
    def view_frfs(self):
        if self.obj.n_modes == 0:
            self.status('No modes identified yet.')
            return
        if self.obj.M.Status.Isol != 'current':
            self.log('Warning: Isolation has not yet been performed on this set of modes.')
        w = ViewFRFsWindow(self.obj)
        self.windows['AMI - View FRFs'] = w
        w.show()

    def view_cmif(self):
        w = self._window('AMI - CMIF')
        w.figure.clf()
        plotting.cmif_plot(w.figure.add_subplot(1, 1, 1), self.obj)
        w.show()
        w.draw()

    def view_compdps(self):
        w = self._window('AMI - Composites of Drive Points')
        w.figure.clf()
        plotting.compdps_plot(w.figure.add_subplot(1, 1, 1), self.obj)
        w.show()
        w.draw()

    def plot_shapes_on_geometry(self):
        """AMI-Menu > Plot Shapes on Geometry: animate the identified modes on the
        test geometry (only for sdpy.AMI objects, which know the coordinates)."""
        plot = getattr(self.obj, 'plot_shapes', None)
        if plot is None:
            self.status('Plotting shapes on a geometry needs AMI started from SDynPy data '
                        '(sdpy.AMI_GUI with a TransferFunctionArray).')
            return
        try:
            self.windows['AMI - Shapes on Geometry'] = plot()
        except (ValueError, NotImplementedError) as error:
            self.status(str(error))
            self.log(str(error))

    def finished(self):
        """AMI-Menu > Finished: hand control back to the calling script."""
        self.obj.V.finished = True
        self.status('Finished.  The results are in the AMIOBJ (see modal_params()).')
        if self._blocking:
            self.win.close()

    def save_dialog(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self.win, 'Save AMI Restart File', 'AMI_Ident_Results.pkl',
            'AMI restart file (*.pkl);;MATLAB file (*.mat)')
        if not path:
            return
        try:
            if path.lower().endswith('.mat'):
                self.obj.save_mat(path)
            else:
                self.obj.save(path)
        except Exception as err:
            self.log(traceback.format_exc())
            self.status(f'Error saving: {err}')


def _ipython_qt_loop():
    """True if running in IPython with a Qt event loop (enabling it if possible)."""
    try:
        ip = get_ipython()  # noqa: F821 (defined inside IPython)
    except NameError:
        return False
    if ip is None:
        return False
    try:
        if getattr(ip, 'active_eventloop', None) not in ('qt', 'qt5', 'qt6'):
            ip.enable_gui('qt')
        return True
    except Exception:
        return False
