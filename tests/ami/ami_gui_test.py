"""Smoke tests of the Qt GUI, run off-screen with simulated clicks."""

import os

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import numpy as np
import pytest

pytest.importorskip('qtpy')

from matplotlib.backend_bases import MouseEvent
from qtpy import QtCore, QtWidgets

from sdynpy.modal.ami import AMIOBJ, amig_def_opts
from sdynpy.modal.ami.gui import QtUI


class Clicker:
    """Answers GUI prompts by clicking buttons / typing, driven by a QTimer."""

    def __init__(self, ui, policy):
        self.ui, self.policy = ui, policy
        self.log = []
        self.pending_clicks = []
        self.timer = QtCore.QTimer()
        self.timer.timeout.connect(self.tick)
        self.timer.start(10)

    def tick(self):
        win = self.ui.win
        if self.ui._loop is None:
            return
        if self.pending_clicks:  # band picking: click on the composite axes
            x = self.pending_clicks.pop(0)
            px, py = win.ax1.transData.transform((x, np.mean(win.ax1.get_ylim())))
            ev = MouseEvent('button_press_event', win.canvas, px, py, button=1)
            win.canvas.callbacks.process('button_press_event', ev)
            return
        lay = win.prompt_area.layout()
        widgets = [lay.itemAt(k).widget() for k in range(lay.count())]
        prompt = win.displaytext.text()
        edits = [w for w in widgets if isinstance(w, QtWidgets.QLineEdit)]
        buttons = {w.text(): w for w in widgets if isinstance(w, QtWidgets.QPushButton)}
        ans = self.policy(prompt, list(buttons))
        self.log.append((prompt, ans))
        if isinstance(ans, tuple):  # band
            self.pending_clicks = list(ans)
            buttons[[b for b in buttons if b != 'Cancel'][0]].click()
        elif edits:
            edits[0].setText(ans)
            buttons['OK'].click()
        else:
            buttons[ans].click()


@pytest.fixture
def gui(beam):
    H, ws = beam
    S = amig_def_opts()
    S.FRF_RF, S.AutoSubLevel = 10, 0.5
    ui = QtUI()
    obj = AMIOBJ(H, ws, S, ui)
    ui.plot_main(None, None, 'init')
    ui.show(block=False)
    yield obj, ui
    ui.win.close()


def make_policy(obj, n_max, bands=()):
    bands = list(bands)

    def policy(prompt, buttons):
        if 'higher order' in prompt:
            return 'No'
        if prompt.startswith('Keep the last mode'):
            return 'Yes'
        if prompt.startswith('Continue Subtraction'):
            return 'Yes' if obj.n_modes + 1 < n_max else 'No'
        if 'BandSel' in buttons or 'Zero' in buttons:
            return bands.pop(0)
        if prompt.startswith('Which modes'):
            return '1'
        raise AssertionError(f'unexpected prompt: {prompt} {buttons}')
    return policy


def test_main_window_layout(gui, tmp_path):
    obj, ui = gui
    win = ui.win
    names = [b.text() for b in win.action_widgets]
    assert names == ['Autosub', 'Manual Sub', 'In Band Sub', 'Isolate', 'Eliminate Modes']
    menu = [a.text() for a in win.menuBar().actions()[0].menu().actions() if a.text()]
    assert menu == ['Auto Subtract', 'Manual Subtract', 'Plot Isol. Resid.', 'Isolate',
                    'Eliminate Modes', 'Out of Band', 'Isolate Out of Band', 'View FRFs',
                    'View CMIF', 'View CompDPs', 'Plot Shapes on Geometry', 'Finished', 'Save']
    win.resize(1600, 700)
    QtWidgets.QApplication.processEvents()
    win.grab().save(str(tmp_path / 'main_init.png'))


def test_autosub_isolate_elim_via_buttons(gui, tmp_path):
    obj, ui = gui
    c = Clicker(ui, make_policy(obj, 5))
    ui.win.action_widgets[0].click()          # Autosub
    n = obj.n_modes
    assert n >= 5
    ui.win.action_widgets[3].click()          # Isolate
    assert obj.M.Status.Isol == 'current'
    assert 'Mode Isolation Complete' in ui.win.displaytext.text()
    ui.win.action_widgets[4].click()          # Eliminate Modes -> '1'
    assert obj.n_modes == n - 1
    assert ui.win.hLog.toPlainText().count('Mode Added') == n
    ui.win.resize(1600, 700)
    QtWidgets.QApplication.processEvents()
    ui.win.grab().save(str(tmp_path / 'main_after.png'))
    # auxiliary windows
    ui.view_frfs()
    w = ui.windows['AMI - View FRFs']
    w.advance('forward')
    assert (w.no, w.ni) == (1, 0)
    w.advance('backward')
    w.advance('backward')
    assert (w.no, w.ni) == (19, 1)
    ui.view_cmif()
    ui.view_compdps()
    ui.run(lambda o: o.ami_plotisolresid())
    ui.run(lambda o: o.ami_lrur())
    assert 'LRUR' in obj.M
    c.timer.stop()


def test_manual_sub_band_clicks(gui):
    obj, ui = gui
    obj.S.AutoSubLevel = 2  # prompt after every mode
    c = Clicker(ui, make_policy(obj, 2, bands=[(225, 238), (40, 45)]))
    ui.win.action_widgets[1].click()          # Manual Sub
    fn = obj.M.mode_store[:, 0].real / 2 / np.pi
    assert len(fn) == 2 and abs(fn[0] - 231.5) < 0.2 and abs(fn[1] - 42.42) < 0.1
    c.timer.stop()


def test_busy_blocks_reentry_and_close_aborts(gui):
    obj, ui = gui
    seen = []

    def policy(prompt, buttons):
        if not seen:
            seen.append(prompt)
            ui.win.action_widgets[0].click()  # re-entrant click while waiting: ignored
            assert not ui.win.action_widgets[0].isEnabled()
            ui.win.close()                     # closing the window aborts the action
        return buttons[0]
    obj.S.AutoSubLevel = 2
    c = Clicker(ui, policy)
    ui.win.action_widgets[0].click()
    assert seen and ui._closed
    c.timer.stop()
