"""User-interaction layer for AMI.

The AMI algorithm never talks to a GUI toolkit directly; it calls the methods of
an :class:`AMIUI`.  This mirrors the MATLAB code, where buttons are created and
``waitfor`` blocks until one is clicked:

- :class:`AMIUI` - base class / headless default (prints to the console and
  answers prompts with ``input()``).
- :class:`ScriptedUI` - answers from a list or a callback, for automated tests
  and batch runs.
- ``sdynpy.modal.ami.gui.QtUI`` - the Qt GUI (same layout as the MATLAB figure).
"""

import re


class AMIAbort(Exception):
    """Raised to abort the current AMI action (the MATLAB code used error())."""


class AMIUI:
    """Base user interface.  Prompts are answered on the console."""

    def __init__(self):
        self.obj = None

    def attach(self, obj):
        """Called by AMIOBJ when the UI is attached."""
        self.obj = obj

    # ------------------------------------------------------------------ text
    def status(self, msg):
        """Show a short status message (MATLAB obj.V.displaytext)."""
        print(f'[AMI] {msg}')

    def log(self, msg=''):
        """Append a line to the message log (MATLAB ami_addMessage)."""
        print(msg)

    # --------------------------------------------------------------- prompts
    def ask(self, question, options):
        """Ask a question with button choices; return the chosen option label."""
        opts = '/'.join(options)
        while True:
            ans = input(f'{question} [{opts}]: ').strip()
            for o in options:
                if ans.lower() == o.lower() or (ans and o.lower().startswith(ans.lower())):
                    return o

    def get_text(self, prompt, default=''):
        """Ask for a line of text (MATLAB edit uicontrol).  None if cancelled."""
        ans = input(f'{prompt} [{default}]: ').strip()
        return ans or default

    def get_values(self, title, prompts, defaults):
        """Ask for several values at once (MATLAB inputdlg).  None if cancelled."""
        return [self.get_text(p, d) for p, d in zip(prompts, defaults)]

    def pick_band(self, prompt):
        """Let the user pick two frequencies (plot units) on the composite plot
        (MATLAB ginput(2)).  Return (f1, f2) or None if cancelled."""
        ans = self.get_text(prompt + ' Enter two frequencies, e.g. 600,675')
        vals = parse_numbers(ans)
        return (vals[0], vals[-1]) if len(vals) >= 2 else None

    # ------------------------------------------------------------- plotting
    def plot_main(self, plot_what, fit_band, ptype):
        """Update the main composite + Nyquist plots (AMIG_MainPlot)."""

    def plot_convergence(self, wn_conv, z_conv):
        """Isolation convergence figure."""

    def new_figure(self, name):
        """Return a new matplotlib Figure for an auxiliary window, or None."""
        return None

    def show_figure(self, fig):
        """Display a figure returned by new_figure."""

    def process_events(self):
        """Let the GUI repaint (MATLAB drawnow)."""

    def finished(self):
        """Called when the user selects AMI-Menu > Finished."""


class ScriptedUI(AMIUI):
    """UI that answers prompts from a script, for testing and batch runs.

    Parameters
    ----------
    answers : list or callable, optional
        A list of answers consumed in order, or a function
        ``f(kind, prompt, options) -> answer`` where kind is 'ask', 'text',
        'values' or 'band'.  Answers to ``ask`` are option labels
        (case-insensitive), to ``pick_band`` a (f1, f2) tuple, to
        ``get_values`` a list of strings.
    default : callable, optional
        Fallback used when the answer list is exhausted.  If None, running out
        of answers raises AMIAbort.
    render : bool
        If True, plots are drawn on off-screen matplotlib figures so that the
        plotting code is exercised.
    verbose : bool
        Print status and log messages.
    """

    def __init__(self, answers=None, default=None, render=False, verbose=False):
        super().__init__()
        self._answers = list(answers) if isinstance(answers, (list, tuple)) else []
        self._callback = answers if callable(answers) else None
        self._default = default
        self.render = render
        self.verbose = verbose
        self.statuses = []
        self.messages = []
        self.prompts = []
        self.figures = {}

    def _next(self, kind, prompt, options=None):
        self.prompts.append((kind, prompt, options))
        if self._callback is not None:
            return self._callback(kind, prompt, options)
        if self._answers:
            return self._answers.pop(0)
        if self._default is not None:
            return self._default(kind, prompt, options)
        raise AMIAbort(f'ScriptedUI ran out of answers at {kind}: {prompt}')

    def status(self, msg):
        self.statuses.append(msg)
        if self.verbose:
            print(f'[AMI] {msg}')

    def log(self, msg=''):
        self.messages.append(msg)
        if self.verbose:
            print(msg)

    def ask(self, question, options):
        ans = self._next('ask', question, options)
        for o in options:
            if str(ans).lower() == o.lower():
                return o
        raise AMIAbort(f'Scripted answer {ans!r} is not one of {options} for: {question}')

    def get_text(self, prompt, default=''):
        return self._next('text', prompt)

    def get_values(self, title, prompts, defaults):
        return self._next('values', title, prompts)

    def pick_band(self, prompt):
        return self._next('band', prompt)

    def _fig(self, name):
        from matplotlib.figure import Figure
        if name not in self.figures:
            self.figures[name] = Figure(figsize=(12, 6))
        return self.figures[name]

    def plot_main(self, plot_what, fit_band, ptype):
        if self.render:
            from . import plotting
            fig = self._fig('main')
            if not fig.axes:
                fig.add_subplot(1, 2, 1)
                fig.add_subplot(1, 2, 2)
            plotting.main_plot(fig.axes[0], fig.axes[1], self.obj, plot_what, fit_band, ptype)

    def plot_convergence(self, wn_conv, z_conv):
        if self.render:
            from . import plotting
            plotting.convergence_plot(self._fig('convergence'), wn_conv, z_conv,
                                      self.obj.S.FreqScale)

    def new_figure(self, name):
        if self.render:
            from matplotlib.figure import Figure
            fig = Figure(figsize=(10, 5))
            self.figures[name] = fig
            return fig
        return None


def parse_numbers(text):
    """Parse numbers from user text such as '600,675', '[1 5 8]' or '2:4'.

    Ranges a:b (inclusive, integer) are expanded."""
    if text is None:
        return []
    out = []
    num = r'[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?'
    for tok in re.finditer(rf'({num})\s*:\s*({num})|({num})', str(text)):
        if tok.group(3) is not None:
            out.append(float(tok.group(3)))
        else:
            a, b = int(float(tok.group(1))), int(float(tok.group(2)))
            out.extend(float(v) for v in range(a, b + 1))
    return out
