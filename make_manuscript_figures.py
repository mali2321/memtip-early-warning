"""Figs. 2-4 of the paper with the method names used in the text. Usage: python make_manuscript_figures.py [output_v2]

Draws with make_paper_figures.py and make_paper_figures2.py, unchanged, and renames the labels before saving.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.text import Text  # noqa: E402
import make_paper_figures as f1  # noqa: E402
import make_paper_figures2 as f2  # noqa: E402

NAMES = {"DFA exponent (Livina-Lenton)": "DFA exponent", "PS exponent (Prettyman)": "Power-spectrum exponent",
         "Morr-Boers OU red noise": "Morr\u2013Boers", "Time-varying OU (lambda only)": "Time-varying OU ($\\lambda$ only)",
         "Time-varying fGn (H only)": "Time-varying fGn ($H$ only)", "MemTip full (adaptive)": "MemTip",
         "simulated, alpha 0.7, H 0.7": "simulated, $\\alpha=0.7$, $H=0.7$",
         "simulated, alpha 1, H 0.5": "simulated, $\\alpha=1$, $H=0.5$", "Abstention by recovery timescale": ""}
_save = Figure.savefig


def savefig(self, *a, **k):
    for t in self.findobj(Text):
        if t.get_text() in NAMES:
            t.set_text(NAMES[t.get_text()])
    for ax in self.axes:
        lab = [t.get_text() for t in ax.get_yticklabels()]
        if any(v in NAMES for v in lab):
            ax.set_yticks(ax.get_yticks(), [NAMES.get(v, v) for v in lab])
        if ax.get_xlabel() == "Worst false-alarm rate":
            ax.set_xlim(right=1.6)
    return _save(self, *a, **k)


Figure.savefig = savefig
if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "output_v2"
    f1.fig_abstention(out)
    f2.fig1_twin(out)
    f2.fig6_honesty(out)
