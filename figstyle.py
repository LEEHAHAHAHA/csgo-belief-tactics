"""Publication style shared by the analysis figures and the review tool (Liberation Serif, embedded fonts, PDF + PNG)."""
from __future__ import annotations

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PAL = {"ally": "#2F5BC4", "enemy": "#D2404D", "third": "#2A9D8F", "fourth": "#C9A227", "neutral": "#7B8794", "ally_light": "#9DB4E0"}
_KIT = None


def _kit():
    """The repository's style kit (font/collision checks) when available; the tool also runs without it."""
    global _KIT
    if _KIT is None:
        p = os.environ.get("STYLE_KIT_DIR", "")   # optional directory containing style_kit.py
        if p and os.path.exists(os.path.join(p, "style_kit.py")):
            sys.path.insert(0, os.path.abspath(p))
            import style_kit
            _KIT = style_kit
        else:
            _KIT = False
    return _KIT


def style(font_size=8):
    kit = _kit()
    if kit:
        kit.apply_publication_style(font_size=font_size, language="english")
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif"], "font.size": font_size, "axes.labelsize": font_size,
                         "axes.titlesize": font_size + 0.5, "xtick.labelsize": max(font_size - 1, 7), "ytick.labelsize": max(font_size - 1, 7),
                         "legend.fontsize": max(font_size - 1, 7), "axes.spines.right": False, "axes.spines.top": False,
                         "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.4, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "savefig.dpi": 300, "savefig.bbox": "tight", "mathtext.fontset": "custom", "mathtext.rm": "Liberation Serif",
                         "mathtext.it": "Liberation Serif:italic", "mathtext.bf": "Liberation Serif:bold", "mathtext.cal": "Liberation Serif", "mathtext.sf": "Liberation Serif", "mathtext.tt": "Liberation Serif"})


def save(fig, out_base, check=True):
    kit = _kit()
    os.makedirs(os.path.dirname(os.path.abspath(out_base)), exist_ok=True)
    if check:   # let matplotlib place labels inside the canvas before the collision check
        try:
            fig.set_layout_engine("constrained")
        except Exception:
            pass
        fig.canvas.draw()
    if kit:
        kit.assert_manuscript_fonts(fig)
        if check:
            kit.assert_no_text_collisions(fig)
            kit.assert_no_legend_reference_line_collisions(fig)
    fig.savefig(out_base + ".pdf")
    fig.savefig(out_base + ".png", dpi=200)
    plt.close(fig)
