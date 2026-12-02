"""Plain academic figure style shared by all figure scripts (serif text, black frames, greys + one accent).
Import after setting any script-specific rcParams: `from thesis_style import apply, PAL; apply()`."""
import matplotlib.pyplot as plt
from cycler import cycler

INK, DARK, MID, LIGHT, PALE, ACCENT = "#000000", "#3a3a3a", "#7f7f7f", "#b5b5b5", "#e3e3e3", "#9b1c1c"
PAL = [DARK, LIGHT, ACCENT, MID, PALE, "#5b5b5b", "#d0d0d0", INK]


def apply():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "mathtext.fontset": "stix",
        "font.size": 10, "axes.titlesize": 10, "axes.titleweight": "normal", "axes.labelsize": 10,
        "axes.spines.top": True, "axes.spines.right": True, "axes.edgecolor": INK, "axes.linewidth": 0.8,
        "axes.grid": False, "axes.prop_cycle": cycler(color=PAL),
        "xtick.direction": "in", "ytick.direction": "in", "xtick.color": INK, "ytick.color": INK,
        "patch.force_edgecolor": True, "patch.edgecolor": INK, "patch.linewidth": 0.6,
        "legend.frameon": True, "legend.fancybox": False, "legend.edgecolor": INK, "legend.framealpha": 1.0,
        "lines.linewidth": 1.2, "savefig.facecolor": "white",
    })


def _darken(fig, scale=1.2):
    """Make every label in the figure larger and fully dark (light-grey text is hard to read in print)."""
    from matplotlib.colors import to_rgb
    from matplotlib.text import Text
    for t in fig.findobj(Text):
        if not t.get_text():
            continue
        t.set_fontsize(t.get_fontsize() * scale)
        r, g, b = to_rgb(t.get_color())
        lum = 0.299 * r + 0.587 * g + 0.114 * b
        if 0.2 < lum < 0.95:          # grey text -> black; keep white text on dark bars and keep red accents
            if not (r > 0.5 and g < 0.3 and b < 0.3):
                t.set_color("black")


def _patch_savefig():
    from matplotlib.figure import Figure
    if getattr(Figure.savefig, "_darkened", False):
        return
    orig = Figure.savefig

    def savefig(self, *a, **k):
        _darken(self)
        k.setdefault("bbox_inches", "tight")
        return orig(self, *a, **k)
    savefig._darkened = True
    Figure.savefig = savefig


_orig_apply = apply


def apply():  # noqa: F811 - extend apply() with the darker-text rule
    _orig_apply()
    _patch_savefig()
