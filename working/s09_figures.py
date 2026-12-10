"""Figures 1-4 and the supplementary figures of Supplemental Digital Content 1, from the aggregate tables only.

Run (it reads only the aggregate tables of AGG_DIR and writes under OUT_ROOT, see display.py):
    PYTHONDONTWRITEBYTECODE=1 python s09_figures.py

Figures (id, target and number). figstyle.save_all writes <id>.pdf, .png, .eps and .tif (for a main figure those of
each of its two parts, <id>_a and <id>_b); display.write_fragment writes the legend fragment <id>.md and the row of
figures_index.csv. The main figures show the two outcomes of the main text (display.MAIN_OUTCOMES: HbA1c, then glucose)
with equal weight, each outcome as a part of a figure or as a figure of its own, in the main style
of figstyle; the supplementary figures show both outcomes in display.OUTCOMES order
(HbA1c first). A part of a main figure is one panel in a file of its own and carries no title, panel letter or figure
number inside the image: an axis label names its outcome (in a flow part, the boxes name its blood test). A
supplementary figure is one image, and each of its panels carries its letter in bold and a title (figstyle.panel_title):
  flow                      main 1  flow of participants, two files with one legend: A, HbA1c; B, glucose:
                                    cohort_flow.csv, with the two raw first-visit rows of cohort_checks.csv above
                                    dev_persons
  roc_calibration           main 2  HbA1c, KN_PRIMARY, two files with one legend: A, ROC curves with the rule points
                                    (roc_points.csv, roc_points_lr.csv, comparators_alert.csv, performance.csv,
                                    model_comparison.csv); B, calibration by decile with the histogram of predicted
                                    risk (calibration_bins.csv, prediction_histogram.csv, calibration.csv)
  roc_calibration_glucose   main 3  as Figure 2, for fasting glucose in KN_PRIMARY
  subgroups                 main 4  KN_PRIMARY: AUROC by age group, sex and survey period (subgroups.csv), two files
                                    with one legend: A, HbA1c; B, fasting glucose
  roc_calibration_dev_test  si 1    as Figure 2 for both outcomes in one file, development test set (and the O:E by the
                                    day of the index urinalysis, sensitivity.csv)
  decision_curves           si 2    net benefit in KN_PRIMARY and DEV_TEST, two rows of panels each: the ensemble and
                                    LR11 curves with the three fixed ensemble alerts, then the ensemble with the two
                                    rules (decision_curve.csv)
  shap_summary              si 3    mean absolute SHAP value of each input (shap_summary.csv)
  shap_levels               si 4    mean SHAP value at each input level (shap_by_level.csv)

Every figure gives its sample size, in the figure or in its legend. The
legends of Figures 2, 3, S1 and S2 print the people and point to the table with the events: beside a ROC panel, the
events would give counts of 1-9 from the curve within one panel, as (1 - sensitivity) x events.
Figure S2 has no ROC panel and takes the same form, so that the figures stay alike.

Nothing is computed beyond formatting, unit conversion and the rounding of drawn values: every number shown is a cell
of an aggregate table. Checks that stop the run: the trapezoid area of every plotted ROC curve lies within ROC_TOL of
its AUROC; a flow panel (Figure 1A and B) shows no count of 0-9, no count that follows by subtraction from the
others within it (the people of each development set without the panel's blood test, and the events and non-events of
the KNHANES adults with diagnosed or treated diabetes, or status unknown, included), nor do the two panels together
(the people of each development set with both blood tests), and every count equals its cell; every text of a flow
panel lies inside its box and no box, connector or text touches another; a count of a subgroup panel is shown only when
no count of the same column and subgroup variable is hidden; every histogram panel passes display.panel_heights (no
band of 1-9 people follows from the panel total, the ensemble n of performance.csv) and its bars are drawn at counts
rounded to 2 significant figures; the
calibration points and their limits are drawn rounded to 0.001 (at the decile sizes of this study, the Wilson limits
then no longer give each decile's n and events exactly); a fixed alert of decision_curve.csv is withheld at every
threshold probability or at none; figstyle.save_all (no transparency, black text, no overlapping or
clipped text, the display rules and the optional word checks of every visible string, and for a main figure its canvas,
Arial, text of at least 12 pt and lines of at least 1.5 pt, and no title, panel letter or figure number inside the
image). Blank and '<10' cells are unknown: they are left out or marked, never drawn as zero.
"""
import aggregate_guard  # noqa: F401  (first statement: refuses individual-level files, records the files opened)

import math
import re

import display as D
import figstyle as F

import numpy as np  # noqa: E402
from matplotlib import colors as mcolors  # noqa: E402
from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402
from matplotlib.legend_handler import HandlerTuple  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402

GE, TIMES = D.GE, D.TIMES
ROC_TOL = 0.002          # trapezoid area of the 0.005 grid against the AUROC
ROC_AREA = []            # (curve, |trapezoid area - AUROC|) of every plotted curve, for the summary line
CAL_STEP = 3             # decimals of the drawn observed proportions and their limits (see draw_calibration)
LR_DRAWN = ("LR_AGESEX_UGLU", "LR11")          # drawn under the ensemble, in this order
OUT_WORD = {"GLU": "glucose", "A1C": "HbA1c"}
OUTCOME_TEXT = {
    ("GLU", "DEV"): f"Same-day serum glucose {GE}{D.glucose_text(126)}",
    ("GLU", "KN"): f"Fasting glucose {GE}{D.glucose_text(126)}",
    ("A1C", "DEV"): f"Same-day HbA1c {GE}{D.hba1c_text(6.5)}",
    ("A1C", "KN"): f"HbA1c {GE}{D.hba1c_text(6.5)}",
}
GLU_THRESHOLD = f"glucose {GE}{D.glucose_text(126)}"
A1C_THRESHOLD = f"HbA1c {GE}{D.hba1c_text(6.5)}"
THRESHOLD = {"GLU": GLU_THRESHOLD, "A1C": A1C_THRESHOLD}
# the glucose of each source, a sentence of its own after a legend's outcome thresholds (every legend that shows the
# glucose outcome). A figure of one source says only that source's glucose
GLU_SOURCES = ("Glucose was same-day serum glucose in the hospital records, where fasting status was not recorded, and "
               "fasting glucose after a fast of at least 8 h in KNHANES.")
GLU_SOURCE = {"DEV": "Glucose is same-day serum glucose; fasting status was not recorded.",
              "KN": "In KNHANES, glucose was fasting glucose after a fast of at least 8 h."}
SUBGROUP_VARS = ("age_band", "sex", "period")
# figure numbers (index 'order'), by purpose; s10_supplement.FIGURES lists the
# supplementary ids in this order. Each main figure is saved as two parts (display.FIGURE_PARTS)
MAIN_ORDER = {"flow": 1, "roc_calibration": 2, "roc_calibration_glucose": 3, "subgroups": 4}
SI_ORDER = {"roc_calibration_dev_test": 1, "decision_curves": 2, "shap_summary": 3, "shap_levels": 4}
# the ROC and calibration figure of each outcome of the main text, in KN_PRIMARY: A, ROC; B, calibration
ROC_FIGURE = {"A1C": "roc_calibration", "GLU": "roc_calibration_glucose"}
# tables of s08 cited by the legends, as (target, number) of s08_tables.MAIN_ORDER / SI_ORDER (s08 is not imported):
# the models, and the number of people with the outcome,
# of both outcomes (Figures 2, 3, 4, S1 and S2), the alert rates of the rules and of the ensemble at their thresholds
# (Figures 2 and 3), the subgroup O:E of both outcomes (Figure 4) and the O:E by the day of the index urinalysis
# (Figure S1)
S08_TABLES = {"performance": ("main", 2), "comparators": ("main", 3), "subgroups": ("si", 10),
              "sensitivity_analyses": ("si", 11)}


def order_of(fig_id, target):
    return (MAIN_ORDER if target == "main" else SI_ORDER)[fig_id]


def figure_ref(fig_id, target):
    """'Figure 2', 'Figure S1'."""
    return D.label("figure", target, order_of(fig_id, target))


def table_ref(table_id, cited_from):
    """'Table 3'; a supplementary table as 'Table S11' from a figure of the supplement and as 'Table S10, Supplemental
    Digital Content 1' from a main figure (display.supplement_cite)."""
    target, number = S08_TABLES[table_id]
    text = D.label("table", target, number)
    return D.supplement_cite(text, cited_from) if target == "si" else text


def performance_ref(cited_from):
    """The table of the models and of the people and events of both outcomes: 'Table 2'."""
    return table_ref("performance", cited_from)


def people_text(sizes):
    """The people of one population, from {outcome: n}: '1,234 people', or for both outcomes 'HbA1c 1,234 people;
    glucose 5,678 people'."""
    if len(sizes) == 1:
        return f"{D.fmt_count(next(iter(sizes.values())))} people"
    return "; ".join(f"{OUT_WORD[o]} {D.fmt_count(n)} people" for o, n in sizes.items())


def events_pointer(outcomes, cited_from):
    """Where a legend that prints the people only (see the top of this file) sends the reader for the events: 'the
    number with the outcome is in Table 2', 'the numbers with the outcome are in Table 2'."""
    many = len(outcomes) > 1
    return (f"the number{'s' if many else ''} with the outcome {'are' if many else 'is'} in "
            f"{performance_ref(cited_from)}")


class Store:
    """Aggregate tables, each read once (display.read_table: cells as text, blank -> None, '<10' kept)."""

    def __init__(self):
        self.tables = {}

    def __call__(self, name):
        if name not in self.tables:
            self.tables[name] = D.read_table(name)
        return self.tables[name]


# ------------------------------------------------------------------------------------------------ cells and checks
def fval(cell):
    """Float of a cell for drawing; NaN when the cell is blank or masked (unknown, never zero)."""
    if D.is_blank(cell) or D.is_masked(cell):
        return math.nan
    return float(cell)


def column(rows, name):
    return np.array([fval(v) for v in rows[name]], float)


def source_of(dataset):
    return "DEV" if dataset.startswith("DEV") else "KN"


def trapezoid(x, y):
    """Area under the polyline through (x, y), taken in the order of x."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    o = np.argsort(x, kind="stable")
    x, y = x[o], y[o]
    return float(np.sum(np.diff(x) * (y[1:] + y[:-1]) / 2.0))


def check_roc_area(name, fpr, tpr, auroc, tol=ROC_TOL):
    """The trapezoid area of a plotted ROC curve lies within tol of the AUROC of its table
    (recorded for the summary)."""
    diff = abs(trapezoid(fpr, tpr) - auroc)
    ROC_AREA.append((name, diff))
    if not diff <= tol:
        raise AssertionError(f"{name}: the trapezoid area of the ROC grid differs from the AUROC by {diff:.5f} "
                             f"(tolerance {tol})")
    return diff


def showable(cell):
    """A count that a figure may show: a whole number of 10 or more."""
    c = D.count(cell) if not isinstance(cell, int) else cell
    return isinstance(c, int) and c >= 10


def pct_formatter(decimals=0):
    return FuncFormatter(lambda v, _pos: D.fmt(round(v * 100, 9), decimals))


def axis_count_formatter():
    """Tick labels of a count axis ('1', '100', '10,000'): axis positions, not counts of people."""
    return FuncFormatter(lambda v, _pos: f"{int(round(v)):,}" if v >= 1 else D.fmt(v, 0))


def _luminance(colour):
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in mcolors.to_rgb(colour)]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def ink(colour, contrast=3.0):
    """The colour, darkened in 5% steps until its contrast with white is at least `contrast` (lines and markers in
    the light dataset colours stay legible); colours that already reach it are returned unchanged."""
    rgb = mcolors.to_rgb(colour)
    for k in range(21):
        c = tuple(v * (1 - 0.05 * k) for v in rgb)
        if 1.05 / (_luminance(c) + 0.05) >= contrast:
            return mcolors.to_hex(c)
    return F.BLACK


def join_or(words):
    """'a', 'a or b', 'a, b, or c' (as display.join_and)."""
    words = [w for w in words if w]
    if len(words) <= 2:
        return " or ".join(words)
    return ", ".join(words[:-1]) + ", or " + words[-1]


def lower_first(s):
    """'Fasting glucose' -> 'fasting glucose'; a first word with a capital after its first letter
    ('HbA1c', 'KNHANES') is left as it is."""
    first = s.split(" ", 1)[0]
    return s if any(ch.isupper() for ch in first[1:]) else s[:1].lower() + s[1:]


def parts_of(fig_id, outcomes):
    """[(part, outcome)] of a figure saved as one file for each outcome (display.FIGURE_PARTS): the outcomes in the
    order given, the first as part 'a'. ValueError when the figure has no part for each outcome."""
    parts = D.FIGURE_PARTS.get(fig_id, ())
    if len(parts) != len(outcomes) or not parts:
        raise ValueError(f"figure {fig_id!r} has the parts {list(parts)}, not one for each of {list(outcomes)}")
    return list(zip(parts, outcomes))


def drawing_axes(fig, width_mm, height_mm):
    """Axes over the whole figure in millimetres (1 data unit = 1 mm), without axis lines or ticks."""
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlim(0, width_mm)
    ax.set_ylim(0, height_mm)
    return ax


def publish(fig, fig_id, target, order, title, legend, notes, sources):
    """Check and save a figure (figstyle.save_all) and write its legend fragment and index row. `fig` is the figure,
    or {part: figure} for a figure saved as separate files (display.FIGURE_PARTS), which has one legend and one row.
    The title, legend and notes are checked first, so that a text the fragment would refuse leaves no image without
    its legend. A main figure is made, drawn and published inside its figstyle.main_style() block."""
    for text, where in [(title, "title"), (legend, "legend")] + [(n, "note") for n in notes]:
        D.check_text(text, f"{fig_id} {where}")
        D.check_words(text, f"{fig_id} {where}")
        D.check_legend(text, f"{fig_id} {where}")
    paths = []
    for part, f in (fig if isinstance(fig, dict) else {None: fig}).items():
        F.assert_opaque(f)
        paths += F.save_all(f, D.figure_base(fig_id, target, part))
        plt.close(f)
    D.write_fragment("figure", fig_id, title, legend, notes, list(dict.fromkeys(sources)), target=target,
                     order=order, files=paths)
    return f"{D.label('figure', target, order)} ({fig_id})"


# ============================================================================================ Figure 1: flow
class FlowError(ValueError):
    """A flow figure cannot be drawn from cohort_flow.csv without showing a small count, or the table does not add
    up."""


class FlowSizes:
    """The sizes of a flow figure: millimetres, with text and lines in points. The room inside and between the boxes
    grows with the text; `width`, the columns and `split_stem` (one line of the split note, or two) are set for each
    figure, since 12 pt fits fewer words in a box of the main figure's canvas than 7 pt does at 174 mm."""

    def __init__(self, width, max_height, fs, head_fs, lw, heavy_lw, dev_right, kn_left, col_gap, kn_excl, split_stem):
        k = fs / 7.0
        self.width, self.max_height = width, max_height     # canvas
        self.fs, self.head_fs = fs, head_fs                 # box text, stream headers
        self.lw, self.heavy_lw = lw, heavy_lw               # lines; the outline of the KN_PRIMARY box
        self.line_mm = fs * 1.32 / 72 * 25.4                # line pitch inside a box
        self.base_mm = 0.36 * fs / 72 * 25.4                # baseline below the centre of a line
        self.pad_x, self.pad_y = 1.3 * k, 1.1 * k           # room inside a box
        self.count_gap = 1.5 * k                            # least room between a label and its count
        self.rounding = 0.7 * k                             # corners of a box
        self.ex_margin = 1.4 * k                            # least room from an exclusion box to the boxes around it
        self.arrow_min = 3.6 * k                            # least length of an arrow between two boxes
        self.arrow_head = 5.5 * k                           # arrow head (matplotlib's mutation scale)
        self.split_stem = split_stem                        # development split: stem to the branch line
        self.split_gap = split_stem + 4.5 * k               # development split: whole gap
        self.note_dx = 1.3 * k                              # split note to the stem
        self.set_gap = 5.0 * k                              # training or test set to its people with the outcome's test
        self.head_gap = 2.4 * k                             # stream header to the first box
        self.left, self.right = 0.4, width - 0.4            # outer edges of the two streams
        self.dev_right, self.kn_left = dev_right, kn_left   # inner edges of the two streams
        self.col_gap, self.kn_excl = col_gap, kn_excl       # main to exclusion column; KNHANES exclusion column


# 'si' is the size of a flow figure in the supplementary style (none is drawn); the two parts of Figure 1 have the
# 'flow' canvas of figstyle, since 12 pt cannot fit in 180 mm
FLOW_SIZES = {"si": FlowSizes(F.DOUBLE_MM, F.MAX_HEIGHT_MM, 7.0, 7.5, 0.6, 1.1, 88.0, 91.0, 4.0, 38.0, 5.0),
              "main": FlowSizes(*F.MAIN_CANVAS["flow"], F.MAIN_TEXT_PT, F.MAIN_TEXT_PT, F.MAIN_LINE_PT, 3.0, 130.0,
                                135.5, 6.0, 56.0, 14.0)}
RAW_ITEMS = ("raw first-visit persons", "raw first-visit persons not in the processed file",
             "persons without a raw first-visit record")
DEV_CHAIN = ("dev_persons", "dev_period", "dev_blood_day", "dev_adult", "dev_union_lab", "dev_union_inputs")
KN_CHAIN = ("kn_records", "kn_adult", "kn_inputs", "kn_not_pregnant")
# box text of each step (written for this figure; a key not listed takes its label from cohort_flow.csv, through
# own_terms)
STEP_TEXT = {
    "raw": "People with a first urinalysis in the hospital records",
    "dev_persons": "First urinalysis with a blood test within 365 days",
    "dev_blood_day": "Blood test on the day of the urinalysis",
    "dev_adult": "Aged 19-110 years at the urinalysis",
    "dev_union_lab": "Same-day serum glucose or HbA1c",
    "dev_union_inputs": "Development cohort: all 11 inputs recorded",
    "UNION_DEV_TRAIN": "Training set",
    "UNION_DEV_TEST": "Test set",
    "GLU_DEV": "Same-day serum glucose",
    "A1C_DEV": "Same-day HbA1c",
    "kn_adult": "Aged 19 years or older",
    "kn_inputs": "All 11 inputs recorded",
    "kn_not_pregnant": "Eligible adults: not pregnant",
    "kn_glu_sample": f"Fasting glucose, fast {GE}8 h",
    "kn_a1c_sample": "HbA1c measured",
}
# exclusion text of a step without reason rows
NONE_TEXT = {
    # The raw first-visit people missing from the processed file had no blood test within 365 days of the first
    # urinalysis: no blood test at all, or only one more than 365 days away; together they make up the count of
    # cohort_checks.csv.
    "raw": "No blood test within 365 days of the first urinalysis",
    "dev_blood_day": "No blood test on the day of the urinalysis",
    "dev_union_lab": "No same-day serum glucose or HbA1c",
}
REASON_TEXT = {
    "dev_union_missing_dipstick": "One or more dipstick results missing",
    "kn_missing_dipstick": "One or more dipstick results missing",
    "kn_pregnant_unknown": "Pregnancy status unknown",
    "kn_glu_fast_missing": "Fasting time not recorded",
    "kn_glu_fast_lt8": "Fasted <8 h",
    "kn_glu_value_missing": "Glucose not measured",
}
# one line for the reasons of a step when one of them is masked (otherwise their labels joined)
MERGED_TEXT = {
    "dev_period": "Urinalysis outside the study period or its date not readable",
    "dev_union_inputs": "Sex not recorded or one or more dipstick results missing",
    "kn_adult": "Aged under 19 years or age not recorded",
    "kn_inputs": "Sex not recorded or one or more dipstick results missing",
    "kn_not_pregnant": "Pregnant or pregnancy status unknown",
    "kn_glu_sample": f"No glucose after a fast of {GE}8 h",
    "kn_glu_primary": "Diagnosed or treated diabetes, or status unknown",
    "kn_a1c_primary": "Diagnosed or treated diabetes, or status unknown",
}
MONTHS = ("January|February|March|April|May|June|July|August|September|October|November|December")
KEEP_TOGETHER = (re.compile(rf"\b(\d{{1,2}}) ({MONTHS}) (\d{{4}})\b"), re.compile(rf"\b({MONTHS}) (\d{{4}})\b"),
                 re.compile(rf"\b({MONTHS}) (\d{{1,2}},) (\d{{4}})\b"),   # the comma in a group: wrap() keeps groups
                 re.compile(r"(\d) (h|years|days|mmol/L|mmol/mol)\b"))
# a date of cohort_flow.csv ('14 August 2025') as the figure writes it, month first ('August 14, 2025')
DAY_FIRST_DATE = re.compile(rf"\b(\d{{1,2}}) ({MONTHS}) (\d{{4}})\b")
NBSP = "\x1f"     # stands for a space that a line must not break at, while wrapping only
# reasons shown as one count (Figure 1: the age exclusion is one box)
SINGLE_LINE = {"dev_adult"}
SPLIT_NOTE = "Random split by person, stratified by outcome category"
DEV_HEADER = "Development: hospital records"
KN_HEADER = "External validation: KNHANES"
BOX_STYLES = {
    "step": dict(face="#FFFFFF", edge=F.BLACK),
    "excl": dict(face="#FFFFFF", edge=F.GREY),
    "dev_train": dict(face="#EDEDED", edge=F.BLACK),
    "dev_test": dict(face=F.tint(F.DATASET_COLOURS["DEV_TEST"], 0.8), edge=F.BLACK),
    "kn_all": dict(face=F.tint(F.DATASET_COLOURS["KN_ALL"], 0.75), edge=F.BLACK),
    "kn_primary": dict(face=F.tint(F.DATASET_COLOURS["KN_PRIMARY"], 0.8), edge=F.BLACK, heavy=True),
}


class Box:
    """One box of a flow figure. items: ('c', text) centred and wrapped, ('n', text) centred and never wrapped (a
    count), ('p', label, count) label on the left and count on the right of the label's last line (a wrapped label
    reads on to its count), ('l', text) on the left. cells: the counts it shows, as (text shown, table, row, column),
    for the number check."""

    def __init__(self, items, style, cells=()):
        self.items, self.style, self.cells = list(items), style, list(cells)
        self.lines, self.min_height = [], 0.0
        self.x0 = self.x1 = self.y0 = self.y1 = None
        self.patch, self.texts, self.sizes = None, [], None

    def layout(self, measure, x0, x1):
        self.x0, self.x1, self.sizes = x0, x1, measure.sizes
        inner = x1 - x0 - 2 * self.sizes.pad_x
        lines = []
        for it in self.items:
            if it[0] == "n":
                lines.append(("c", it[1], None))
            elif it[0] in ("c", "l"):
                lines += [(it[0], s, None) for s in measure.wrap(it[1], inner)]
            else:
                parts = measure.wrap(it[1], inner - measure.width(it[2]) - self.sizes.count_gap)
                lines += [("l", s, None) for s in parts[:-1]]
                lines.append(("p", parts[-1], it[2]))
        self.lines = lines
        return self

    @property
    def natural_height(self):
        return len(self.lines) * self.sizes.line_mm + 2 * self.sizes.pad_y

    @property
    def height(self):
        return max(self.natural_height, self.min_height)

    @property
    def xc(self):
        return (self.x0 + self.x1) / 2

    def draw(self, ax, y_top):
        self.y1, self.y0 = y_top, y_top - self.height
        st, sz = BOX_STYLES[self.style], self.sizes
        self.patch = FancyBboxPatch((self.x0, self.y0), self.x1 - self.x0, self.height,
                                    boxstyle=f"round,pad=0,rounding_size={sz.rounding}", facecolor=st["face"],
                                    edgecolor=st["edge"], linewidth=sz.heavy_lw if st.get("heavy") else sz.lw, zorder=2)
        ax.add_patch(self.patch)
        top = y_top - (self.height - self.natural_height) / 2 - sz.pad_y
        kw = dict(fontsize=sz.fs, va="baseline", zorder=3)
        for i, (kind, left, right) in enumerate(self.lines):
            yb = top - (i + 0.5) * sz.line_mm - sz.base_mm
            if kind == "c":
                self.texts.append(ax.text(self.xc, yb, left, ha="center", **kw))
            else:
                self.texts.append(ax.text(self.x0 + sz.pad_x, yb, left, ha="left", **kw))
            if right:
                self.texts.append(ax.text(self.x1 - sz.pad_x, yb, right, ha="right", **kw))
        return self


class Measure:
    """Widths of texts (millimetres) at the figure's resolution, and greedy word wrapping to a width. `sizes`: the
    FlowSizes of the figure (the boxes laid out with it take theirs from it)."""

    def __init__(self, fig, sizes=FLOW_SIZES["si"]):
        self.fig, self.sizes, self.size, self.cache = fig, sizes, sizes.fs, {}
        self.renderer = fig.canvas.get_renderer()

    def width(self, s, weight="normal"):
        key = (s, weight)
        if key not in self.cache:
            w, _h, _d = self.renderer.get_text_width_height_descent(
                s, FontProperties(size=self.size, weight=weight), ismath=False)
            self.cache[key] = w / self.fig.dpi * 25.4
        return self.cache[key]

    def wrap(self, text, width, balance=True):
        """Lines of at most `width` mm (a single word wider than that stays whole); a date such as '14 August
        2025' and a number with its unit ('8 h', '365 days') are never broken. Text that needs two lines is
        broken where the longer line is shortest (balance=True), so no line holds a single trailing word."""
        text = str(text)
        for rx in KEEP_TOGETHER:
            text = rx.sub(lambda m: NBSP.join(m.groups()), text)
        words = [w for w in text.split(" ") if w]
        lines, cur = [], ""
        for word in words:
            cand = f"{cur} {word}" if cur else word
            if cur and self.width(cand.replace(NBSP, " ")) > width:
                lines.append(cur)
                cur = word
            else:
                cur = cand
        lines = lines + [cur] if cur else lines
        if balance and len(lines) == 2:
            best = None
            for i in range(1, len(words)):
                a, b = " ".join(words[:i]), " ".join(words[i:])
                wa, wb = self.width(a.replace(NBSP, " ")), self.width(b.replace(NBSP, " "))
                if max(wa, wb) <= width and (best is None or max(wa, wb) < best[0]):
                    best = (max(wa, wb), [a, b])
            if best:
                lines = best[1]
        return [s.replace(NBSP, " ") for s in lines]


def _int_count(row, col, what):
    c = D.count(row[col])
    if not isinstance(c, int):
        raise FlowError(f"{row['key']}: {col} is {'masked' if c == D.MASKED else 'blank'} ({what})")
    return c


def _shown(n, where):
    """A count shown in a flow figure: a whole number of 10 or more."""
    if not (isinstance(n, int) and n >= 10):
        raise FlowError(f"{where}: the flow figure would show the count {D.fmt_count(n)}")
    return D.fmt_count(n)


def own_terms(label):
    """A cohort_flow.csv label in this figure's words: 'Urine test ...' -> 'Urinalysis ...', 'Urine-test date ...' ->
    'Date of the urinalysis ...', 'Persons' -> 'People' (the dates and counts stay those of the table; a date is
    written month first, '14 August 2025' -> 'August 14, 2025'). FlowError for a label that would still say 'urine
    test' or 'dipstick field missing': it needs a text in this file."""
    text = re.sub(r"^Urine-test date\b", "Date of the urinalysis", str(label))
    text = re.sub(r"^Urine test\b", "Urinalysis", text)
    text = re.sub(r"\bPersons\b", "People", re.sub(r"\bpersons\b", "people", text))
    text = DAY_FIRST_DATE.sub(r"\2 \1, \3", text)
    if re.search(r"(?i)urine[- ]test|dipstick field missing", text):
        raise FlowError(f"cohort_flow.csv label {label!r} has no wording for the flow figures")
    return text


def step_label(key, row):
    return STEP_TEXT.get(key) or own_terms(row["label"])


def age_exclusion_text(reasons):
    """One line for the age exclusion: the age reasons with persons, in words."""
    has = {r["key"]: (D.count(r["n"]) == D.MASKED or (isinstance(D.count(r["n"]), int) and D.count(r["n"]) > 0))
           for r in reasons}
    under, over, missing = has.get("dev_age_under19"), has.get("dev_age_over110"), has.get("dev_age_missing")
    if under and over:
        text = D.FLOW_LABELS["dev_adult_excluded"]
    elif under:
        text = "Aged <19 years"
    elif over:
        text = "Aged >110 years"
    else:
        text = ""
    if missing:
        text = f"{text}, or age not recorded" if text else "Age not recorded"
    return text or None


def exclusion_box(step, reasons):
    """Exclusion box between `step` and its parent ('Excluded' and the count, then the reasons), or None when the
    step removes no one. A reason with no persons is left out; when a reason is masked or 1-9 (or the step is in
    SINGLE_LINE) the reasons are named on one line under the step's own count, so no masked count follows by
    subtraction."""
    key = step["key"]
    total = _int_count(step, "excluded", "exclusions of the step")
    if total == 0:
        return None
    text_total = _shown(total, f"{key} excluded")
    cells = [(text_total, "cohort_flow.csv", key, "excluded")]
    parts = []
    for r in reasons:
        c = D.count(r["n"])
        if c is None:
            raise FlowError(f"{r['key']}: blank reason count")
        if c != 0:
            parts.append((r, c))
    small = [r["key"] for r, c in parts if c == D.MASKED or c <= 9]
    known = sum(c for _, c in parts if isinstance(c, int))
    k_masked = sum(1 for _, c in parts if c == D.MASKED)
    if parts and not (known + k_masked <= total <= known + 9 * k_masked):
        raise FlowError(f"{key}: the reasons do not add up to the step's exclusions")
    items = [("p", "Excluded", text_total)]
    labels = [REASON_TEXT.get(r["key"]) or own_terms(r["label"]) for r, _ in parts]
    if not parts:
        if key not in NONE_TEXT:
            raise FlowError(f"{key}: no reason rows and no text for its exclusions")
        items.append(("l", NONE_TEXT[key]))
    elif key in SINGLE_LINE or small or len(parts) == 1:
        text = age_exclusion_text(reasons) if key == "dev_adult" else None
        if not text and len(labels) == 1:
            text = labels[0]
        text = text or MERGED_TEXT.get(key) or join_or([labels[0]] + [lower_first(s) for s in labels[1:]])
        items.append(("l", text))
    else:
        for (r, c), label in zip(parts, labels):
            shown = _shown(c, r["key"])
            items.append(("p", label, shown))
            cells.append((shown, "cohort_flow.csv", r["key"], "n"))
    return Box(items, "excl", cells)


def flow_model(flow, checks, outcome):
    """Boxes of the flow panel of one outcome (Figure 1A, HbA1c; Figure 1B, glucose) from cohort_flow.csv and
    cohort_checks.csv (no drawing). The development stream runs to the development cohort and its random split (made
    on the whole cohort), then shows the people of each set with the outcome's blood test; the KNHANES stream runs to
    the eligible adults, then shows the outcome's branch. Raises FlowError when the table does not add up or when a box
    would show a count of 0-9 or a count that follows from the others of the panel.

    Returns a dict: dev (main boxes), dev_excl (exclusion box or None after each main box but the last), dev_split
    (training, test), dev_sets (the outcome's box under the training set, under the test set), kn, kn_excl, kn_sub
    [sample exclusion, sample box, primary exclusion, primary box] of the outcome, outcome, raw (whether the raw
    first-visit rows are drawn), notes (printed when the run ends)."""
    records = flow.to_dict("records")
    rows = {r["key"]: r for r in records}
    s = outcome.lower()                                 # the outcome in the step keys: 'glu', 'a1c'
    finals = [f"{o}_{d}" for o in ("UNION", outcome) for d in ("DEV_TRAIN", "DEV_TEST")]
    finals += [f"{outcome}_{d}" for d in ("KN_ALL", "KN_PRIMARY")]
    subs = [f"kn_{s}_{x}" for x in ("sample", "primary")]
    missing = [k for k in DEV_CHAIN + KN_CHAIN + tuple(finals) + tuple(subs) + (f"dev_{s}_inputs",) if k not in rows]
    if missing:
        raise FlowError(f"cohort_flow.csv lacks the rows {missing}")
    reasons = {}
    for r in records:
        if r["kind"] == "reason":
            reasons.setdefault(r["parent"], []).append(r)
    n = {k: _int_count(r, "n", "persons") for k, r in rows.items() if r["kind"] != "reason"}
    notes = []

    def follows(key, parent):
        """The step removes parent n - its n persons, as its excluded cell says."""
        ex = _int_count(rows[key], "excluded", "exclusions")
        if n[parent] - n[key] != ex or ex < 0:
            raise FlowError(f"{key}: n does not follow from {parent} and the exclusions")

    for chain in (DEV_CHAIN, KN_CHAIN):
        for parent, key in zip(chain, chain[1:]):
            if rows[key]["parent"] != parent:
                raise FlowError(f"{key}: parent {rows[key]['parent']!r}, expected {parent!r}")
            follows(key, parent)

    def step_box(key, label, style="step", extra=(), events=False):
        """Main box of a step or analysis population: its label, n and (events=True) the events."""
        shown = _shown(n[key], key)
        items = [("c", label)] + [("c", e) for e in extra] + [("n", f"n = {shown}")]
        cells = [(shown, "cohort_flow.csv", key, "n")]
        if events:
            ev = _int_count(rows[key], "events", "events")
            shown_ev = _shown(ev, f"{key} events")
            _shown(n[key] - ev, f"{key} persons without the outcome")
            items.append(("n", f"events = {shown_ev}"))
            cells.append((shown_ev, "cohort_flow.csv", key, "events"))
        return Box(items, style, cells)

    # development: raw first-visit rows (cohort_checks.csv) above dev_persons, when they add up
    raw = _raw_rows(checks, n["dev_persons"], notes)
    dev, dev_excl = [], []
    if raw:
        raw_n, out_n = raw
        shown = _shown(raw_n, "raw first-visit persons")
        dev.append(Box([("c", STEP_TEXT["raw"]), ("n", f"n = {shown}")], "step",
                       [(shown, "cohort_checks.csv", RAW_ITEMS[0], "n")]))
        shown = _shown(out_n, "raw first-visit persons not in the processed file")
        dev_excl.append(Box([("p", "Excluded", shown), ("l", NONE_TEXT["raw"])], "excl",
                            [(shown, "cohort_checks.csv", RAW_ITEMS[1], "n")]))
    _chain_boxes(DEV_CHAIN, rows, reasons, n, dev, dev_excl, step_box)

    # training and test sets of the development cohort (the split of the whole cohort), then the people of each set
    # with the outcome's blood test. The panel of the other outcome shows its own people of each set: the people of a
    # set with both tests follow only from the two panels together (flow_pair_check)
    for o in ("UNION", outcome):
        for d in ("DEV_TRAIN", "DEV_TEST"):
            if rows[f"{o}_{d}"]["kind"] != "final":
                raise FlowError(f"{o}_{d} is not a final row")
    if n["UNION_DEV_TRAIN"] + n["UNION_DEV_TEST"] != n["dev_union_inputs"]:
        raise FlowError("training and test persons do not add up to the development cohort")
    inputs = f"dev_{s}_inputs"
    if n[f"{outcome}_DEV_TRAIN"] + n[f"{outcome}_DEV_TEST"] != n[inputs]:
        raise FlowError(f"the {outcome} training and test persons do not add up to {inputs}")
    split = [step_box(k, STEP_TEXT[k]) for k in ("UNION_DEV_TRAIN", "UNION_DEV_TEST")]
    sets = []
    for d, style in (("DEV_TRAIN", "dev_train"), ("DEV_TEST", "dev_test")):
        key = f"{outcome}_{d}"
        if not n[key] <= n[f"UNION_{d}"]:
            raise FlowError(f"{key}: more persons than its set")
        _shown(n[f"UNION_{d}"] - n[key], f"{key}: persons of the set without this outcome's test")
        sets.append(step_box(key, STEP_TEXT[f"{outcome}_DEV"], style=style, events=True))

    # KNHANES: the common chain, then the outcome's sample and its KN_PRIMARY adults
    kn, kn_excl = [], []
    _chain_boxes(KN_CHAIN, rows, reasons, n, kn, kn_excl, step_box)
    o = outcome
    sample, primary = f"kn_{s}_sample", f"kn_{s}_primary"
    if rows[sample]["parent"] != KN_CHAIN[-1] or rows[primary]["parent"] != sample:
        raise FlowError(f"{sample} / {primary}: unexpected parents")
    follows(sample, KN_CHAIN[-1])
    follows(primary, sample)
    if n[f"{o}_KN_ALL"] != n[sample] or n[f"{o}_KN_PRIMARY"] != n[primary]:
        raise FlowError(f"{o}: the KNHANES analysis populations differ from their steps")
    box_all = step_box(f"{o}_KN_ALL", step_label(sample, rows[sample]), style="kn_all",
                       extra=(D.FLOW_LABELS[f"{o}_KN_ALL"],), events=True)
    box_all.cells.append((D.fmt_count(n[sample]), "cohort_flow.csv", sample, "n"))
    box_pri = step_box(f"{o}_KN_PRIMARY", D.FLOW_LABELS[f"{o}_KN_PRIMARY"], style="kn_primary", events=True)
    box_pri.cells.append((D.fmt_count(n[primary]), "cohort_flow.csv", primary, "n"))
    # the two boxes also give the events and non-events of the adults left out between them (their n is shown)
    ev_all, ev_pri = (_int_count(rows[f"{o}_{d}"], "events", "events") for d in ("KN_ALL", "KN_PRIMARY"))
    _shown(ev_all - ev_pri, f"{o}: events of the adults with diagnosed or treated diabetes, or status unknown")
    _shown((n[f"{o}_KN_ALL"] - ev_all) - (n[f"{o}_KN_PRIMARY"] - ev_pri),
           f"{o}: adults with diagnosed or treated diabetes, or status unknown, without the outcome")
    kn_sub = [exclusion_box(rows[sample], reasons.get(sample, [])), box_all,
              exclusion_box(rows[primary], reasons.get(primary, [])), box_pri]
    return dict(dev=dev, dev_excl=dev_excl, dev_split=split, dev_sets=tuple(sets), kn=kn, kn_excl=kn_excl,
                kn_sub=kn_sub, outcome=outcome, raw=bool(raw), notes=notes)


def _chain_boxes(keys, rows, reasons, n, mains, excls, step_box):
    """Main and exclusion boxes of a chain of steps (appended to mains and excls). The first step has no exclusion
    box of its own; a later step that removes no one is named in its parent's box (both hold the same persons)."""
    for i, key in enumerate(keys):
        row = rows[key]
        if i and _int_count(row, "excluded", "exclusions") == 0:
            box = mains[-1]
            box.items.insert(sum(1 for it in box.items if it[0] == "c"), ("c", step_label(key, row)))
            box.cells.append((D.fmt_count(n[key]), "cohort_flow.csv", key, "n"))
            continue
        if i:
            excls.append(exclusion_box(row, reasons.get(key, [])))
        mains.append(step_box(key, step_label(key, row)))


def _raw_rows(checks, dev_persons, notes):
    """(raw first-visit persons, of them not in the processed file) from cohort_checks.csv when they lead exactly to
    dev_persons; None otherwise (the figure then starts at dev_persons, and a note says why)."""
    def item(text):
        r = D.select(checks, source="DEV", item=text)
        return D.count(r.iloc[0]["n"]) if len(r) == 1 else None

    raw, out, no_raw = (item(t) for t in RAW_ITEMS)
    if not (isinstance(raw, int) and isinstance(out, int) and raw >= 10 and out >= 10):
        notes.append("the raw first-visit rows of cohort_checks.csv are missing or masked: the flow figures start at "
                     "dev_persons")
        return None
    if raw - out != dev_persons or no_raw not in (0, None):
        notes.append("the raw first-visit rows of cohort_checks.csv do not lead exactly to dev_persons: the flow "
                     "figures start at dev_persons")
        return None
    return raw, out


def flow_cells_check(model, store):
    """Every count shown in a flow figure equals the cell it comes from and is drawn in its box."""
    flow = store("cohort_flow.csv")
    checks = store("cohort_checks.csv")
    boxes = _all_boxes(model)
    n_checked = 0
    for b in boxes:
        drawn = [t.get_text() for t in b.texts]
        for shown, table, key, col in b.cells:
            if table == "cohort_flow.csv":
                cell = D.one(flow, key=key)[col]
            else:
                cell = D.one(checks, source="DEV", item=key)[col]
            if D.fmt_count(cell) != shown:
                raise AssertionError(f"flow figure: {key} {col} shows {shown}, its cell holds {D.fmt_count(cell)}")
            if not any(shown in t.split() or t.endswith(" " + shown) or t == shown for t in drawn):
                raise AssertionError(f"flow figure: the count {shown} of {key} is not drawn in its box")
            n_checked += 1
    return n_checked


def _all_boxes(model):
    out = list(model["dev"]) + [b for b in model["dev_excl"] if b is not None] + list(model["dev_split"])
    out += list(model["dev_sets"])
    out += list(model["kn"]) + [b for b in model["kn_excl"] if b is not None]
    out += [b for b in model["kn_sub"] if b is not None]
    return out


def _segment_hits(p, q, box, inset=0.25):
    """True when the axis-parallel segment p-q passes through the inside of a box (touching an edge is allowed)."""
    x0, x1, y0, y1 = box.x0 + inset, box.x1 - inset, box.y0 + inset, box.y1 - inset
    (ax_, ay), (bx, by) = p, q
    if abs(ax_ - bx) < 1e-9:
        lo, hi = sorted((ay, by))
        return x0 < ax_ < x1 and lo < y1 and hi > y0
    lo, hi = sorted((ax_, bx))
    return y0 < ay < y1 and lo < x1 and hi > x0


def flow_layout_problems(fig, boxes, segments, free_texts):
    """A flow figure: texts outside their boxes, boxes that touch, connectors through boxes, free texts on boxes."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv = fig.axes[0].transData.inverted()
    out = []
    for b in boxes:
        for t in b.texts:
            if F.text_outside_box(t, b.patch, pad_pt=1.0):
                out.append(f"text {t.get_text()[:30]!r} runs outside its box")
    for i, a in enumerate(boxes):
        for b in boxes[i + 1:]:
            if a.x0 < b.x1 + 0.5 and b.x0 < a.x1 + 0.5 and a.y0 < b.y1 + 0.5 and b.y0 < a.y1 + 0.5:
                out.append(f"boxes {a.lines[0][1][:20]!r} and {b.lines[0][1][:20]!r} touch")
    for p, q in segments:
        for b in boxes:
            if _segment_hits(p, q, b):
                out.append(f"a connector passes through the box {b.lines[0][1][:24]!r}")
    for t in free_texts:
        e = t.get_window_extent(renderer)
        (x0, y0), (x1, y1) = inv.transform((e.x0, e.y0)), inv.transform((e.x1, e.y1))
        for b in boxes:
            if x0 < b.x1 + 0.4 and b.x0 < x1 + 0.4 and y0 < b.y1 + 0.4 and b.y0 < y1 + 0.4:
                out.append(f"text {t.get_text()[:24]!r} touches the box {b.lines[0][1][:24]!r}")
        for p, q in segments:
            if (min(p[0], q[0]) < x1 + 0.3 and max(p[0], q[0]) > x0 - 0.3 and min(p[1], q[1]) < y1 + 0.3
                    and max(p[1], q[1]) > y0 - 0.3):
                out.append(f"text {t.get_text()[:24]!r} touches a connector")
    return out


def draw_flow(model, sizes):
    """A flow figure in the sizes of `sizes` (FlowSizes) from the boxes of flow_model(): development stream (left) and
    KNHANES stream (right), each a column of main boxes with their exclusions to the right; below the random split of
    the development cohort, the box of the figure's outcome under each set."""
    W = sizes.width
    fig = F.new_figure(W, sizes.max_height, layout=None)
    ax = drawing_axes(fig, W, sizes.max_height)
    m = Measure(fig, sizes)
    dx0, dx1, kx0, kx1 = sizes.left, sizes.dev_right, sizes.kn_left, sizes.right
    ws = (dx1 - dx0 - sizes.col_gap) / 2             # development column width (main boxes, training, test)
    # KNHANES: the main column is wider than the exclusion column, so that its longer labels stay on one line
    wke = sizes.kn_excl                              # KNHANES exclusion column width
    wk = kx1 - kx0 - sizes.col_gap - wke             # KNHANES main column width
    dev_main, dev_ex = (dx0, dx0 + ws), (dx1 - ws, dx1)
    kn_main, kn_ex = (kx0, kx0 + wk), (kx1 - wke, kx1)

    dev, dev_excl = model["dev"], model["dev_excl"]
    # KNHANES: the common chain goes on to the outcome's sample and its KN_PRIMARY adults, with their exclusions
    e_sample, box_all, e_primary, box_pri = model["kn_sub"]
    kn, kn_excl = model["kn"] + [box_all, box_pri], model["kn_excl"] + [e_sample, e_primary]
    for b in dev:
        b.layout(m, *dev_main)
    for b in dev_excl:
        if b is not None:
            b.layout(m, *dev_ex)
    split, sets = model["dev_split"], model["dev_sets"]
    for (x0, x1), parent, b in zip((dev_main, dev_ex), split, sets):
        parent.layout(m, x0, x1)
        b.layout(m, x0, x1)
    for b in kn:
        b.layout(m, *kn_main)
    for b in kn_excl:
        if b is not None:
            b.layout(m, *kn_ex)
    # equal heights within a row
    for row in (list(split), list(sets)):
        h = max(b.natural_height for b in row)
        for b in row:
            b.min_height = h

    def gaps(excls):
        return [sizes.arrow_min if e is None else max(e.height + 2 * sizes.ex_margin, sizes.arrow_min) for e in excls]

    dev_gaps, kn_gaps = gaps(dev_excl), gaps(kn_excl)
    dev_h = (sum(b.height for b in dev) + sum(dev_gaps) + sizes.split_gap + split[0].height + sizes.set_gap
             + sets[0].height)
    kn_h = sum(b.height for b in kn) + sum(kn_gaps)
    head = 1.0 + sizes.head_fs / 72 * 25.4 * 1.15 + sizes.head_gap
    H = math.ceil(head + max(dev_h, kn_h) + 1.0)
    if H > sizes.max_height:
        raise FlowError(f"the flow figure needs {H} mm, more than {sizes.max_height:.0f} mm")
    # the shorter stream spreads its spare height over its gaps
    if dev_h < kn_h:
        dev_gaps = [g + (kn_h - dev_h) / len(dev_gaps) for g in dev_gaps]
    else:
        kn_gaps = [g + (dev_h - kn_h) / len(kn_gaps) for g in kn_gaps]
    fig.set_size_inches(W * F.MM, H * F.MM)
    ax.set_ylim(0, H)

    segments, free = [], []

    def line(points):
        xs, ys = zip(*points)
        ax.plot(xs, ys, color=F.BLACK, linewidth=sizes.lw, solid_capstyle="butt", zorder=1)
        segments.extend(zip(points[:-1], points[1:]))

    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), zorder=1,
                    arrowprops=dict(arrowstyle="-|>", color=F.BLACK, linewidth=sizes.lw, shrinkA=0, shrinkB=0,
                                    mutation_scale=sizes.arrow_head))
        segments.append(((x0, y0), (x1, y1)))

    def chain(mains, excls, gap_list, y):
        for i, b in enumerate(mains):
            b.draw(ax, y)
            if i < len(mains) - 1:
                nxt = b.y0 - gap_list[i]
                arrow(b.xc, b.y0, b.xc, nxt)
                e = excls[i]
                if e is not None:
                    ym = (b.y0 + nxt) / 2
                    e.draw(ax, ym + e.height / 2)
                    arrow(b.xc, ym, e.x0, ym)
                y = nxt
        return mains[-1]

    top = H - head
    free.append(ax.text(dx0, H - 1.0, DEV_HEADER, ha="left", va="top", fontsize=sizes.head_fs, fontweight="bold"))
    free.append(ax.text(kx0, H - 1.0, KN_HEADER, ha="left", va="top", fontsize=sizes.head_fs, fontweight="bold"))

    # development stream, its random split and the people of each set with the outcome's blood test
    cohort = chain(dev, dev_excl, dev_gaps, top)
    y_bar = cohort.y0 - sizes.split_stem
    line([(cohort.xc, cohort.y0), (cohort.xc, y_bar)])
    line([(split[0].xc, y_bar), (split[1].xc, y_bar)])
    y_split = cohort.y0 - sizes.split_gap
    for b in split:
        arrow(b.xc, y_bar, b.xc, y_split)
        b.draw(ax, y_split)
    x_note = cohort.xc + sizes.note_dx
    free.append(ax.text(x_note, (cohort.y0 + y_bar) / 2, "\n".join(m.wrap(SPLIT_NOTE, dx1 - x_note)), ha="left",
                        va="center", fontsize=sizes.fs))
    for parent, b in zip(split, sets):
        arrow(parent.xc, parent.y0, parent.xc, parent.y0 - sizes.set_gap)
        b.draw(ax, parent.y0 - sizes.set_gap)

    # KNHANES stream, down to the outcome's KN_PRIMARY adults
    chain(kn, kn_excl, kn_gaps, top)

    boxes = _all_boxes(model)
    problems = flow_layout_problems(fig, boxes, segments, free)
    if problems:
        raise AssertionError("flow figure layout: " + "; ".join(problems))
    return fig


# the people a flow figure follows below the random split, and in KNHANES
FLOW_TEST = {"A1C": "a same-day HbA1c result", "GLU": "a same-day serum glucose result"}
KN_RESULT = {"A1C": "an HbA1c result", "GLU": "a fasting glucose result"}


def kn_all_with_result(result):
    """The shaded KNHANES box of the flow: the eligible adults (the box 'Eligible adults') who have the measurement
    (`result`: 'an HbA1c result', or the results of the panels, each with its panel: 'an HbA1c result in A')."""
    return D.DATASET_LONG["KN_ALL"].replace("adults,", f"adults with {result},", 1)


# the boxes that do not depend on the outcome: the development stream down to the random split, and the KNHANES stream
# down to the eligible adults
FLOW_SHARED = ("dev", "dev_excl", "dev_split", "kn", "kn_excl")


def flow_pair_check(flow, outcomes):
    """The two flow panels of one figure, read together. Each development set holds the people with either blood test,
    so the people of a set with both tests follow from three counts that the panels show (the set, and its people with
    each test). FlowError when the counts do not add up or when that number is 0-9; returns the sets checked."""
    first, second = outcomes
    rows = {r["key"]: r for r in flow.to_dict("records")}
    sets = ("DEV_TRAIN", "DEV_TEST")
    for d in sets:
        union, a, b = (_int_count(rows[f"{o}_{d}"], "n", "persons") for o in ("UNION", first, second))
        if not max(a, b) <= union <= a + b:
            raise FlowError(f"{d}: the people with each blood test do not add up to the set")
        _shown(a + b - union, f"{d}: persons of the set with both blood tests (from the two panels together)")
    return sets


def figure_flow(store, outcomes, fig_id, target):
    """The flow figure (Figure 1), one file for each outcome with one legend: A, HbA1c; B, glucose. Each part is
    drawn by draw_flow from the boxes of its outcome (flow_model)."""
    flow, checks = store("cohort_flow.csv"), store("cohort_checks.csv")
    panels = parts_of(fig_id, outcomes)
    models = {o: flow_model(flow, checks, o) for o in outcomes}
    flow_pair_check(flow, outcomes)
    # the legend says that the panels are alike above the boxes of their outcome
    shown = [[[b.cells if b is not None else None for b in models[o][k]] for k in FLOW_SHARED] for o in outcomes]
    if any(s != shown[0] for s in shown[1:]):
        raise FlowError("the flow panels differ above the boxes of their outcome")
    lab = {o: D.panel_label(part) for part, o in panels}
    title = ("Flow of participants through the development and external validation data for the outcomes "
             + D.join_and([THRESHOLD[o] for o in outcomes]))
    per_panel = " ".join(f"{lab[o]}, Flow for the outcome {THRESHOLD[o]}." for o in outcomes)
    follows = D.join_and([f"{lab[o]} follows the people of each set with {FLOW_TEST[o]}" for o in outcomes])
    legend = (
        f"{per_panel}{' ' + GLU_SOURCES if 'GLU' in outcomes else ''} In both panels: left, development data from "
        "the hospital records, where the development cohort was split at random by person "
        "into a training set (80%) and a test set (20%), stratified by the categories of glucose and HbA1c. The "
        f"split was made on the whole development cohort; below it, {follows}. Right, external validation data from "
        "KNHANES. In each box, n is the number of people and events is the number "
        "of people with the outcome of the panel; the number beside an exclusion is the number of people excluded. "
        "Exclusions were applied in "
        "the order shown, so each person is counted once in a panel. The boxes are the same in both panels down to "
        "the random split and, in KNHANES, down to the eligible adults; below them, the people of the two panels "
        "overlap.")
    # the tables and figures whose KNHANES results are for the adults of the box with a heavier outline
    for_these = D.join_labels([table_ref(t, target) for t in ("performance", "comparators")]
                              + [figure_ref(f, "main") for f in (*ROC_FIGURE.values(), "subgroups")])
    notes = ["People aged under 19 years and over 110 years are counted together.",
             f"Shaded boxes are the analysis populations: the people of the training and test sets with "
             f"{join_or([f'{FLOW_TEST[o]} in {lab[o]}' for o in outcomes])}; "
             f"{kn_all_with_result(join_or([f'{KN_RESULT[o]} in {lab[o]}' for o in outcomes]))}; and "
             f"{D.DATASET_LONG['KN_PRIMARY']}, in the box with a heavier outline (the KNHANES results of {for_these} "
             "are for these adults).",
             D.abbreviation_note("HbA1c", "KNHANES")]
    with F.style_for(target, canvas="flow"):
        figs, n_cells = {}, 0
        for part, outcome in panels:
            figs[part] = draw_flow(models[outcome], FLOW_SIZES[target])
            n_cells += flow_cells_check(models[outcome], store)
        label = publish(figs, fig_id, target, order_of(fig_id, target), title, legend, notes,
                        ["cohort_flow.csv", "cohort_checks.csv"])
    run_notes = [n for o in outcomes for n in models[o]["notes"]]
    return label, run_notes + [f"{figure_ref(fig_id, target)}: {n_cells} counts checked against their cells"]


# ================================================================================================ ROC and calibration
POINT_ORDER = ("RULE_AGE35", "ENS@MATCH_AGE35", "RULE_UGLU_TRACE", "ENS@MATCH_UGLU_TRACE")
HATCH = "//////"
# a band of 1-9 people: hatched in a supplementary figure; in a main figure a plain fill of its own, far from the
# shown bands also in grey scale, since no bar has an outline there and hatching of 1.5 pt would fill such a narrow bar
MASKED_BAR = {"si": dict(facecolor="#FFFFFF", edgecolor=F.GREY, linewidth=0.3, hatch=HATCH),
              "main": dict(facecolor="#404040", edgecolor="none", linewidth=0)}
MASKED_NOTE = {"si": "Hatched bars mark bands with 1-9 people, whose count is not shown.",
               "main": "Dark gray bars mark bands with 1-9 people, whose count is not shown."}


def point_style(strategy):
    """The marker of a strategy in a ROC panel, in the style in force: filled for a rule, open for the ensemble at the
    threshold set by that rule."""
    rule = F.RULE_MARKERS["AGE35" if strategy.endswith("AGE35") else "UGLU_TRACE"]
    if strategy.startswith("RULE"):
        return dict(marker=rule["marker"], markersize=F.line_pt(4.2 if strategy.endswith("AGE35") else 4.0, 7.5),
                    markerfacecolor=rule["color"], markeredgecolor=rule["color"], markeredgewidth=F.line_pt(0.6))
    return dict(marker=rule["marker"], markersize=F.line_pt(7.6 if strategy.endswith("AGE35") else 7.2, 13.0),
                markerfacecolor="none", markeredgecolor=F.MODEL_COLOURS["ENS"], markeredgewidth=F.line_pt(1.0, 2.0))


def curve_width(model):
    """The width of a model's ROC curve, in the style in force."""
    return F.line_pt(1.4, 2.5) if model == "ENS" else F.line_pt(1.0)


def roc_curve(store, outcome, dataset, model):
    table = "roc_points.csv" if model == "ENS" else "roc_points_lr.csv"
    rows = D.select(store(table), outcome=outcome, dataset=dataset, model=model)
    fpr, tpr = column(rows, "fpr"), column(rows, "tpr")
    if len(rows) < 2 or not (np.isfinite(fpr).all() and np.isfinite(tpr).all()):
        raise ValueError(f"{table}: no complete curve for {outcome} {dataset} {model}")
    o = np.argsort(fpr, kind="stable")
    return fpr[o], tpr[o]


def auroc_row(store, outcome, dataset, model):
    if model == "ENS":
        return D.one(store("performance.csv"), outcome=outcome, dataset=dataset, model="ENS")
    return D.one(store("model_comparison.csv"), row_type="model", outcome=outcome, dataset=dataset, model=model)


def draw_roc(ax, store, outcome, dataset, panel, missing, target="si"):
    """The ROC panel of one outcome, with the rule points; `panel` is its label (display.panel_label). A point without
    a value is added to `missing` as (panel, strategy). target 'si': a panel of a composite figure, with its letter
    and the outcome as its title; 'main': a part of a main figure, which has neither, so the label of its sensitivity
    axis names the outcome."""
    ax.plot([0, 1], [0, 1], color=F.GREY, linewidth=F.line_pt(0.6), linestyle=(0, (3, 2)), zorder=1)
    handles, labels = [], []
    for model in LR_DRAWN + ("ENS",):
        fpr, tpr = roc_curve(store, outcome, dataset, model)
        r = auroc_row(store, outcome, dataset, model)
        auroc = D.num(r["auroc"])
        if auroc is None:
            raise ValueError(f"{'performance.csv' if model == 'ENS' else 'model_comparison.csv'}: blank AUROC for "
                             f"{outcome} {dataset} {model}, whose ROC curve is drawn")
        check_roc_area(f"{outcome} {dataset} {model}", fpr, tpr, auroc)
        h, = ax.plot(fpr, tpr, color=F.MODEL_COLOURS[model], linestyle=F.MODEL_LINESTYLES[model],
                     linewidth=curve_width(model), zorder=3 if model == "ENS" else 2)
        handles.insert(0, h)
        labels.insert(0, D.fmt_ci(r["auroc"], r["auroc_lo"], r["auroc_hi"], 3))
    ca = store("comparators_alert.csv")
    for strategy in POINT_ORDER:
        r = D.one(ca, outcome=outcome, dataset=dataset, strategy=strategy)
        x, y = fval(r["fpr"]), fval(r["tpr"])
        if math.isfinite(x) and math.isfinite(y):
            ax.plot([x], [y], linestyle="none", zorder=6 if strategy.startswith("ENS") else 5, clip_on=False,
                    **point_style(strategy))
        else:
            missing.append((panel, strategy))
    leg = ax.legend(handles, labels, title="AUROC (95% CI)", loc="lower right", frameon=False, handlelength=2.4,
                    borderaxespad=0.4, alignment="left")
    leg.set_zorder(7)
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    ticks = [0, 0.2, 0.4, 0.6, 0.8, 1.0]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: D.fmt(v, 1)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: D.fmt(v, 1)))
    ax.set_xlabel("False-positive rate (1 - specificity)")
    ax.set_aspect("equal", adjustable="box")
    name = OUTCOME_TEXT[(outcome, source_of(dataset))]
    if target == "main":
        ax.set_ylabel(f"Sensitivity for {lower_first(name)}")
    else:
        ax.set_ylabel("Sensitivity")
        F.panel_title(ax, panel, name)


def calibration_top(store, dataset, outcomes):
    """Upper limit of the observed-proportion axis of a figure's calibration panels: 0.5 when every decile's upper
    95% limit is at most 0.45 for each outcome of the figure."""
    rows = D.select(store("calibration_bins.csv"), dataset=dataset, model="ENS")
    rows = rows[rows["outcome"].isin(list(outcomes))]
    hi = column(rows, "observed_hi")
    hi = hi[np.isfinite(hi)]
    return 0.5 if len(hi) and float(hi.max()) <= 0.45 else 1.0


def on_grid(artists, decimals=CAL_STEP):
    """True when every y value drawn by the given lines and line collections lies on the grid of `decimals` decimals
    (within 1e-9)."""
    ys = []
    for a in artists:
        if hasattr(a, "get_segments"):
            ys += [np.asarray(s, float)[:, 1] for s in a.get_segments() if len(s)]
        else:
            ys.append(np.asarray(a.get_ydata(), float))
    ys = np.concatenate(ys) if ys else np.empty(0)
    return bool(np.all(np.abs(ys - np.round(ys, decimals)) < 1e-9))


def draw_calibration(ax, store, outcome, dataset, panel, top, missing, target="si"):
    """Observed proportion against mean predicted risk by decile, with Wilson 95% limits. The proportions and limits
    are drawn rounded to CAL_STEP decimals (drawn exactly, they would give the n and events of each decile, and
    with the events of Table 2 those of a decile left out; rounded, they no longer give them exactly at the decile
    sizes of this study); the cells decide which deciles are drawn. `panel` is its label (display.panel_label).
    target 'si': a panel of a composite figure, with its letter and the outcome as its title; 'main': a part of a main
    figure, which has neither, so the label of its observed-proportion axis names the outcome (on two lines: one line
    is longer than the axis)."""
    rows = D.select(store("calibration_bins.csv"), outcome=outcome, dataset=dataset, model="ENS")
    x, y = column(rows, "mean_pred"), column(rows, "observed")
    lo, hi = column(rows, "observed_lo"), column(rows, "observed_hi")
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(lo) & np.isfinite(hi)
    if (~ok).any():
        missing.append((panel, int((~ok).sum())))
    colour = ink(F.DATASET_COLOURS[dataset])
    yd, lod, hid = (np.round(v[ok], CAL_STEP) for v in (y, lo, hi))
    ax.plot([0, 1], [0, 1], color=F.GREY, linewidth=F.line_pt(0.7), linestyle=(0, (3, 2)), zorder=1)
    joined, = ax.plot(x[ok], yd, color=colour, linewidth=F.line_pt(0.8), zorder=2)
    yerr = np.vstack([np.clip(yd - lod, 0, None), np.clip(hid - yd, 0, None)])
    eb = ax.errorbar(x[ok], yd, yerr=yerr, fmt="o", markersize=F.line_pt(3.0, 5.0), color=colour,
                     markerfacecolor=colour, markeredgecolor=colour, ecolor=colour, elinewidth=F.line_pt(0.8),
                     capsize=F.line_pt(1.6, 3.5), capthick=F.line_pt(0.8), zorder=3)
    points, caps, bars = eb.lines
    # in the main style a marker has no edge, so that it leaves the narrow limits of a large decile to be seen
    points.set_markeredgewidth(F.line_pt(points.get_markeredgewidth(), 0.0))
    if not on_grid([joined, points, *caps, *bars]):
        raise AssertionError(f"calibration panel {outcome} {dataset}: drawn values not rounded to {CAL_STEP} "
                             "decimals")
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.02 * top, top)          # room below 0, so a decile at 0 is drawn whole
    step = 0.1 if top <= 0.5 else 0.2
    ax.yaxis.set_major_locator(FixedLocator(np.round(np.arange(0, top + 1e-9, step), 6)))
    ax.yaxis.set_major_formatter(pct_formatter())
    ax.xaxis.set_major_locator(FixedLocator([0, 0.2, 0.4, 0.6, 0.8, 1.0]))
    ax.tick_params(labelbottom=False)
    name = OUTCOME_TEXT[(outcome, source_of(dataset))]
    if target == "main":
        ax.set_ylabel(f"Observed proportion (%) with\n{lower_first(name)}")
    else:
        ax.set_ylabel("Observed proportion (%)")
        F.panel_title(ax, panel, name)
    return eb


def calibration_stats(ax, store, outcome, dataset):
    """The O:E and calibration slope of a calibration panel with their CIs, in a place clear of its marks. Call it when
    the figure holds everything else, its key included, since the key takes room from the panels."""
    c = D.one(store("calibration.csv"), outcome=outcome, dataset=dataset, model="ENS")
    stats = (f"O:E {D.fmt_ci(c['oe'], c['oe_lo'], c['oe_hi'], 2)}\n"
             f"Calibration slope {D.fmt_ci(c['slope'], c['slope_lo'], c['slope_hi'], 2)}")
    place_clear_text(ax, stats, ((0.98, 0.04, "right", "bottom"), (0.02, 0.97, "left", "top"),
                                 (0.98, 0.97, "right", "top")))


def place_clear_text(ax, text, candidates):
    """Put a text in the first candidate place (axes fraction x, y, ha, va) where it covers no plotted mark of its
    axes. The axes needs its heading first, if it has one: the messages of figstyle.text_collisions name an axes by
    figstyle.axes_name, its number in the figure and its heading."""
    fig = ax.figure
    for x, y, ha, va in candidates:
        t = ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va, fontsize=F.text_pt(7.0), linespacing=1.3,
                    zorder=6)
        hit = [p for p in F.text_collisions(fig) if p.startswith(F.axes_name(fig, ax) + " | ")
               and repr(t.get_text()[:30]) in p and "covers" in p]
        if not hit:
            return t
        t.remove()
    raise AssertionError(f"no place clear of the marks for {text[:30]!r}")


def histogram_bands(store, outcome, dataset):
    """(lower limits, upper limits, counts) of prediction_histogram.csv; a count is an int or '<10'."""
    rows = D.select(store("prediction_histogram.csv"), outcome=outcome, dataset=dataset, model="ENS")
    counts = [D.count(v) for v in rows["n"]]
    if not len(rows) or any(c is None for c in counts):
        raise ValueError(f"prediction_histogram.csv: no rows or a blank n for {outcome} {dataset}")
    return column(rows, "bin_lo"), column(rows, "bin_hi"), counts


def histogram_panel(store, outcome, dataset):
    """(lower limits, upper limits, bar heights, band widths) of one histogram panel. The heights come from
    display.panel_heights: each shown count rounded to 2 significant figures (counts under 100 as they are) and None
    for a band of 1-9 people, after its check that no such band follows from the panel total, the ensemble n of
    performance.csv (shown in the performance tables and the flow figures); it raises AssertionError when one
    would. The widths are bin_hi - bin_lo rounded to 9 decimals (raw float differences are not compared)."""
    lo, hi, counts = histogram_bands(store, outcome, dataset)
    total = D.one(store("performance.csv"), outcome=outcome, dataset=dataset, model="ENS")["n"]
    heights = D.panel_heights(counts, total, where=f"prediction_histogram.csv {outcome} {dataset}")
    return lo, hi, heights, [float(w) for w in np.round(hi - lo, 9)]


def draw_histogram(axh, lo, hi, heights, dataset, peak, target="si"):
    """People per band of predicted risk on a log scale shared by the panels of a figure (`peak`: the largest drawn
    height of those panels). A shown band is a bar up to its rounded count (histogram_panel), without an outline in a
    main figure; a band of 1-9 people is a bar of MASKED_BAR up to 9 (its count is not known); an empty band has no
    bar. Returns whether a band of 1-9 people is drawn."""
    colour = F.DATASET_COLOURS[dataset]
    face = F.tint(colour, 0.35)
    shown = dict(edgecolor=ink(colour), linewidth=0.3) if target == "si" else dict(edgecolor="none", linewidth=0)
    masked = False
    for a, b, h in zip(lo, hi, heights):
        if h is None:
            axh.add_patch(Rectangle((a, 1), b - a, 8, zorder=2, **MASKED_BAR[target]))
            masked = True
        elif h > 0:
            axh.add_patch(Rectangle((a, 1), b - a, h - 1, facecolor=face, zorder=2, **shown))
    axh.set_yscale("log")
    top = max(peak, 10) * 1.8
    decades = int(math.floor(math.log10(top)))
    axh.set_ylim(1, top)
    step = 1 if decades <= 3 or target == "main" else 2
    axh.yaxis.set_major_locator(FixedLocator([10 ** k for k in range(0, decades + 1, step)]))
    axh.yaxis.set_minor_locator(NullLocator())
    axh.yaxis.set_major_formatter(axis_count_formatter())
    axh.set_xlim(0, 1)
    axh.xaxis.set_major_locator(FixedLocator([0, 0.2, 0.4, 0.6, 0.8, 1.0]))
    axh.xaxis.set_major_formatter(pct_formatter())
    axh.set_xlabel("Predicted risk (%)")
    axh.set_ylabel("People")
    return masked


ROC_SINGLE_H = 118    # height (mm) of a supplementary figure of one outcome: ROC panel beside the calibration panel
# Figures 2 and 3, each as two files of the main style, at most 180 mm wide: the height (mm) of each part, and the
# share of the calibration panel and of the histogram in the height of part b
ROC_PARTS_W = F.MAIN_CANVAS["panel"][0]
ROC_PART_H = {"a": 196, "b": 176}
CAL_RATIOS = [0.70, 0.30]


def roc_calibration_layout(target, outcomes, fig_id):
    """(the figure, or {part: figure} for a main figure, which shows one outcome as the two parts of `fig_id`; the
    (ROC, calibration, histogram) axes of each outcome)."""
    k = len(outcomes)
    if target == "main":
        if k != 1:
            raise ValueError(f"main figure {fig_id!r}: one outcome as two parts, not {k} outcomes")
        fig_a, fig_b = (F.new_figure(ROC_PARTS_W, ROC_PART_H[p]) for p in D.FIGURE_PARTS[fig_id])
        gs = fig_b.add_gridspec(2, 1, height_ratios=CAL_RATIOS)
        ax_c = fig_b.add_subplot(gs[0])
        return {"a": fig_a, "b": fig_b}, [(fig_a.add_subplot(), ax_c, fig_b.add_subplot(gs[1], sharex=ax_c))]
    if k == 1:
        fig = F.new_figure("double", ROC_SINGLE_H)
        # the wider ROC column makes its cell about square, so the square ROC panel nearly fills it; the panel sits at
        # the top of its cell (anchor 'N' below), so that its title is on the line of the calibration panel's title
        gs = fig.add_gridspec(2, 2, height_ratios=[0.70, 0.24], width_ratios=[1.2, 1.0])
        cells = [(gs[:, 0], gs[0, 1], gs[1, 1])]
    else:
        fig = F.new_figure("double", 196)
        gs = fig.add_gridspec(3, k, height_ratios=[1.0, 0.70, 0.24])
        cells = [(gs[0, j], gs[1, j], gs[2, j]) for j in range(k)]
    axes = []
    for cell_roc, cell_cal, cell_hist in cells:
        ax_r = fig.add_subplot(cell_roc)
        ax_c = fig.add_subplot(cell_cal)
        axes.append((ax_r, ax_c, fig.add_subplot(cell_hist, sharex=ax_c)))
    return fig, axes


def roc_key(missing, n_panels):
    """Handles and labels of a key: the three ROC curves, then the strategies drawn as points. A strategy missing from
    all `n_panels` ROC panels of the figure (`missing`, as draw_roc fills it) has no entry, since no mark answers to
    it; a note of the legend names it."""
    models = ("ENS", "LR11", "LR_AGESEX_UGLU")
    handles = [Line2D([], [], color=F.MODEL_COLOURS[m], linestyle=F.MODEL_LINESTYLES[m], linewidth=curve_width(m))
               for m in models]
    points = [s for s in POINT_ORDER if sum(gone == s for _panel, gone in missing) < n_panels]
    return ([*handles, *[Line2D([], [], linestyle="none", **point_style(s)) for s in points]],
            [*[D.MODEL_LABELS[m] for m in models], *[D.STRATEGY_LABELS[s] for s in points]])


def calibration_key(eb):
    """Handles and labels of a key: the observed proportions (the error bars `eb` of a calibration panel) and the
    reference line."""
    return ([eb, Line2D([], [], color=F.GREY, linewidth=F.line_pt(0.7), linestyle=(0, (3, 2)))],
            ["Observed proportion by decile of predicted risk (95% CI)", "Perfect calibration"])


def figure_roc_calibration(store, dataset, outcomes, fig_id, target, order):
    """Discrimination and calibration of the ensemble in one population, for the outcomes given (in display.OUTCOMES
    order). One outcome: panel A (ROC) and panel B (calibration with its histogram), as two files each with its
    own key in the main style (Figure 2, HbA1c; Figure 3, glucose), or side by side in one file 174 mm wide in the
    supplementary style (no figure takes this form). Two outcomes (Figure S1, 174 mm wide): the ROC panels A and B
    above the calibration panels C and D, one column per outcome."""
    k = len(outcomes)
    missing_points, missing_bins, masked_any = [], [], False
    top = calibration_top(store, dataset, outcomes)
    hist = {o: histogram_panel(store, o, dataset) for o in outcomes}
    # the log axis is scaled to the largest drawn (rounded) height, so that its limit gives away no exact count
    peak = max([h for o in outcomes for h in hist[o][2] if h] + [10])
    width = D.single([w for o in outcomes for w in hist[o][3]], "band width of prediction_histogram.csv")
    with F.style_for(target):
        figs, axes = roc_calibration_layout(target, outcomes, fig_id)
        eb = None
        for j, (outcome, (ax_r, ax_c, ax_h)) in enumerate(zip(outcomes, axes)):
            draw_roc(ax_r, store, outcome, dataset, D.panel_label(j), missing_points, target)
            if k == 1:
                ax_r.set_anchor("N")
            eb = draw_calibration(ax_c, store, outcome, dataset, D.panel_label(k + j), top, missing_bins,
                                  target) or eb
            lo, hi, heights, _widths = hist[outcome]
            masked_any = draw_histogram(ax_h, lo, hi, heights, dataset, peak, target) or masked_any
        roc_handles, roc_labels = roc_key(missing_points, k)
        cal_handles, cal_labels = calibration_key(eb)
        if masked_any:
            cal_handles.append(Patch(**MASKED_BAR[target]))
            cal_labels.append("Band of predicted risk with 1-9 people")
        if target == "main":
            for part, handles, labels in (("a", roc_handles, roc_labels), ("b", cal_handles, cal_labels)):
                figs[part].legend(handles, labels, loc="outside lower center", ncol=1, frameon=False, handlelength=2.6)
            figs["b"].align_ylabels(axes[0][1:])
        else:
            # filled column by column: the curves, the observed proportions and the reference line, then the points
            figs.legend(roc_handles[:3] + cal_handles[:2] + roc_handles[3:] + cal_handles[2:],
                        roc_labels[:3] + cal_labels[:2] + roc_labels[3:] + cal_labels[2:],
                        loc="outside upper center", ncol=2, frameon=False, handlelength=2.6, columnspacing=2.0)
        for outcome, (_ax_r, ax_c, _ax_h) in zip(outcomes, axes):
            calibration_stats(ax_c, store, outcome, dataset)
        title, legend, notes = roc_calibration_text(store, dataset, outcomes, missing_points, missing_bins, width,
                                                    masked_any, target)
        sources = ["roc_points.csv", "roc_points_lr.csv", "performance.csv", "model_comparison.csv",
                   "comparators_alert.csv", "calibration_bins.csv", "calibration.csv", "prediction_histogram.csv"]
        sources += ["sensitivity.csv"] if dataset == "DEV_TEST" else []
        return publish(figs, fig_id, target, order, title, legend, notes, sources)


def checkup_day_text(store, cited_from):
    """Figure S1 (calibration: the development test set O:E shown next to the O:E by the day of the
    index urinalysis): the CHECKUP_DAY rows of sensitivity.csv, or a pointer to their table when one is counts
    only."""
    day = {(o, g): D.one(store("sensitivity.csv"), analysis="CHECKUP_DAY", outcome=o, dataset="DEV_TEST",
                         model="ENS", subgroup=g)["oe"] for o in D.OUTCOMES for g in ("Checkup day", "Other day")}
    ref = table_ref("sensitivity_analyses", cited_from)
    if any(v is None for v in day.values()):
        return f" O:E by the day of the index urinalysis: {ref}."
    first, second = D.OUTCOMES
    return (" The O:E ratios shown are for the whole set; by the day of the index urinalysis, O:E was "
            f"{D.fmt(day[first, 'Checkup day'], 2)} ({OUT_WORD[first]}) and {D.fmt(day[second, 'Checkup day'], 2)} "
            f"({OUT_WORD[second]}) on a health checkup day and {D.fmt(day[first, 'Other day'], 2)} and "
            f"{D.fmt(day[second, 'Other day'], 2)} on another day ({ref}).")


def roc_calibration_text(store, dataset, outcomes, missing_points, missing_bins, width, masked_any, target):
    """Title, legend and notes of a ROC and calibration figure of the outcomes given (panels as in
    figure_roc_calibration: the ROC panels first, then the calibration panels). target: where the figure stands, for
    its cross-references and the note on the bands of 1-9 people."""
    src = source_of(dataset)
    k = len(outcomes)
    roc_panels, cal_panels = [D.panel_label(j) for j in range(k)], [D.panel_label(k + j) for j in range(k)]
    # one number of resamples for every CI of the figure: the calibration rows and the AUROC rows of the curves
    boot = [D.one(store(t), outcome=o, dataset=dataset, model="ENS")["n_boot"]
            for t in ("calibration.csv", "performance.csv") for o in outcomes]
    boot += [D.one(store("model_comparison.csv"), row_type="model", outcome=o, dataset=dataset, model=m)["n_boot"]
             for o in outcomes for m in LR_DRAWN]
    n_boot = D.fmt_count(D.single([D.count(v) for v in boot], f"n_boot of the rows drawn in {dataset}"))
    where = D.DATASET_LONG.get(dataset, "the development test set")
    names = [lower_first(OUTCOME_TEXT[(o, src)]) for o in outcomes]
    # one outcome: the title names it as the data set of the figure defines it (as the axis labels of its panels do);
    # two outcomes: each has its own ensemble and logistic regression models
    title = (f"Discrimination and calibration of the ensemble for {names[0]} in {where}" if k == 1 else
             f"Discrimination and calibration of the ensembles in {where}")
    for_outcomes = names[0] if k == 1 else D.join_and(f"{n} in {x}" for n, x in zip(names, roc_panels))
    if dataset == "DEV_TEST":
        thresholds = ("set in this set to flag the proportion of people nearest to that flagged by each rule (ties "
                      "to the larger threshold)")
    else:
        # KNHANES: the thresholds come from the development test set, and the proportions flagged here can differ
        thresholds = ("set in the development test set to flag the proportion of people nearest to that flagged by "
                      "each rule there (ties to the larger threshold) and applied unchanged to KNHANES, where the "
                      "ensemble and the rule can flag different proportions "
                      f"({table_ref('comparators', target)})")
    # KNHANES: the risks drawn are the ensemble's own, as they stand, with no recalibration or other update (worded
    # as the note of Tables 2 and S12)
    as_they_stand = (" In KNHANES, the ensemble's predicted risks are used as they stand, without recalibration."
                     if src == "KN" else "")
    # the people only, with the total that display.panel_heights checks each histogram panel against (see the top of
    # this file for the events)
    sizes = {o: D.one(store("performance.csv"), outcome=o, dataset=dataset, model="ENS")["n"] for o in outcomes}
    # one outcome: the title has named the outcome and the population, so the legend does not repeat them
    opening = (f"Sample: {people_text(sizes)}; {events_pointer(outcomes, target)}." if k == 1 else
               f"Results in {where} ({people_text(sizes)}; {events_pointer(outcomes, target)}).")
    for_text = "" if k == 1 else f" of each outcome, for {for_outcomes}"
    legend = (
        f"{opening} {D.panel_list(roc_panels)}, "
        f"Receiver operating characteristic curves of the ensemble and two logistic regression models{for_text}, "
        f"with the AUROC (95% CI) of each model; the dashed diagonal shows no discrimination (AUROC "
        "0.5). Filled symbols show the two rules, age " + GE + "35 years and urine glucose " + GE + "trace; open "
        f"symbols show the ensemble at the thresholds {thresholds}. {D.panel_list(cal_panels)}, Calibration: observed "
        "proportion with the outcome against mean predicted risk by decile of predicted risk (deciles with tied "
        f"limits merged), with Wilson 95% CIs; the dashed line shows perfect calibration.{as_they_stand} O:E and the "
        f"calibration slope are given with percentile bootstrap 95% CIs ({n_boot} resamples). Below "
        f"{'each' if k > 1 else 'the'} calibration plot, the number of people in each {D.fmt(width * 100, 0)}% band "
        "of predicted risk (log scale; bar heights rounded to 2 significant figures).")
    if "GLU" in outcomes:
        # the glucose of the data shown: one source in each of these figures
        legend += f" {GLU_SOURCE[src]}"
    if dataset == "DEV_TEST":
        legend += checkup_day_text(store, target)
    legend += f" Models as in {performance_ref(target)}."
    notes = []
    if masked_any:
        notes.append(MASKED_NOTE[target])
    if missing_points:
        what = "; ".join(f"{lower_first(D.STRATEGY_LABELS[s])} in {panel}" for panel, s in missing_points)
        notes.append("Not shown because a cell of its two-by-two table of alerts and outcomes held 1-9 people: "
                     f"{what}.")
    if missing_bins:
        what = "; ".join(f"{n} decile{'s' if n > 1 else ''} in {panel}" for panel, n in missing_bins)
        notes.append(f"Deciles with fewer than 10 people with or without the outcome are not shown: {what}.")
    notes.append(D.abbreviation_note("AUROC", "CI", "O:E", *(("HbA1c",) if "A1C" in outcomes else ()),
                                     *(("KNHANES",) if src == "KN" else ())))
    return title, legend, notes


# ================================================================================================ Figure 4: subgroups
def forest_rows(store, outcome, dataset="KN_PRIMARY"):
    rows = D.select(store("subgroups.csv"), outcome=outcome, dataset=dataset, model="ENS").to_dict("records")
    alls = [r for r in rows if r["subgroup_var"] == "all"]
    if len(alls) != 1:
        raise ValueError(f"subgroups.csv: {len(alls)} 'all' rows for {outcome} {dataset}")
    out = [dict(alls[0], header=False)]
    for var in SUBGROUP_VARS:
        group = [r for r in rows if r["subgroup_var"] == var]
        if not group:
            raise ValueError(f"subgroups.csv: no {var} rows for {outcome} {dataset}")
        out.append(dict(subgroup_var=var, subgroup=None, header=True))
        out += [dict(r, header=False) for r in group]
    return out


def forest_counts(rows):
    """Texts of the n and events columns, keyed by (subgroup_var, subgroup, column). A count is shown when it is 10
    or more, the count of the 'all' row in its column is shown, and so is every count of its column and subgroup
    variable: a hidden count would follow from the others and the total. Hidden counts are ''."""
    out = {}
    data = [r for r in rows if not r["header"]]
    total = next(r for r in data if r["subgroup_var"] == "all")
    for col in ("n", "events"):
        total_ok = showable(total[col])
        out[("all", total["subgroup"], col)] = D.fmt_count(total[col]) if total_ok else ""
        for var in SUBGROUP_VARS:
            group = [r for r in data if r["subgroup_var"] == var]
            ok = total_ok and all(showable(r[col]) for r in group)
            for r in group:
                out[(var, r["subgroup"], col)] = D.fmt_count(r[col]) if ok else ""
    return out


def forest_hidden_problems(rows, texts):
    """Counts of a figure that reveal a hidden one: a column of a subgroup variable with some counts shown and some
    hidden, or any shown count below 10."""
    out = []
    data = [r for r in rows if not r["header"]]
    for col in ("n", "events"):
        for var in SUBGROUP_VARS:
            shown = [texts[(var, r["subgroup"], col)] != "" for r in data if r["subgroup_var"] == var]
            if any(shown) and not all(shown):
                out.append(f"{var} {col}: some counts shown, some hidden")
        for r in data:
            t = texts[(r["subgroup_var"], r["subgroup"], col)]
            if t and (t == D.MASKED or int(t.replace(",", "")) < 10):
                out.append(f"{r['subgroup']} {col}: {t}")
    return out


def forest_axis(blocks):
    """Lower limit and ticks of the AUROC axis of a subgroup figure: 0.5, or lower to hold every lower 95% limit (to the
    0.1 below it); ticks every 0.1, or every 0.2 when that would give more than six."""
    los = [fval(r["auroc_lo"]) for rows in blocks.values() for r in rows if not r["header"]]
    los = [v for v in los if math.isfinite(v)]
    x_lo = min([0.5] + [math.floor(v * 10 + 1e-9) / 10 for v in los])
    step = 0.1 if round((1.0 - x_lo) / 0.1) + 1 <= 6 else 0.2
    ticks = [round(1.0 - k * step, 6) for k in range(int(round((1.0 - x_lo) / step)) + 1)][::-1]
    return x_lo, ticks


def forest_panel(store, outcome, where):
    """One forest panel 180 mm wide, in the sizes of the main style: the AUROC of the ensemble by subgroup in
    KN_PRIMARY for one outcome, with the n and events of each group; the label of its AUROC axis names the outcome,
    and nothing stands above the column heads. Call it inside the style block of its figure;
    `where` names the panel in a message. Returns (the figure, its rows, whether a count is hidden, whether a group has
    no estimate)."""
    W = F.MAIN_CANVAS["panel"][0]
    rows = forest_rows(store, outcome)
    nrow = len(rows)
    ROW, TOP_H, HEAD_H, AXIS_H = 6.2, 1.0, 6.6, 17.0       # no line above the column heads
    H = round(TOP_H + HEAD_H + nrow * ROW + AXIS_H, 1)
    x_lo, x_ticks = forest_axis({outcome: rows})
    texts = forest_counts(rows)
    problems = forest_hidden_problems(rows, texts)
    if problems:
        raise AssertionError(f"{where} counts: " + "; ".join(problems))
    hidden = any(t == "" for t in texts.values())
    not_estimated = False
    label_x, label_w = 0.6, 30.0
    y_top = H - TOP_H - HEAD_H
    y_bottom = y_top - nrow * ROW
    bx = label_x + label_w
    n_right, ev_right = bx + 15.0, bx + 31.0
    f0, f1 = bx + 36.0, W - 42.0
    au_x = f1 + 2.0
    fig = F.new_figure(W, H, layout=None)
    ax_t = drawing_axes(fig, W, H)
    kw = dict(fontsize=F.MAIN_TEXT_PT, va="center")
    for i, r in enumerate(rows):
        y = y_top - (i + 0.5) * ROW
        if r["header"]:
            ax_t.text(label_x, y, D.SUBGROUP_VAR_LABELS[r["subgroup_var"]], ha="left", fontweight="bold", **kw)
        elif r["subgroup_var"] == "all":           # 'All', as in Table S10 (not 'all adults', which names KN_ALL)
            ax_t.text(label_x, y, D.subgroup_label("all", r["subgroup"]), ha="left", fontweight="bold", **kw)
        else:
            ax_t.text(label_x + 3.5, y, D.subgroup_label(r["subgroup_var"], r["subgroup"]), ha="left", **kw)
    yh = y_top + HEAD_H / 2
    ax_t.text(n_right, yh, "n", ha="right", **kw)
    ax_t.text(ev_right, yh, "Events", ha="right", **kw)
    ax_t.text(au_x, yh, "AUROC (95% CI)", ha="left", **kw)
    axf = fig.add_axes([f0 / W, y_bottom / H, (f1 - f0) / W, (y_top - y_bottom) / H])
    axf.set_xlim(x_lo, 1.0)
    axf.set_ylim(y_bottom, y_top)
    for side in ("left", "right", "top"):
        axf.spines[side].set_visible(False)
    axf.yaxis.set_major_locator(NullLocator())
    axf.xaxis.set_major_locator(FixedLocator(x_ticks))
    axf.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: D.fmt(v, 1)))
    axf.set_xlabel(f"AUROC for {lower_first(OUTCOME_TEXT[(outcome, 'KN')])}")
    colour = ink(F.DATASET_COLOURS["KN_PRIMARY"])
    total = rows[0]
    if math.isfinite(fval(total["auroc"])):
        axf.plot([fval(total["auroc"])] * 2, [y_bottom, y_top], color=F.GREY, linewidth=F.MAIN_LINE_PT,
                 linestyle=(0, (1, 1.5)), zorder=1)
    for i, r in enumerate(rows):
        if r["header"]:
            continue
        y = y_top - (i + 0.5) * ROW
        key = (r["subgroup_var"], r["subgroup"])
        ax_t.text(n_right, y, texts[key + ("n",)], ha="right", **kw)
        ax_t.text(ev_right, y, texts[key + ("events",)], ha="right", **kw)
        est, lo, hi = fval(r["auroc"]), fval(r["auroc_lo"]), fval(r["auroc_hi"])
        if math.isfinite(est):
            ax_t.text(au_x, y, D.fmt_ci(r["auroc"], r["auroc_lo"], r["auroc_hi"], 3), ha="left", **kw)
            if math.isfinite(lo) and math.isfinite(hi):
                axf.plot([max(lo, x_lo), min(hi, 1.0)], [y, y], color=colour, linewidth=2.0, zorder=2,
                         solid_capstyle="butt")
            if x_lo <= est <= 1.0:
                # no marker edge, so that a marker leaves a narrow CI to be seen
                axf.plot([est], [y], linestyle="none", zorder=3, color=colour, markeredgewidth=0,
                         marker="D" if r["subgroup_var"] == "all" else "s",
                         markersize=5.0 if r["subgroup_var"] == "all" else 4.5)
        else:
            ax_t.text(au_x, y, "Not estimated", ha="left", **kw)
            not_estimated = True
    return fig, rows, hidden, not_estimated


def figure_subgroups(store, outcomes, fig_id, target):
    """Figure 4, one forest panel for each outcome (forest_panel) as a file of its own, with one legend: A, HbA1c;
    B, fasting glucose, in KN_PRIMARY."""
    panels = parts_of(fig_id, outcomes)
    lab = {o: D.panel_label(part) for part, o in panels}
    with F.style_for(target, "panel"):
        figs, rows, hidden, not_estimated = {}, [], False, False
        for part, outcome in panels:
            figs[part], panel_rows, some_hidden, none = forest_panel(store, outcome,
                                                                     f"{figure_ref(fig_id, target)}{lab[outcome]}")
            rows += panel_rows
            hidden, not_estimated = hidden or some_hidden, not_estimated or none
        # one number of resamples for every group drawn (header rows have none; counts-only groups a blank cell)
        n_boot = D.fmt_count(D.single([D.count(r["n_boot"]) for r in rows if not r["header"]],
                                      "n_boot of subgroups.csv"))
        population = D.DATASET_LONG["KN_PRIMARY"]
        # each outcome as KNHANES defines it (as the axis label of its panel names it)
        names = [OUTCOME_TEXT[(o, "KN")] for o in outcomes]
        title = (f"Discrimination of the ensembles for {D.join_and([lower_first(n) for n in names])} by age group, "
                 f"sex, and survey period in {population}")
        per_panel = " ".join(f"{lab[o]}, {n}." for o, n in zip(outcomes, names))
        overall = D.subgroup_label("all", "All")
        legend = (
            f"{per_panel} Each outcome has its own ensemble."
            f"{' ' + GLU_SOURCE['KN'] if 'GLU' in outcomes else ''} "
            "Values are the AUROC (95% CI). In each panel, the squares show the AUROC of each group and the diamond "
            f'that of the whole sample (row "{overall}"); the horizontal lines show the 95% CIs, and the dotted '
            "vertical line marks the AUROC of the whole sample. In each row, n "
            "is the number of people in the group and events the number with the outcome of the panel. 95% CIs are "
            f"from {n_boot} bootstrap resamples drawn within each group (percentile method). KNHANES records ages of "
            f"80 years or more as 80. The O:E ratio of each group is given in {table_ref('subgroups', target)}. Models "
            f"as in {performance_ref(target)}.")
        notes = []
        if hidden:
            notes.append("Counts below 10 are not shown, and neither are the other counts of the same column and "
                         "subgroup variable, from which they could be worked out.")
        if not_estimated:
            notes.append("Not estimated: fewer than 10 people with or without the outcome in the group.")
        notes.append(D.abbreviation_note("AUROC", "CI", *(("HbA1c",) if "A1C" in outcomes else ()), "KNHANES", "O:E"))
        return publish(figs, fig_id, target, order_of(fig_id, target), title, legend, notes, ["subgroups.csv"])


# ============================================================================================= supplement: decision
DCA_DATASETS = ("KN_PRIMARY", "DEV_TEST")
DCA_H = 156                  # height (mm) of the figure
# Two rows of panels per population, so that no panel holds more than three bands at 174 mm: the models (the ensemble
# and LR11 curves, alert at p >= pt, with their bands, and the three fixed ensemble alerts as lines), then the
# ensemble with the two rules (bands); testing everyone and no one in both. Columns: the outcomes in display.OUTCOMES
# order (HbA1c, glucose).
DCA_ROWS = (("nb_ens", "nb_lr11", "nb_ens_youden", "nb_ens_sens90", "nb_ens_sens95", "nb_all", "nb_none"),
            ("nb_ens", "nb_rule_age35", "nb_rule_uglu_trace", "nb_all", "nb_none"))
DCA_LINES = {
    "nb_ens": dict(color=F.MODEL_COLOURS["ENS"], linestyle="-", linewidth=1.3, zorder=6),
    "nb_lr11": dict(color=F.MODEL_COLOURS["LR11"], linestyle="--", linewidth=1.0, zorder=5),
    "nb_ens_youden": dict(color=ink(F.OKABE_ITO["bluish_green"]), linestyle=(0, (6, 1.6)), linewidth=1.0,
                          zorder=4),
    "nb_ens_sens90": dict(color=ink(F.OKABE_ITO["orange"]), linestyle=(0, (4, 1.4, 1, 1.4)), linewidth=1.0,
                          zorder=4),
    "nb_ens_sens95": dict(color=ink(F.OKABE_ITO["sky_blue"]), linestyle=(0, (1, 1.1)), linewidth=1.3, zorder=4),
    "nb_rule_age35": dict(color=F.RULE_MARKERS["AGE35"]["color"], linestyle="-.", linewidth=0.9, zorder=4),
    "nb_rule_uglu_trace": dict(color=F.RULE_MARKERS["UGLU_TRACE"]["color"], linestyle=(0, (1, 1.2)),
                               linewidth=1.2, zorder=4),
    "nb_all": dict(color=F.GREY, linestyle="-", linewidth=0.8, zorder=3),
    "nb_none": dict(color=F.BLACK, linestyle="-", linewidth=0.6, zorder=3),
}
# pointwise 95% bands, opaque (tints or hatching): the narrow bands of the rules lie over the ensemble's
DCA_BANDS = {
    "nb_ens": dict(facecolor=F.tint(F.MODEL_COLOURS["ENS"], 0.72), edgecolor="none", linewidth=0, zorder=1),
    "nb_lr11": dict(facecolor="none", edgecolor=F.tint(F.MODEL_COLOURS["LR11"], 0.35), linewidth=0, hatch="////",
                    zorder=2),
    "nb_rule_age35": dict(facecolor=F.tint(F.RULE_MARKERS["AGE35"]["color"], 0.8), edgecolor="none", linewidth=0,
                          zorder=2),
    "nb_rule_uglu_trace": dict(facecolor=F.tint(F.RULE_MARKERS["UGLU_TRACE"]["color"], 0.55), edgecolor="none",
                               linewidth=0, zorder=2),
}
DCA_LABELS = {
    "nb_ens": "Ensemble (95% CI)", "nb_lr11": "Logistic regression: all 11 inputs (95% CI)",
    "nb_ens_youden": f"Ensemble, {D.THRESHOLD_LABELS['YOUDEN']}",
    "nb_ens_sens90": f"Ensemble, {lower_first(D.THRESHOLD_LABELS['SENS90'])}",
    "nb_ens_sens95": f"Ensemble, {lower_first(D.THRESHOLD_LABELS['SENS95'])}",
    "nb_rule_age35": f"{D.STRATEGY_LABELS['RULE_AGE35']} (95% CI)",
    "nb_rule_uglu_trace": f"{D.STRATEGY_LABELS['RULE_UGLU_TRACE']} (95% CI)",
    "nb_all": "Test everyone", "nb_none": "Test no one",
}
# legend entries in the order of its three columns (a legend is filled column by column)
DCA_LEGEND = ("nb_ens", "nb_lr11", "nb_all", "nb_ens_youden", "nb_ens_sens90", "nb_ens_sens95", "nb_rule_age35",
              "nb_rule_uglu_trace", "nb_none")
# the strategies in a sentence (notes)
DCA_NAMES = {
    "nb_ens": "the ensemble", "nb_lr11": "the 11-input logistic regression",
    "nb_ens_youden": f"the ensemble at the {D.THRESHOLD_LABELS['YOUDEN']}",
    "nb_ens_sens90": f"the ensemble at the {lower_first(D.THRESHOLD_LABELS['SENS90'])}",
    "nb_ens_sens95": f"the ensemble at the {lower_first(D.THRESHOLD_LABELS['SENS95'])}",
    "nb_rule_age35": f"the {lower_first(D.RULE_LABELS['AGE35'])} rule",
    "nb_rule_uglu_trace": f"the {lower_first(D.RULE_LABELS['UGLU_TRACE'])} rule",
    "nb_all": "testing everyone", "nb_none": "testing no one",
}
# the alerts that flag the same people at every threshold probability
FIXED_ALERTS = ("nb_rule_age35", "nb_rule_uglu_trace", "nb_ens_youden", "nb_ens_sens90", "nb_ens_sens95")
DOT_ZORDER = max(s["zorder"] for s in DCA_LINES.values()) + 1      # lone values, above every line of a panel
# the outcome in the title of a panel that shows KNHANES glucose alone, as that data set defines it
DCA_OUTCOME = {("GLU", "KN"): "fasting glucose"}


def decision_limits(rows):
    """Net-benefit axis of the panels of one population and outcome: up to 1.12 x the prevalence, or to 1.02 x the
    largest value or upper 95% limit drawn when that is higher (no curve or band leaves a panel at its upper edge);
    down to the lowest value of the ensemble and the logistic regression with their CIs (and at least 0.12 x the
    prevalence below 0), but not below -2 x the prevalence. Returns (lower, upper, whether a model curve or band
    leaves the panel at the bottom)."""
    prev = fval(rows["prevalence"].iloc[0])
    lows = np.concatenate([column(rows, c) for c in ("nb_ens", "nb_ens_lo", "nb_lr11", "nb_lr11_lo")])
    lows = lows[np.isfinite(lows)]
    low = float(lows.min()) if len(lows) else 0.0
    highs = np.concatenate([column(rows, c) for c in DCA_LINES] + [column(rows, c + "_hi") for c in DCA_BANDS])
    highs = highs[np.isfinite(highs)]
    high = float(highs.max()) if len(highs) else 0.0
    ymin = max(min(-0.12 * prev, 1.1 * low), -2 * prev)
    return ymin, max(1.12 * prev, 1.02 * high), low < ymin


def lone_points(v):
    """Values with a withheld (blank) value or the end of the grid on both sides, which a line cannot show."""
    ok = np.isfinite(v)
    return ok & ~np.r_[False, ok[:-1]] & ~np.r_[ok[1:], False]


def partly_withheld(rows):
    """The columns of a fixed alert (net benefit, _lo, _hi) withheld at some threshold probabilities only. s05
    withholds a fixed alert with its limits at every threshold probability or at none, since two of its net
    benefits would give its true and false positives."""
    cols = [c for a in FIXED_ALERTS for c in (a, a + "_lo", a + "_hi")]
    return [c for c in cols if 0 < int(np.isfinite(column(rows, c)).sum()) < len(rows)]


def decision_panel(ax, rows, pt, cols, ymin):
    """One decision-curve panel: the bands of the strategies `cols`, then their lines, a value between two withheld
    ones as a dot above every line (blank values are withheld, never zero; a fixed alert is blank at
    every threshold probability or at none, which partly_withheld checks first). Returns ({col: 'absent', 'gaps' or
    'whole'}, whether a dot was drawn, whether a model curve or band leaves the panel at its lower edge)."""
    status, dotted, cut = {}, False, False
    for col in cols:
        if col in DCA_BANDS:
            lo, hi = column(rows, col + "_lo"), column(rows, col + "_hi")
            ok = np.isfinite(lo) & np.isfinite(hi)
            if ok.any():
                ax.fill_between(pt, np.where(ok, lo, 0), np.where(ok, hi, 0), where=ok, interpolate=False,
                                **DCA_BANDS[col])
    for col in cols:
        v = column(rows, col)
        ok = np.isfinite(v)
        if not ok.any():
            status[col] = "absent"
            continue
        status[col] = "whole" if ok.all() else "gaps"
        style = DCA_LINES[col]
        ax.plot(pt, v, **style)
        lone = lone_points(v)
        if lone.any():
            ax.plot(pt[lone], v[lone], linestyle="none", marker="o", markersize=3.8, markerfacecolor=style["color"],
                    markeredgecolor="#FFFFFF", markeredgewidth=0.5, zorder=DOT_ZORDER)
            dotted = True
        if col in ("nb_ens", "nb_lr11"):
            low = np.concatenate([v[ok], column(rows, col + "_lo")])
            cut = cut or bool(np.nanmin(low) < ymin)
    return status, dotted, cut


def figure_decision_curves(store):
    dc = store("decision_curve.csv")
    blocks = {}                  # the rows of each population and outcome, checked before anything is drawn
    for ds in DCA_DATASETS:
        for o in D.OUTCOMES:
            rows = D.select(dc, outcome=o, dataset=ds)
            if not len(rows):
                raise ValueError(f"decision_curve.csv: no rows for {o} {ds}")
            partly = partly_withheld(rows)
            if partly:
                raise ValueError(f"decision_curve.csv: {', '.join(partly)} of {o} {ds} withheld at some threshold "
                                 "probabilities only (a fixed alert is withheld at every one or at none)")
            blocks[(ds, o)] = rows
    n_out, n_kind = len(D.OUTCOMES), len(DCA_ROWS)
    nrows = len(DCA_DATASETS) * n_kind
    fig, axes = F.subplots(nrows, n_out, width="double", height_mm=DCA_H)
    drawn, absent, gaps, dots, cut_models = set(), {}, set(), set(), []
    for i, ds in enumerate(DCA_DATASETS):
        for j, o in enumerate(D.OUTCOMES):
            rows = blocks[(ds, o)]
            pt = column(rows, "threshold_prob")
            ymin, ymax, _cut = decision_limits(rows)
            for k, cols in enumerate(DCA_ROWS):
                r = n_kind * i + k
                ax, panel = axes[r, j], D.panel_label(n_out * r + j)
                status, dotted, cut = decision_panel(ax, rows, pt, cols, ymin)
                for col, s in status.items():
                    if s == "absent":
                        absent.setdefault(col, []).append(panel)
                        continue
                    drawn.add(col)
                    if s == "gaps":
                        gaps.add(panel)
                if dotted:
                    dots.add(panel)
                if cut:
                    cut_models.append(panel)
                ax.set_xlim(0, float(np.nanmax(pt)))
                ax.set_ylim(ymin, ymax)
                ax.xaxis.set_major_locator(FixedLocator(np.round(np.arange(0, float(np.nanmax(pt)) + 1e-9, 0.1),
                                                                 6)))
                ax.xaxis.set_major_formatter(pct_formatter())
                if k == n_kind - 1:
                    ax.set_xlabel("Threshold probability (%)")
                ax.set_ylabel("Net benefit")
                if k == 0:
                    word = DCA_OUTCOME.get((o, source_of(ds)), OUT_WORD[o])
                    F.panel_title(ax, panel, f"{D.DATASET_LABELS[ds]}: {word}")
                else:
                    first = D.panel_label(n_out * (n_kind * i) + j)
                    F.panel_title(ax, panel, f"As in {first}: the ensemble and the two rules")
    handles, labels = [], []
    for col in DCA_LEGEND:
        if col not in drawn:
            continue
        line = Line2D([], [], **{k: v for k, v in DCA_LINES[col].items() if k != "zorder"})
        if col in DCA_BANDS:
            handles.append((Patch(**{k: v for k, v in DCA_BANDS[col].items() if k != "zorder"}), line))
        else:
            handles.append(line)
        labels.append(DCA_LABELS[col])
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False, handlelength=2.8,
               columnspacing=1.6, handler_map={tuple: HandlerTuple(ndivide=1)})
    n_boot = D.fmt_count(D.single([D.count(v) for v in dc["n_boot"]], "n_boot of decision_curve.csv"))
    per = n_kind * n_out
    span = {ds: D.panel_list(range(per * i, per * i + per)) for i, ds in enumerate(DCA_DATASETS)}
    kind = [D.panel_list([n_out * r + j for r in range(nrows) if r % n_kind == k for j in range(n_out)])
            for k in range(n_kind)]
    cal = D.join_labels([D.panel_ref(t, order_of(f, t), p) for f, t, p in (
        *((ROC_FIGURE[o], "main", "b") for o in D.MAIN_OUTCOMES), ("roc_calibration_dev_test", "si", "c"),
        ("roc_calibration_dev_test", "si", "d"))])
    sides = ("left", "right")       # the columns, one per outcome in display.OUTCOMES order
    columns = D.join_and([f"{THRESHOLD[o]} in the {side} column" for o, side in zip(D.OUTCOMES, sides)])
    title = ("Decision curves of the ensembles, the 11-input logistic regression models, three fixed ensemble alerts, "
             "and the two rules")
    # the people of each population and outcome, in the form of the ROC figures (see the top of this file)
    sizes = {ds: {o: D.single([D.count(v) for v in blocks[(ds, o)]["n"]], f"n of decision_curve.csv, {o} {ds}")
                  for o in D.OUTCOMES} for ds in DCA_DATASETS}
    legend = (
        f"Net benefit against threshold probability in {D.DATASET_LONG['KN_PRIMARY']} "
        f"({people_text(sizes['KN_PRIMARY'])}), panels {span['KN_PRIMARY']}, and the development test set "
        f"({people_text(sizes['DEV_TEST'])}), panels {span['DEV_TEST']}, for {columns}; "
        f"{events_pointer(D.OUTCOMES, 'si')}. "
        f"{GLU_SOURCES} Each outcome has its own ensemble and logistic regression model. Each population "
        "has two rows of panels: the ensemble, the 11-input logistic regression, and three fixed ensemble alerts in "
        f"{kind[0]}, then the ensemble and the two rules for the same population and outcome in {kind[1]}. On a "
        "model's curve, a person is flagged for testing when the model's predicted probability, used as it stands "
        "(without recalibration in KNHANES), is at or above the threshold probability pt; net benefit = true "
        f"positives/n - false positives/n {TIMES} pt/(1 - pt), where n is the number of people in the population of "
        "the panel. The fixed ensemble alerts flag, at every threshold "
        "probability, the people whose predicted probability from the ensemble is at or above the threshold set in "
        "the development test set for the Youden index, for 90% sensitivity, or for 95% sensitivity; in the "
        "development test set they are therefore results in the set the thresholds were derived from. Where a "
        "fixed-alert line lies above the ensemble curve, the gap reflects the calibration of the ensemble's "
        "predicted probabilities for the people whose predicted probability lies between the threshold probability "
        f"and the fixed threshold (the calibration panels, {cal}), not better discrimination. The rules, too, "
        "flag the same people at every threshold probability; testing everyone and testing no one are the "
        f"reference strategies. Bands are percentile bootstrap 95% CIs ({n_boot} resamples) for one strategy at one "
        "threshold probability: they are pointwise, neither simultaneous bands nor limits of a difference between "
        "strategies, so overlapping bands do not show that two strategies have similar net benefit, and net "
        "benefit was not compared formally. Where a curve breaks off or a strategy is missing from a panel, its "
        "values were withheld because a count of 1-9 people entered them; withheld values are not zero. Lines that "
        f"leave a panel at its lower edge continue downward. Models as in {performance_ref('si')}.")
    notes = []
    if cut_models:
        notes.append(f"In {D.panel_list(cut_models)}, the lower edge also cuts the curve or band of a model.")
    if gaps:
        notes.append(f"Curves with withheld values: {D.panel_list(sorted(gaps))}.")
    if dots:
        notes.append(f"A dot marks a value with withheld values on both sides: {D.panel_list(sorted(dots))}.")
    if absent:
        notes.append("Withheld at every threshold probability: " + "; ".join(
            f"{DCA_NAMES[col]} in {D.panel_list(panels)}" for col, panels in absent.items()) + ".")
    notes.append(D.abbreviation_note("CI", "HbA1c", "KNHANES"))
    return publish(fig, "decision_curves", "si", order_of("decision_curves", "si"), title, legend, notes,
                   ["decision_curve.csv"])


# ============================================================================================= supplement: SHAP
LEARNERS = (("mean_abs_shap_lgb", "LightGBM", "o"), ("mean_abs_shap_xgb", "XGBoost", "^"),
            ("mean_abs_shap_cat", "CatBoost", "s"))
SHAP_PANELS = (("ua_glucose", "ua_protein", "ua_ketone", "ua_bilirubin", "ua_blood", "ua_urobilinogen"),
               ("ua_nitrite", "ua_pH", "ua_sg", "age", "male"))
# nitrite, pH and specific gravity are dipstick fields too: panel A holds the graded ones
SHAP_PANEL_TITLES = ("Graded dipstick fields", "Other dipstick fields, age, and sex")
# each outcome's symbol; within a level, the outcomes are drawn top down in display.OUTCOMES order (SHAP_OFFSETS)
SHAP_STYLE = {"GLU": dict(marker="o", color=F.OKABE_ITO["blue"], shape="circles"),
              "A1C": dict(marker="^", color=F.OKABE_ITO["vermillion"], shape="triangles")}
SHAP_OFFSETS = (0.17, -0.17)
INPUT_HEAD = {**D.INPUT_LABELS, "age": "Age, years", "male": "Sex"}


def figure_shap_summary(store):
    ss = store("shap_summary.csv")
    fig, axes = F.subplots(1, 2, width="double", height_mm=82)
    for j, o in enumerate(D.OUTCOMES):
        ax = axes[j]
        rows = D.select(ss, outcome=o).to_dict("records")
        if sorted(r["input"] for r in rows) != sorted(D.INPUTS):
            raise ValueError(f"shap_summary.csv: the inputs of {o} differ from the 11 inputs")
        rows.sort(key=lambda r: (int(r["rank"]), D.INPUTS.index(r["input"])))
        y = np.arange(len(rows))[::-1].astype(float)
        mean = np.array([fval(r["mean_abs_shap"]) for r in rows])
        ax.barh(y, mean, height=0.62, color=F.tint(F.MODEL_COLOURS["ENS"], 0.5),
                edgecolor=F.MODEL_COLOURS["ENS"], linewidth=0.4, zorder=2)
        for col, _name, marker in LEARNERS:
            ax.plot([fval(r[col]) for r in rows], y, linestyle="none", marker=marker, markersize=3.0,
                    markerfacecolor="#FFFFFF", markeredgecolor=F.BLACK, markeredgewidth=0.6, zorder=3)
        ax.yaxis.set_major_locator(FixedLocator(y))
        ax.set_yticklabels([D.INPUT_LABELS[r["input"]] for r in rows])
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.set_xlim(0, None)
        ax.set_xlabel("Mean absolute SHAP value (log-odds scale)")
        # the short outcome label: the right panel's title, after its long input labels, must fit in 174 mm (the
        # legend says 'same-day')
        F.panel_title(ax, j, D.OUTCOME_LABELS[o])
    n_learn = D.fmt_count(D.single([D.count(v) for v in ss["n_learners"]], "n_learners of shap_summary.csv"))
    handles = [Patch(facecolor=F.tint(F.MODEL_COLOURS["ENS"], 0.5), edgecolor=F.MODEL_COLOURS["ENS"],
                     linewidth=0.4)]
    labels = [f"Mean over the {n_learn} base learners"]
    for _col, name, marker in LEARNERS:
        handles.append(Line2D([], [], linestyle="none", marker=marker, markersize=3.0, markerfacecolor="#FFFFFF",
                              markeredgecolor=F.BLACK, markeredgewidth=0.6))
        labels.append(name)
    fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False)
    sampled = []
    for o in D.OUTCOMES:      # people sampled: one number for the rows of each outcome
        n = D.single([D.count(v) for v in D.select(ss, outcome=o)["n_records"]], f"n_records of shap_summary.csv, {o}")
        sampled.append(f"{OUT_WORD[o]} {D.fmt_count(n)}")
    n_rec = "; ".join(sampled)
    # the values explain the base learners' log odds before the isotonic step, not the ensemble's predicted risks
    title = "Mean absolute SHAP value of each input for the base learners of the ensembles in the development test set"
    per_panel = D.join_and([f"{lower_first(OUTCOME_TEXT[(o, 'DEV')])} in {D.panel_label(j)}"
                            for j, o in enumerate(D.OUTCOMES)])
    legend = (
        "Mean absolute SHAP value of each input on the log-odds scale of the base learners, for "
        f"{per_panel}, in "
        f"a random sample of people of the development test set (people sampled: {n_rec}). Bars show the mean "
        f"over the {n_learn} base learners of the outcome's ensemble (each of the three learners fitted in each "
        "calibration fold); symbols show the mean over the folds of each learner. SHAP values describe the base "
        "learners before the isotonic calibration step. Inputs are ordered by their mean absolute SHAP value. The "
        f"input \"{D.INPUT_LABELS['male']}\" is sex, 1 for men and 0 for women.")
    notes = [D.abbreviation_note("HbA1c", "SHAP")]
    return publish(fig, "shap_summary", "si", order_of("shap_summary", "si"), title, legend, notes,
                   ["shap_summary.csv"])


def shap_level_label(input_name, level):
    if input_name == "age":
        return f"{GE}{level[:-1]}" if level.endswith("+") else level
    return D.level_label(input_name, level)


def shap_rows(sbl, inputs):
    """Rows of one panel: for each input a header row, then its levels that have a mean SHAP value in at least one
    outcome (levels with fewer than 10 sampled people have none), in order."""
    out = []
    for inp in inputs:
        rows = D.select(sbl, input=inp)
        levels = [lv for lv in dict.fromkeys(rows["level"])
                  if any(math.isfinite(fval(v)) for v in D.select(rows, level=lv)["mean_shap"])]
        if inp != "age":
            levels = [lv for lv in D.ordered_levels(levels)]
            levels = [next(x for x in rows["level"] if D.level_key(x) == k) for k in levels]
        out.append(dict(header=True, input=inp, label=INPUT_HEAD[inp]))
        out += [dict(header=False, input=inp, level=lv, label=shap_level_label(inp, lv)) for lv in levels]
    return out


def figure_shap_levels(store):
    sbl = store("shap_by_level.csv")
    panels = [shap_rows(sbl, inputs) for inputs in SHAP_PANELS]
    fig, axes = F.subplots(1, 2, width="double", height_mm=156)
    omitted = any(D.is_masked(v) for v in sbl["n"])      # levels with 1-9 sampled people have no mean SHAP value
    for j, rows in enumerate(panels):
        ax = axes[j]
        y = np.arange(len(rows))[::-1].astype(float)
        ax.axvline(0, color=F.GREY, linewidth=0.6, zorder=1)
        for o, offset in zip(D.OUTCOMES, SHAP_OFFSETS):
            st = SHAP_STYLE[o]
            for inp in dict.fromkeys(r["input"] for r in rows):
                ys, xs = [], []
                for yy, r in zip(y, rows):
                    if r["header"] or r["input"] != inp:
                        continue
                    cell = D.select(sbl, outcome=o, input=inp, level=r["level"])
                    v = fval(cell["mean_shap"].iloc[0]) if len(cell) == 1 else math.nan
                    ys.append(yy + offset)
                    xs.append(v)
                ax.plot(xs, ys, color=st["color"], linewidth=0.6, zorder=2)
                ax.plot(xs, ys, linestyle="none", marker=st["marker"], markersize=3.2, color=st["color"], zorder=3)
        ax.yaxis.set_major_locator(FixedLocator(y))
        ax.set_yticklabels([r["label"] for r in rows])
        for tick, r in zip(ax.get_yticklabels(), rows):
            if r["header"]:
                tick.set_fontweight("bold")
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(-0.7, len(rows) - 0.3)
        ax.set_xlabel("Mean SHAP value (log-odds scale)")
        F.panel_title(ax, j, SHAP_PANEL_TITLES[j])
    handles = [Line2D([], [], color=SHAP_STYLE[o]["color"], marker=SHAP_STYLE[o]["marker"], markersize=3.2,
                      linewidth=0.6) for o in D.OUTCOMES]
    labels = [OUTCOME_TEXT[(o, "DEV")] for o in D.OUTCOMES]
    fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False)
    title = "Mean SHAP value at each level of each input in the development test set"
    symbols = D.join_and([f"{lower_first(OUTCOME_TEXT[(o, 'DEV')])} ({SHAP_STYLE[o]['shape']})" for o in D.OUTCOMES])
    panels = " ".join(f"{D.panel_label(j)}, {t}." for j, t in enumerate(SHAP_PANEL_TITLES))
    legend = (
        "Mean SHAP value (log-odds scale of the base learners) of the people at each level of each input, for "
        f"{symbols}, in the samples of {D.label('figure', 'si', order_of('shap_summary', 'si'))}. {panels} Values "
        "above 0 "
        "mark levels at which the input's mean contribution to the base learners' log odds (before the isotonic "
        "calibration step) was positive, and values below 0 levels at which it was negative; SHAP values show "
        "associations within the models only. Age is shown in 5-year bands.")
    notes = []
    if omitted:
        notes.append("Levels held by fewer than 10 sampled people are not shown.")
    notes.append(D.abbreviation_note("HbA1c", "SHAP"))
    return publish(fig, "shap_levels", "si", order_of("shap_levels", "si"), title, legend, notes,
                   ["shap_by_level.csv"])


# ================================================================================================ main
def main():
    # first: remove both indexes and every output of their ids and of the ids written here, so that a run that stops
    # leaves no out-of-date legend, image or index (s10 then stops on what is missing)
    for target, ids in (("main", MAIN_ORDER), ("si", SI_ORDER)):
        D.reset_index("figure", target, ids=ids)
    store = Store()
    made, notes = [], []
    # the main figures: both outcomes of the main text, HbA1c first
    label, flow_notes = figure_flow(store, D.MAIN_OUTCOMES, "flow", "main")
    made.append(label)
    notes += flow_notes
    for outcome in D.MAIN_OUTCOMES:
        made.append(figure_roc_calibration(store, "KN_PRIMARY", (outcome,), ROC_FIGURE[outcome], "main",
                                           order_of(ROC_FIGURE[outcome], "main")))
    made.append(figure_subgroups(store, D.MAIN_OUTCOMES, "subgroups", "main"))
    made.append(figure_decision_curves(store))
    made.append(figure_shap_summary(store))
    made.append(figure_shap_levels(store))
    made.append(figure_roc_calibration(store, "DEV_TEST", D.OUTCOMES, "roc_calibration_dev_test", "si",
                                       order_of("roc_calibration_dev_test", "si")))
    for n in dict.fromkeys(notes):
        print("note: " + n)
    worst = max(ROC_AREA, key=lambda c: c[1])
    n_main = sum(1 for m in made if m.startswith("Figure ") and not m.startswith("Figure S"))
    print(f"s09_figures: {n_main} main and {len(made) - n_main} supplementary figures; ROC area check on "
          f"{len(ROC_AREA)} curves, largest |trapezoid area - AUROC| {worst[1]:.5f} ({worst[0]}; tolerance "
          f"{ROC_TOL})")


if __name__ == "__main__":
    D.run(main)
