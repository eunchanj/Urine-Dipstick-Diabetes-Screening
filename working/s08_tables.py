"""Tables 1-3 and the supplementary tables of Data S1, from the aggregate tables only.

Main tables (manuscript/tables/ with tables_index.csv; the three together in manuscript/tables.md), for the primary
outcome only (display.PRIMARY_OUTCOME, HbA1c):
  Table 1 baseline     age, sex, dipstick results, HbA1c and the outcome of the people with an HbA1c result (sample
                       A1C of baseline_characteristics.csv) in the development training and test sets and in KNHANES
                       adults without diagnosed or treated diabetes
  Table 2 performance  AUROC of the four models with the stepwise differences and the ensemble minus the model with
                       age, sex and urine glucose; calibration of the ensemble, with its O:E ratio by the day of the
                       index urinalysis in the development test set; its Youden operating point (performance,
                       model_comparison, calibration, operating_points, sensitivity)
  Table 3 comparators  the two rules, the model thresholds set in the development test set to flag the proportion of
                       people nearest to that of each rule, and, beside the age rule, the ensemble at the thresholds
                       for 90% and 95% sensitivity, in KNHANES (comparators_alert.csv, operating_points.csv)
Data S1 tables (supplement/tables/ with tables_index.csv): SI_ORDER below, numbered by purpose.
Those that show both outcomes give HbA1c first (display.OUTCOMES). Table S5 is the
layout of Table 1 for the whole development cohort and KNHANES sample (sample ANY, both outcomes); Table S7 gives the
calibration and Brier scores of all four models (model_comparison.csv); Tables S14 and S15 are Tables 2 and 3 for the
secondary outcome (glucose), written by the same builders.

Every number shown comes from an aggregate table. The script formats numbers, converts units (mg/dL to mmol/L, % to
mmol/mol) and pools sparse levels: a pooled count is the sum of its levels or, when one of them is masked, the column
total minus the other groups, or the development cohort minus the training set; its share is the count over the
column total. plan_levels() chooses one grouping per input for every table that shows its levels for one sample of
baseline_characteristics.csv (level_plans(): sample ANY for Tables S1 and S5, sample A1C for Table 1), so that
no count of 1-9 is shown and, within a table, no shown value lets one be worked out (from a column total, or between
the development cohort and its training and test sets); block_problems() and hide_for_block() do the same for the other
groups of counts (unknown_ranges(): what a reader can tell of each unknown cell of a group); nested_problems() checks
the rows that show the same group for KN_PRIMARY and KN_ALL (Table S11), whose differences are the adults with
diagnosed or treated diabetes (or status unknown). Subtraction across tables is accepted.

Run (reads working/, writes the output folders next to it; bytecode writing off from the start):
    PYTHONDONTWRITEBYTECODE=1 python s08_tables.py
"""
import aggregate_guard  # noqa: F401  (first statement: refuses individual-level files, records the files opened)

import itertools
import math
import os
import re
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

import display as D

MASKED, GE, TIMES = D.MASKED, D.GE, D.TIMES
BASELINE, LEVELS = "baseline_characteristics.csv", "input_levels.csv"

MAIN_ORDER = {"baseline": 1, "performance": 2, "comparators": 3}
# by purpose: inputs and models; people; more results, both outcomes; all eligible KNHANES adults; secondary outcome
SI_ORDER = {"inputs": 1, "knhanes_codes": 2, "ensemble_details": 3, "lr_coefficients": 4, "baseline_cohort": 5,
            "all_adults_baseline": 6, "model_calibration": 7, "se_thresholds": 8, "comparator_differences": 9,
            "subgroups": 10, "sensitivity_analyses": 11, "all_adults_performance": 12, "all_adults_comparators": 13,
            "performance_glucose": 14, "comparators_glucose": 15}
THRESHOLD_DECIMALS = 4      # every threshold (a predicted risk) is printed to 4 decimals, so that it can be applied
PER_CASE_DECIMALS = 2       # alerts per case (1/PPV), wherever shown
PEOPLE = D.BASELINE_LABELS["persons"]                       # 'People': displayed strings say people, never persons


def si(table_id, cited_from):
    """A supplementary table as cited from a main table (cited_from "main": 'Data S1, Table S6') or from a table of
    Data S1 ("si": 'Table S6', as the figures of Data S1 and s10 cite it). There is no default, so that every call
    says where the citation stands."""
    if cited_from not in D.TARGETS:
        raise ValueError(f"si({table_id!r}): cited_from must be 'main' or 'si', not {cited_from!r}")
    text = D.label("table", "si", SI_ORDER[table_id])
    return f"Data S1, {text}" if cited_from == "main" else text


# ------------------------------------------------------------------------------------------------ small formats
def is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def lc(text):
    """First letter in lower case (labels used inside a sentence), acronyms kept."""
    return text if text[:2].isupper() else text[:1].lower() + text[1:]


def cap(text):
    """First letter in upper case (a label of display.DATASET_LONG at the start of a sentence)."""
    return text[:1].upper() + text[1:]


def join_and(items):
    """The items joined by commas, with 'and' (and no comma) before the last one."""
    items = list(items)
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def threshold_text(cell):
    """A threshold (predicted risk) with THRESHOLD_DECIMALS decimals."""
    return D.fmt(cell, THRESHOLD_DECIMALS)


def sig(text, digits=3):
    """A hyperparameter value: whole numbers as written, other numbers to `digits` significant digits, text as is."""
    t = str(text).strip()
    try:
        d = Decimal(t)
    except InvalidOperation:
        return t
    if not d.is_finite() or d == d.to_integral_value() and "." not in t and "e" not in t.lower():
        return t
    if d == 0:
        return "0"
    q = d.quantize(Decimal(1).scaleb(d.adjusted() - digits + 1), rounding=ROUND_HALF_UP)
    if q.adjusted() > d.adjusted():          # rounding carried into a new digit (0.0999 -> 0.100)
        q = q.quantize(Decimal(1).scaleb(q.adjusted() - digits + 1), rounding=ROUND_HALF_UP)
    return format(q, "f") if q.as_tuple().exponent <= 0 else format(q.quantize(Decimal(1)), "f")


def n_with_pct(n, total, pct_cell=None):
    """'1,234 (12)', '234 (2.9)'; '<10' alone (display.fmt_n_share): the share is the count over the column total,
    rounded once as a percentage that describes people; the pct cell of the aggregate, when given, must agree with the
    count and total to its two decimals."""
    return D.fmt_n_share(n, int(total), pct_cell)


def section(label, ncol, style="**"):
    return [f"{style}{label}{style}"] + [""] * (ncol - 1)


def col_widths(header, rows, cap=40):
    """Separator widths for md_table: the longest cell of a column (the label column capped), at least its longest
    word."""
    def plain(s):
        return re.sub(r"\^[^^]*\^|\*", "", s)
    out = []
    for j in range(len(header)):
        cells = [plain(r[j]) for r in rows if r[j]]
        longest = max([len(c) for c in cells] + [3])
        word = max([len(w) for c in cells + [plain(header[j])] for w in c.split()] + [3])
        out.append(max(word, min(longest, cap if j == 0 else 28)))
    return out


def table(header, rows, align=None):
    align = align or "l" + "r" * (len(header) - 1)
    return D.md_table(header, rows, align=align, widths=col_widths(header, rows))


NA_TEXT = {"NA": "not available"}       # defined in the Abbreviations line of every table that prints NA
SHARE_NOTE = "A share shown as <0.1 is above 0 and below 0.05%."
_MARKS = re.compile(r"\^[a-z]\^")


def shows_na(rows):
    """True when a cell of `rows` shows NA (with or without a note marker)."""
    return any(_MARKS.sub("", c) == D.NA for r in rows for c in r[1:])


def abbreviations(keys, extra=None, rows=()):
    """'Abbreviations: AUROC, area under ...; CI, confidence interval.' (display.ABBREVIATIONS and `extra`); NA is
    added when a cell of `rows` shows it."""
    texts = dict(D.ABBREVIATIONS)
    texts.update(NA_TEXT)
    texts.update(extra or {})
    keys = sorted(set(keys) | ({"NA"} if shows_na(rows) else set()), key=str.lower)
    return "Abbreviations: " + "; ".join(f"{k}, {texts[k]}" for k in keys) + "."


def share_note(rows):
    """SHARE_NOTE when a cell of `rows` shows a share of '<0.1' (display.fmt_share), else an empty string."""
    return SHARE_NOTE if any("(<0.1)" in c for r in rows for c in r) else ""


single = D.single       # the one value that many rows share (n_boot of a table, for example)


def boot_note(n_boot):
    return f"95% CIs: percentile bootstrap with {D.fmt_count(n_boot)} resamples."


_G = D.glucose_text(126)
HOSPITAL, KNHANES = "hospital", "KNHANES"
HBA1C_DEFINITION = f"HbA1c outcome: HbA1c {GE}{D.hba1c_text(6.5)}."
# The glucose outcome in each source. It leaves out its threshold, which the row headings or the title of a table show
# (display.OUTCOME_LABELS); {} takes the threshold in a table whose headings say only 'Glucose'.
GLUCOSE_DEFINITIONS = {
    HOSPITAL: "same-day serum glucose{} in the hospital records, where fasting status was not recorded",
    KNHANES: "fasting plasma glucose{} after a fast of at least 8 h in KNHANES",
}


def outcome_note(outcomes=D.OUTCOMES, sources=(HOSPITAL, KNHANES), threshold=False):
    """The definition of each outcome a table shows, in display order (HbA1c first). sources: where the table's results
    come from, so that a table of KNHANES results alone leaves out the hospital part. threshold: True for a table whose
    headings say only 'Glucose', which then states the glucose threshold here."""
    cut = f" {GE}{_G}" if threshold else ""
    glucose = ", and ".join(GLUCOSE_DEFINITIONS[s].format(cut) for s in sources)
    texts = {"A1C": HBA1C_DEFINITION, "GLU": f"Glucose outcome: {glucose}."}
    return " ".join(texts[o] for o in D.OUTCOMES if o in outcomes)


# each outcome as a word inside a sentence
OUTCOME_WORDS = {"A1C": "HbA1c", "GLU": "glucose"}
# in the notes of every table that shows or names events (the note of Table S10 says it in a sentence of its own)
EVENTS_NOTE = "Events: people with the outcome."


def training_outcome_note():
    """The two outcomes of the development training set, for the tables that show it alone (Tables S3 and S4)."""
    words = {"A1C": f"HbA1c {GE}{D.hba1c_text(6.5)}",
             "GLU": f"same-day serum glucose {GE}{_G}, with fasting status not recorded"}
    return f"Outcomes in the development training set: {join_and(words[o] for o in D.OUTCOMES)}."


def outcome_title(what, population, outcome=None):
    """'<what>: <population>' for a table of both outcomes; for the primary outcome alone, '<what>, for HbA1c >=48
    mmol/mol (6.5%): <population>'; for the secondary outcome (the glucose twin of a main table), 'Secondary outcome,
    glucose >=7.0 mmol/L: ' and the title of both outcomes."""
    if outcome == D.SECONDARY_OUTCOME:
        return f"Secondary outcome, {lc(D.OUTCOME_LABELS[outcome])}: {lc(what)}: {population}"
    return f"{what}{'' if outcome is None else ', for ' + D.OUTCOME_LABELS[outcome]}: {population}"


def outcome_abbreviations(keys, outcomes):
    """`keys` without HbA1c when a table shows the glucose outcome alone."""
    return [k for k in keys if k != "HbA1c" or "A1C" in outcomes]


def kn_labels_note(auroc_caveat=False):
    """The long form of each KNHANES population (display.DATASET_LONG) with the short label (display.DATASET_LABELS)
    that a table shows in its rows or section rows, in the form of the columns note of the model calibration table.
    auroc_caveat: add that the AUROCs of the second population are not estimates for screening (the wording of the
    note of the all-adults performance table)."""
    text = (f"KNHANES populations: {D.DATASET_LONG['KN_PRIMARY']} ({D.DATASET_LABELS['KN_PRIMARY']}) and "
            f"{D.DATASET_LONG['KN_ALL']} ({D.DATASET_LABELS['KN_ALL']}).")
    if auroc_caveat:
        text += (" The second population adds adults with diagnosed or treated diabetes, who are outside the screening "
                 f"target, so its AUROCs are not estimates for screening ({si('all_adults_performance', 'si')}).")
    return text


# ------------------------------------------------------------------------------------------------ aggregate reader
class Sources:
    """Aggregate tables read once through display.read_table."""

    def __init__(self):
        self.cache = {}

    def __call__(self, name):
        if name not in self.cache:
            self.cache[name] = D.read_table(name)
        return self.cache[name]

    def rows(self, name, **equal):
        return D.select(self(name), **equal).to_dict("records")

    def one(self, name, **equal):
        return D.one(self(name), **equal)


# ------------------------------------------------------------------------------------------------ blocks of counts
# A block is a group of count cells whose total a reader knows (a column total, an All row, a data set). The reader
# sees each shown cell, '<10' for a count of 1-9, NA for a blank cell or for a cell hidden here, and the total.
def is_small(v):
    """A masked cell ('<10'), or a count of 1-9 (shown as '<10')."""
    return v == MASKED or (is_int(v) and 1 <= v <= 9)


def unknown_ranges(values, total, hide=()):
    """{index: (lo, hi)}: the counts that each unknown cell of a block can hold for a reader who knows the block's
    total and its shown cells. A masked cell holds 1-9; a blank cell (None) any count; a cell hidden by
    hide_for_block (its index in `hide`) 10 or more, since a count of 1-9 is shown as '<10' and a 0 is never hidden
    there (a hidden 0 counts as known). For the masked cells this is the rule of display.masked_sum_range and
    display.masked_follow. ValueError when the cells cannot add up to the total."""
    t = int(total)
    bounds, known = {}, 0
    for i, v in enumerate(values):
        if is_small(v):
            bounds[i] = (1, 9)
        elif v is None:
            bounds[i] = (0, t)
        elif i in hide and v != 0:
            bounds[i] = (10, t)
        else:
            known += v
    resid = t - known
    low, high = sum(a for a, _ in bounds.values()), sum(b for _, b in bounds.values())
    if not low <= resid <= high:
        raise ValueError("the cells of a block cannot add up to its total")
    return {i: (max(a, resid - (high - b)), min(b, resid - (low - a))) for i, (a, b) in bounds.items()}


def block_problems(shown, total, hidden=()):
    """Why a masked shown count, or a count of 1-9 among the cells of the block that are not shown at all (`hidden`;
    a hidden 0 counts as known), could be worked out from the shown `total` (empty list when none can). `shown`: the
    cells shown (int, '<10', or None for NA)."""
    shown, rest = list(shown), [v for v in hidden if v != 0]
    ranges = unknown_ranges(shown + [None] * len(rest), total)
    fixed = {i for i, (lo, hi) in ranges.items() if lo == hi}
    out = []
    if any(i in fixed and is_small(v) for i, v in enumerate(shown)):
        out.append("a masked count follows from the total")
    if any(len(shown) + j in fixed and is_small(v) for j, v in enumerate(rest)):
        out.append("a hidden count of 1-9 follows from the total")
    return out


def require_block(shown, total, hidden, where):
    """Stop, naming `where`, when block_problems() finds a count that could be worked out, or when the cells of the
    block cannot add up to its total."""
    try:
        problems = block_problems(shown, total, hidden)
    except ValueError as e:                  # the cells cannot add up to the total
        raise ValueError(f"{where}: {e}") from None
    if problems:
        raise ValueError(f"{where}: {problems[0]}; a display decision is needed")


KN_PAIR = ("KN_PRIMARY", "KN_ALL")      # KN_PRIMARY is KN_ALL less the adults with diagnosed or treated diabetes


def nested_problems(inner, outer, where="a group"):
    """The counts of 1-9 that two rows of one table give for the same group of KN_PRIMARY (`inner`) and KN_ALL
    (`outer`): their differences are the people, events and non-events of the group among the adults with diagnosed
    or treated diabetes (or status unknown). inner, outer: (n, events) as shown (int; '<10', a count of 1-9 or None
    is unknown). Each difference is taken when the counts it needs are known: the people from the two n, the events
    from the two events, the non-events from all four. Empty list when no difference is 1-9; ValueError naming
    `where` when KN_PRIMARY holds more than KN_ALL."""
    def known(v):
        return is_int(v) and not is_small(v)
    (n1, e1), (n2, e2) = inner, outer
    diffs = {}
    if known(n1) and known(n2):
        diffs["people"] = n2 - n1
    if known(e1) and known(e2):
        diffs["events"] = e2 - e1
    if all(known(v) for v in (n1, e1, n2, e2)):
        diffs["non-events"] = (n2 - e2) - (n1 - e1)
    if any(d < 0 for d in diffs.values()):
        raise ValueError(f"{where}: more people, events or non-events in KN_PRIMARY than in KN_ALL")
    return [what for what, d in diffs.items() if 1 <= d <= 9]


def require_nested(inner, outer, where):
    """Stop, naming `where`, when nested_problems() finds a difference of 1-9."""
    problems = nested_problems(inner, outer, where)
    if problems:
        raise ValueError(f"{where}: the {problems[0]} of KN_ALL less KN_PRIMARY are 1-9; a display decision is needed")


def hide_for_block(values, total, hide=()):
    """Indexes of the cells of a block to show as NA (those of `hide` and further ones), so that no unknown cell
    (masked, blank or hidden) can be worked out from the block's total (unknown_ranges): while one of them has a
    single possible count, the smallest shown count of 10 or more is hidden too. A 0 is never hidden, since a reader
    who knows that the hidden cells hold 0 or 10 or more could then tell it."""
    hide = set(hide)
    while True:
        if all(lo < hi for lo, hi in unknown_ranges(values, total, hide).values()):
            return hide
        free = [i for i, v in enumerate(values) if i not in hide and is_int(v) and v >= 10]
        if not free:
            raise ValueError("a block cannot be shown without revealing a masked count")
        hide.add(min(free, key=lambda i: values[i]))


def weighted_hidden(unweighted, weighted):
    """True when the weighted row of a WEIGHTED pair of sensitivity.csv (Table S11) shows its n, events and
    prevalence as NA: a count of the pair is masked or blank (unknown, never 0), or the records without a positive
    weight, their events or their non-events number 1-9. s11_numbers withholds the same cells."""
    counts = [D.count(r[c]) for r in (unweighted, weighted) for c in ("n", "events")]
    if not all(is_int(c) for c in counts):
        return True
    dn, de = counts[0] - counts[2], counts[1] - counts[3]
    return any(1 <= x <= 9 for x in (dn, de, dn - de))


# ------------------------------------------------------------------------------------------------ pooled levels
# Columns that show the levels of an input, their totals, and the relations a reader can use between them:
# DEV (development cohort, Table S1) is the training set plus the test set, level by level; KN_PRIMARY is a part of
# KN_ALL. KN of input_levels.csv equals KN_ALL of baseline_characteristics.csv (checked), so it is the same column.
LEVEL_COLUMNS = {"TR": "DEV_TRAIN", "TE": "DEV_TEST", "KP": "KN_PRIMARY", "KA": "KN_ALL", "DEV": "DEV"}
RELATIONS = (("DEV", "TR", "TE"),)
SUBSETS = (("KP", "KA"),)
GRADED_SHOWN = D.GRADED + ("ua_nitrite",)
NUMERIC_INPUTS = ("ua_pH", "ua_sg")
PLAN_INPUTS = GRADED_SHOWN + NUMERIC_INPUTS + ("male",)


def _num(level):
    try:
        return Decimal(D.level_key(level))
    except InvalidOperation:
        return None


def partition(universe, ranges):
    """Levels in order, split into groups: the levels inside one inclusive (lo, hi) range form a group."""
    groups, last = [], None
    for lev in universe:
        x = _num(lev)
        rng = next((r for r in ranges if x is not None and r[0] <= x <= r[1]), None)
        if rng is not None and rng == last:
            groups[-1].append(lev)
        else:
            groups.append([lev])
        last = rng
    return [tuple(g) for g in groups]


def sg_ranges(universe):
    """Display ranges of urine specific gravity: KNHANES records steps of 0.001 and the hospital strip steps of 0.005,
    so values are shown in intervals of 0.005 ending at a strip step (the first interval holds 1.000-1.005)."""
    out = set()
    step, base = Decimal("0.005"), Decimal("1.000")
    for lev in universe:
        x = _num(lev)
        if x is None:
            continue
        hi = base + step * max(1, math.ceil((x - base) / step))
        out.add((base if hi == base + step else hi - step + Decimal("0.001"), hi))
    return tuple(sorted(out))


def _compositions(total, k):
    """k-tuples of whole numbers 1-9 that sum to total."""
    if k == 0:
        if total == 0:
            yield ()
        return
    for first in range(1, 10):
        rest = total - first
        if k - 1 <= rest <= 9 * (k - 1):
            for tail in _compositions(rest, k - 1):
                yield (first,) + tail


def reader_check(texts, totals, limit=500000, where="levels"):
    """Cells shown '<10' that a reader can work out from the shown counts, the column totals and the relations
    between the columns (RELATIONS, SUBSETS): a list of (column, group index). Its errors name `where` (the table
    and input) and, when the counts of one column do not add up, that column."""
    keys = list(texts)
    ngroups = len(next(iter(texts.values())))
    unknown = {k: [i for i, t in enumerate(texts[k]) if t == MASKED] for k in keys}
    known = {k: [None if t == MASKED else int(t.replace(",", "")) for t in texts[k]] for k in keys}
    options = {}
    for k in keys:
        resid = totals[k] - sum(v for v in known[k] if v is not None)
        options[k] = list(_compositions(resid, len(unknown[k])))
        if not options[k]:
            raise ValueError(f"{where}: the shown counts of {LEVEL_COLUMNS.get(k, k)} do not add up to its total")
    active = [k for k in keys if unknown[k]]
    if math.prod(len(options[k]) for k in active) > limit:
        raise ValueError(f"{where}: too many masked cells to check")
    rel = [r for r in RELATIONS if all(x in texts for x in r)]
    sub = [s for s in SUBSETS if all(x in texts for x in s)]
    seen = {(k, i): set() for k in active for i in unknown[k]}
    feasible = False
    for combo in itertools.product(*(options[k] for k in active)):
        full = {k: list(known[k]) for k in keys}
        for k, vals in zip(active, combo):
            for i, v in zip(unknown[k], vals):
                full[k][i] = v
        if any(full[s][i] != full[a][i] + full[b][i] for s, a, b in rel for i in range(ngroups)):
            continue
        if any(full[x][i] > full[y][i] for x, y in sub for i in range(ngroups)):
            continue
        feasible = True
        for k in active:
            for i in unknown[k]:
                seen[(k, i)].add(full[k][i])
    if not feasible:
        raise ValueError(f"{where}: the shown counts contradict the relations between the columns")
    return [ki for ki, vals in seen.items() if len(vals) == 1]


class LevelPlan:
    """Display groups of one input, shared by every table that shows its levels for one sample of
    baseline_characteristics.csv (sample ANY: Tables S1 and S5; sample A1C: Table 1).
    base: the groups given by the starting ranges (the display intervals of specific gravity)."""

    def __init__(self, name, universe, groups, cells, totals, pcts, base=(), sample="ANY"):
        self.name, self.universe, self.groups, self.base = name, universe, groups, tuple(base)
        self.cells, self.totals, self.pcts, self.sample = cells, totals, pcts, sample
        self.where = f"{BASELINE} {sample} {name}"        # the table, sample and input, for the error messages
        self.values = self._resolve()
        self.texts = {k: [self._text(k, i) for i in range(len(groups))] for k in cells}

    def _parts(self, key, i):
        return [self.cells[key].get(lev, 0) for lev in self.groups[i]]

    def _resolve(self):
        val = {k: [sum(p) if all(is_int(x) for x in p) else None
                   for p in (self._parts(k, i) for i in range(len(self.groups)))] for k in self.cells}
        changed = True
        while changed:
            changed = False
            for k, row in val.items():
                open_ = [i for i, v in enumerate(row) if v is None]
                if len(open_) == 1:
                    row[open_[0]] = self.totals[k] - sum(v for v in row if v is not None)
                    changed = True
            for s, a, b in RELATIONS:
                if not all(x in val for x in (s, a, b)):
                    continue
                for i in range(len(self.groups)):
                    trio = [val[s][i], val[a][i], val[b][i]]
                    if trio.count(None) != 1:
                        continue
                    if trio[0] is None:
                        val[s][i] = trio[1] + trio[2]
                    elif trio[1] is None:
                        val[a][i] = trio[0] - trio[2]
                    else:
                        val[b][i] = trio[0] - trio[1]
                    changed = True
        for k, row in val.items():
            for i, v in enumerate(row):
                if v is None:
                    continue
                parts = self._parts(k, i)
                known = sum(x for x in parts if is_int(x))
                masked = sum(1 for x in parts if x == MASKED)
                if not known + masked <= v <= known + 9 * masked:
                    raise ValueError(f"{self.where}: the levels of {LEVEL_COLUMNS.get(k, k)} do not add up "
                                     "to its total")
        for s, a, b in RELATIONS:
            if all(x in val for x in (s, a, b)):
                for i in range(len(self.groups)):
                    trio = (val[s][i], val[a][i], val[b][i])
                    if None not in trio and trio[0] != trio[1] + trio[2]:
                        raise ValueError(f"{self.where}: {LEVEL_COLUMNS[s]} is not {LEVEL_COLUMNS[a]} plus "
                                         f"{LEVEL_COLUMNS[b]}")
        return val

    def _text(self, key, i):
        v = self.values[key][i]
        if v is not None:
            return D.fmt_count(v)
        parts = self._parts(key, i)
        if sum(1 for x in parts if x == MASKED) == 1 and all(x == 0 or x == MASKED for x in parts):
            return MASKED
        return None

    def problems(self):
        """Group indexes that cannot be shown, or whose '<10' a reader could work out."""
        bad = [i for k in self.texts for i, t in enumerate(self.texts[k]) if t is None]
        return bad or [i for _, i in reader_check(self.texts, self.totals, where=self.where)]

    def collapsed(self):
        """True when the only grouping that can be shown is one group holding every level (of several) in every
        column: the input then tells nothing by level, and Table 1 leaves it out (level_plans, left_out)."""
        return len(self.groups) == 1 and len(self.universe) > 1

    def pooled(self):
        """Groups pooled because levels are sparse: every group of several levels, except the display intervals of
        specific gravity as they were given."""
        if self.name == "ua_sg":
            return [g for g in self.groups if g not in self.base]
        return [g for g in self.groups if len(g) > 1]

    def label(self, i):
        universe = self.universe if self.name in NUMERIC_INPUTS else None
        return D.pooled_label(self.name, self.groups[i], universe)

    def show(self, key, i):
        """'n (%)' of group i in column key."""
        text = self.texts[key][i]
        if text == MASKED:
            return MASKED
        g = self.groups[i]
        cell = self.cells[key].get(g[0], 0) if len(g) == 1 else None
        pct = self.pcts[key].get(g[0]) if len(g) == 1 and is_int(cell) and cell > 0 else None
        return n_with_pct(self.values[key][i], self.totals[key], pct)


def plan_levels(name, cells, totals, pcts, ranges=(), sample="ANY"):
    """One grouping of the levels of an input for all the columns given (cells: {column: {level: int or '<10'}}) of
    one sample: start from `ranges` (display.SPARSE_POOLS, or the intervals of specific gravity) and merge a group
    that cannot be shown, or whose '<10' could be worked out, with its smaller neighbour until every column can be
    shown."""
    universe = D.ordered_levels(lev for c in cells.values() for lev in c)
    groups = base = partition(universe, ranges)
    while True:
        plan = LevelPlan(name, universe, groups, cells, totals, pcts, base, sample)
        bad = plan.problems()
        if not bad:
            return plan
        if len(groups) < 2:
            raise ValueError(f"{sample} {name}: no grouping of its levels can be shown")
        i = bad[0]
        size = [sum(c.get(lev, 0) for c in cells.values() for lev in g if is_int(c.get(lev, 0))) for g in groups]
        if i == 0:
            j = 1
        elif i == len(groups) - 1:
            j = i - 1
        else:
            j = i - 1 if size[i - 1] <= size[i + 1] else i + 1
        a, b = sorted((i, j))
        groups = groups[:a] + [groups[a] + groups[b]] + groups[b + 1:]


def plan_inputs(sample):
    """The inputs that level_plans plans for the tables of a sample: for ANY (Tables S1 and S5) PLAN_INPUTS; for
    an outcome's sample (Table 1: TABLE1_SAMPLE) the dipstick inputs of GRADED_SHOWN (Table 1 gives urine pH and
    specific gravity as medians and sex as one row). Table 1 shows by level only those that level_plans keeps."""
    return PLAN_INPUTS if sample == "ANY" else GRADED_SHOWN


def left_out(plans, sample):
    """The dipstick inputs of plan_inputs(sample) that the plans of a sample other than ANY do not hold (their only
    safe grouping is one group of every level: LevelPlan.collapsed); Table 1 names them in a note instead of showing
    them by level."""
    return [name for name in plan_inputs(sample) if name in GRADED_SHOWN and name not in plans]


def level_plans(src, sample="ANY"):
    """(plans, codes): the LevelPlan of every input of plan_inputs(sample), in that order, for the rows of `sample` of
    baseline_characteristics.csv, and the KNHANES codes of each level. For a sample other than ANY, plans holds only
    the inputs that Table 1 shows by level: an input whose only safe grouping is one group of every level
    (LevelPlan.collapsed) is left out (left_out). Every plan covers the five columns of
    LEVEL_COLUMNS of that sample (the numeric inputs only DEV and KA), so that the relations between them (training
    set + test set = development cohort, KN_PRIMARY within KN_ALL) are used and checked sample by sample, also for
    columns that no table of the sample shows (Table 1 shows TR, TE and KP: BASELINE_TABLE_KEYS). Sample ANY: the
    counts of DEV and KA must equal input_levels.csv, which also gives the codes; another sample: codes is empty."""
    totals = {k: D.count(src.one(BASELINE, sample=sample, dataset=ds, variable="persons", level=None)["n"])
              for k, ds in LEVEL_COLUMNS.items()}
    plans, codes = {}, {}
    for name in plan_inputs(sample):
        cells, pcts = {}, {}
        for k, ds in LEVEL_COLUMNS.items():
            rows = [r for r in src.rows(BASELINE, sample=sample, dataset=ds, variable=name) if r["level"] is not None]
            cells[k] = {D.level_key(r["level"]): D.count(r["n"]) for r in rows}
            pcts[k] = {D.level_key(r["level"]): r["pct"] for r in rows}
        if sample == "ANY":
            for source, k in (("DEV", "DEV"), ("KN", "KA")):
                rows = src.rows(LEVELS, source=source, input=name)
                if {D.level_key(r["level"]): D.count(r["n"]) for r in rows} != cells[k]:
                    raise ValueError(f"{LEVELS} {source} {name} differs from {BASELINE} ({LEVEL_COLUMNS[k]})")
            kn_rows = src.rows(LEVELS, source="KN", input=name)
            codes[name] = {D.level_key(r["level"]): r["kn_codes"] for r in kn_rows}
        keys = ("DEV", "KA") if name in NUMERIC_INPUTS else tuple(LEVEL_COLUMNS)
        cells = {k: cells[k] for k in keys}
        universe = D.ordered_levels(lev for c in cells.values() for lev in c)
        ranges = sg_ranges(universe) if name == "ua_sg" else D.SPARSE_POOLS.get(name, ())
        plan = plan_levels(name, cells, {k: totals[k] for k in keys}, {k: pcts[k] for k in keys}, ranges, sample)
        if sample == "ANY" or not plan.collapsed():         # Table 1 leaves out a collapsed input (left_out)
            plans[name] = plan
    return plans, codes


def left_out_note(names, target):
    """'Urine urobilinogen is not shown by level, since its levels with few people could not be grouped without
    merging all of them; Data S1, Table S5 gives its levels in the whole development cohort.'"""
    one = len(names) == 1
    its = "its" if one else "their"
    labels = [D.INPUT_LABELS[n] for n in names]
    return (f"{join_and([labels[0]] + [lc(x) for x in labels[1:]])} {'is' if one else 'are'} not shown by level, since "
            f"{its} levels with few people could not be grouped without merging all of them; "
            f"{si('baseline_cohort', target)} gives {its} levels in the whole development cohort.")


def pooled_note(plans, names):
    """'urine bilirubin, trace or above; urine urobilinogen, negative or normal and 2+ or above' (empty when no input
    has pooled levels)."""
    parts = []
    for name in names:
        plan = plans[name]
        labels = [lc(plan.label(i)) for i, g in enumerate(plan.groups) if g in plan.pooled()]
        if labels:
            parts.append(f"{lc(D.INPUT_LABELS[name])}, {join_and(labels)}")
    return "; ".join(parts)


# ------------------------------------------------------------------------------------------------ Tables 1, S5 and S6
BASE_KEYS = {"TR": "DEV_TRAIN", "TE": "DEV_TEST", "KP": "KN_PRIMARY", "KA": "KN_ALL"}
SOURCE_OF = {"TR": "DEV", "TE": "DEV", "KP": "KN", "KA": "KN"}
OUTCOME_VARIABLE = {"GLU": "glu_label", "A1C": "a1c_label"}
BASELINE_TABLE_KEYS = ("TR", "TE", "KP")        # the columns of Tables 1 and S5
TABLE1_SAMPLE = D.PRIMARY_OUTCOME               # Table 1: the people with a result of the primary outcome (HbA1c)
# the sample of baseline_characteristics.csv that Tables 1 and S5 describe -> (target, id); one builder writes both
BASELINE_TABLES = {TABLE1_SAMPLE: ("main", "baseline"), "ANY": ("si", "baseline_cohort")}
# the measurement of each outcome, as the note on the outcome rows of sample ANY names it (hospital records, KNHANES)
DENOMINATORS = {"A1C": ("HbA1c", "an HbA1c"), "GLU": ("glucose", f"a fasting ({GE}8 h) plasma glucose")}


def all_measured(src, sample, variable, keys):
    """True when every person of `sample` in each column of `keys` has the measurement `variable` (glucose or hba1c
    of baseline_characteristics.csv), from the counts: its n equals the people of the column and its '(not measured)'
    row is 0. The baseline tables then leave out the Measured and Not measured rows of that measurement."""
    for k in keys:
        persons = D.count(src.one(BASELINE, sample=sample, dataset=BASE_KEYS[k], variable="persons", level=None)["n"])
        cells = [D.count(src.one(BASELINE, sample=sample, dataset=BASE_KEYS[k], variable=variable, level=x)["n"])
                 for x in (None, "(not measured)")]
        if cells != [persons, 0]:
            return False
    return True


def baseline_table(src, plans, keys, extras, target, sample="ANY"):
    """Rows and footnotes of Table 1 (keys TR, TE, KP of sample TABLE1_SAMPLE; target 'main'), Table S5 (the same
    keys of sample ANY; 'si') or Table S6 (KA of sample ANY, with the KNHANES extras and without the dipstick levels,
    which Table S1 shows; 'si'). plans: the level plans of the same sample (not read with extras). Sample ANY shows the
    measurements and outcomes of both outcomes, in display order, each outcome as n/N (%) of the people with its
    measurement; an outcome's sample shows its own measurement only, and the outcome as n (%) of the column. Every row
    it shows or checks is read with row() (display.one), so that a missing row stops the script naming the table and
    the row."""
    fn = D.Footnotes()
    ncol = len(keys) + 1
    dev_cols = [k for k in keys if SOURCE_OF[k] == "DEV"]
    kn_cols = [k for k in keys if SOURCE_OF[k] == "KN"]
    outcomes = D.OUTCOMES if sample == "ANY" else (sample,)

    def row(s, k, variable, level=None):
        return src.one(BASELINE, sample=s, dataset=BASE_KEYS[k], variable=variable, level=level)

    def levels(k, variable):
        return {r["level"]: r for r in src.rows(BASELINE, sample=sample, dataset=BASE_KEYS[k], variable=variable)
                if r["level"] is not None}

    def where(k, what):
        return f"{BASELINE} {sample} {BASE_KEYS[k]} {what}"

    persons = {k: D.count(row(sample, k, "persons")["n"]) for k in keys}

    def level_cell(k, variable, level):
        """'n (%)' of one level of the table's sample in column k."""
        r = row(sample, k, variable, level)
        return n_with_pct(r["n"], persons[k], r["pct"])

    rows = [[f"{PEOPLE}, n"] + [D.fmt_count(persons[k]) for k in keys]]
    rows.append(["Age, years, mean (SD)"] + [D.mean_sd(row(sample, k, "age")["mean"], row(sample, k, "age")["sd"], 0)
                                             for k in keys])

    def category_block(title, variable, order, labels, only=None, marker=""):
        """Rows of the levels in `order` (labels from `labels`) of one categorical variable, under a section row
        unless title is None (they then belong to the section row above them)."""
        if title is not None:
            rows.append(section(title + marker, ncol))
        for k in keys:
            if only and SOURCE_OF[k] != only:
                continue
            shown = [D.count(row(sample, k, variable, x)["n"]) for x in order]
            hidden = [D.count(r["n"]) for x, r in levels(k, variable).items() if x not in order]
            require_block(shown, persons[k], hidden, where(k, variable))
        for x in order:
            cells = []
            for k in keys:
                cells.append("" if (only and SOURCE_OF[k] != only) else level_cell(k, variable, x))
            label = labels[x]
            rows.append([label] + cells)

    band_labels = dict(D.AGE_BAND_LABELS)
    if kn_cols:
        band_labels["80+"] += fn.mark("age80", "KNHANES records ages of 80 years or more as 80.")
    category_block("Age group, n (%)", "age_band", list(D.AGE_BAND_LABELS), band_labels)

    women = []
    for k in keys:
        men = D.count(row(sample, k, "male", "1")["n"])
        require_block([D.count(row(sample, k, "male", "0")["n"])], persons[k], [men], where(k, "women"))
        women.append(level_cell(k, "male", "0"))
    rows.append(["Women, n (%)"] + women)

    if not extras:                                          # Table S6 leaves the dipstick levels to Table S1
        names = [name for name in GRADED_SHOWN if name in plans]
        gone = left_out(plans, sample)                      # Table 1: inputs of one group of every level
        pooled = pooled_note(plans, names)
        # sample ANY has the groups of Table S1; another sample may group its levels otherwise
        same = (f"{si('inputs', target)} shows the same rows with the model values and KNHANES codes that each row "
                "holds" if sample == "ANY"
                else f"{si('inputs', target)} gives the model values and KNHANES codes of each level")
        parts = ([f"Levels with few people are shown together so that no cell shows 1-9 people: {pooled}."] if pooled
                 else []) + ([left_out_note(gone, target)] if gone else [])
        marker = fn.mark("pooled", f"{' '.join(parts)} {same}; {si('knhanes_codes', target)} gives the model value of "
                                   "each KNHANES code.") if parts else ""
        rows.append(section("Urine dipstick results, n (%)" + marker, ncol))
        for name in names:
            plan = plans[name]
            rows.append(section(D.INPUT_LABELS[name], ncol, "*"))
            for i in range(len(plan.groups)):
                rows.append([plan.label(i)] + [plan.show(k, i) for k in keys])
    for name, d in (("ua_pH", 1), ("ua_sg", 3)):
        cells = []
        for k in keys:
            r = row(sample, k, name)
            cells.append(D.median_iqr(r["median"], r["q1"], r["q3"], d))
        rows.append([f"{D.INPUT_LABELS[name]}, {D.MEDIAN_LABEL}"] + cells)

    def measured_rows(variable, what):
        """Stop when the measured and not measured counts of a column could give a count of 1-9; True when the
        Measured and Not measured rows are shown (not every person of the sample has the measurement)."""
        for k in keys:
            cells = [D.count(row(sample, k, variable, level)["n"]) for level in (None, "(not measured)")]
            require_block(cells, persons[k], (), where(k, what))
        return not all_measured(src, sample, variable, keys)

    def glucose_block():
        glu_notes = []
        if dev_cols:
            glu_notes.append("Hospital records: same-day serum glucose (fasting status not recorded).")
        if kn_cols:
            glu_notes.append(f"KNHANES: fasting plasma glucose after a fast of at least 8 h; "
                             f"'{D.KN_NO_FASTING_GLUCOSE}' counts adults without such a result (a fast shorter than "
                             f"8 h, a fasting time that was not recorded, or no glucose result).")
        gm = fn.mark("glucose", " ".join(glu_notes))
        rows.append(section("Glucose" + gm, ncol))
        shown = measured_rows("glucose", "glucose")
        glu = {k: row(sample, k, "glucose") for k in keys}
        if shown:
            rows.append(["Measured, n (%)"] + [n_with_pct(glu[k]["n"], persons[k], glu[k]["pct"]) for k in keys])
        rows.append(["mmol/L, mean (SD)"] + [
            f"{D.fmt(D.glucose_mmol(glu[k]['mean']), 1)} ({D.fmt(D.glucose_sd_mmol(glu[k]['sd']), 1)})" for k in keys])
        rows.append([f"mmol/L, {D.MEDIAN_LABEL}"] + [
            D.median_iqr(D.glucose_mmol(glu[k]["median"]), D.glucose_mmol(glu[k]["q1"]), D.glucose_mmol(glu[k]["q3"]), 1)
            for k in keys])
        if shown and dev_cols:
            rows.append([f"{D.NOT_MEASURED}, n (%)"] + [level_cell(k, "glucose", "(not measured)") if k in dev_cols
                                                        else "" for k in keys])
        if shown and kn_cols:
            rows.append([f"{D.KN_NO_FASTING_GLUCOSE}, n (%)"] + [level_cell(k, "glucose", "(not measured)")
                                                                 if k in kn_cols else "" for k in keys])

    def hba1c_block():
        rows.append(section("HbA1c", ncol))
        shown = measured_rows("hba1c", "HbA1c")
        hb = {k: row(sample, k, "hba1c") for k in keys}
        if shown:
            rows.append(["Measured, n (%)"] + [n_with_pct(hb[k]["n"], persons[k], hb[k]["pct"]) for k in keys])
        rows.append(["mmol/mol, mean (SD)"] + [
            f"{D.fmt(D.hba1c_mmol(hb[k]['mean']), 0)} ({D.fmt(D.hba1c_sd_mmol(hb[k]['sd']), 0)})" for k in keys])
        rows.append([f"mmol/mol, {D.MEDIAN_LABEL}"] + [
            D.median_iqr(D.hba1c_mmol(hb[k]["median"]), D.hba1c_mmol(hb[k]["q1"]), D.hba1c_mmol(hb[k]["q3"]), 0)
            for k in keys])
        rows.append(["%, mean (SD)"] + [D.mean_sd(hb[k]["mean"], hb[k]["sd"], 1) for k in keys])
        if shown:
            rows.append([f"{D.NOT_MEASURED}, n (%)"] + [level_cell(k, "hba1c", "(not measured)") for k in keys])

    for outcome in outcomes:
        {"GLU": glucose_block, "A1C": hba1c_block}[outcome]()

    if sample == "ANY":
        denominators = []
        if dev_cols:
            denominators.append(f"a same-day {' or '.join(DENOMINATORS[o][0] for o in outcomes)} in the hospital "
                                "records")
        if kn_cols:
            denominators.append(f"{' or '.join(DENOMINATORS[o][1] for o in outcomes)} in KNHANES")
        om = fn.mark("outcomes", "n/N: people with the outcome among those with the measurement (N): "
                                 + " and ".join(denominators) + ".")
        rows.append(section("Outcomes, n/N (%)" + om, ncol))
    for outcome in outcomes:
        cells = []
        for k in keys:
            total = D.count(row(outcome, k, "persons")["n"])
            pos, neg = (row(outcome, k, OUTCOME_VARIABLE[outcome], x) for x in ("1", "0"))
            ev = D.count(pos["n"])
            require_block([ev], total, [D.count(neg["n"])], f"{BASELINE} {outcome} {BASE_KEYS[k]} events")
            if outcome == sample:           # n (%) of the column: every person of the sample has the outcome
                if D.count(row(outcome, k, OUTCOME_VARIABLE[outcome], "(not measured)")["n"]) != 0:
                    raise ValueError(f"{where(k, OUTCOME_VARIABLE[outcome])}: '(not measured)' is not 0 in the "
                                     "outcome's own sample")
            shown = n_with_pct(ev, total, pos["pct"])
            if outcome == sample or shown in (MASKED, D.NA):
                cells.append(shown)
            else:
                n_txt, pct_txt = shown.split(" (", 1)
                cells.append(f"{n_txt}/{D.fmt_count(total)} ({pct_txt}")
        rows.append([D.OUTCOME_LABELS[outcome] + ("" if sample == "ANY" else ", n (%)")] + cells)

    if dev_cols:
        cells = []
        for k in keys:
            if k not in dev_cols:
                cells.append("")
                continue
            other = D.count(row(sample, k, "checkup_day", "0")["n"])
            require_block([D.count(row(sample, k, "checkup_day", "1")["n"])], persons[k], [other],
                          where(k, "checkup day"))
            cells.append(level_cell(k, "checkup_day", "1"))
        rows.append(section(f"{D.BASELINE_LABELS['index_urinalysis']}, n (%)", ncol))
        rows.append([D.BASELINE_LABELS["checkup_day"]] + cells)
        category_block(None, "urine_period", list(D.URINE_PERIOD_LABELS),
                       {k: f"In {v}" for k, v in D.URINE_PERIOD_LABELS.items()}, only="DEV")
    if kn_cols:
        category_block(f"{D.BASELINE_LABELS['period']}, n (%)", "period", list(D.PERIOD_LABELS), D.PERIOD_LABELS,
                       only="KN")
    if extras:
        cells = []
        for k in keys:
            r = row(sample, k, "fast_hours")
            cells.append(D.median_iqr(r["median"], r["q1"], r["q3"], 0))
        rows.append([f"{D.BASELINE_LABELS['fast_hours']}, {D.MEDIAN_LABEL}"] + cells)
        category_block(f"{D.BASELINE_LABELS['fasted_8h']}, n (%)", "fasted_8h", ["1", "0", "(missing)"],
                       {"1": "Yes", "0": "No", "(missing)": D.MISSING_LABEL})
        for variable in ("diagnosis", "treatment"):
            present = [x for x in ("yes", "no", "not_applicable", "unknown")
                       if any(D.count(row(sample, k, variable, x)["n"]) != 0 for k in keys)]
            title = D.BASELINE_LABELS[variable]
            if variable == "treatment":
                title += fn.mark("treatment", "Insulin or diabetes pills, from two survey items asked after a "
                                              "diagnosis of diabetes: yes when either item was yes, then unknown, "
                                              "then no; not applicable when both items were coded not applicable.")
            category_block(f"{title}, n (%)", variable, present, D.MEANING_LABELS)
    return rows, fn


KN_ELIGIBLE = ("eligible adults (aged 19 years or older, all 11 inputs recorded, not pregnant) without diagnosed or "
               "treated diabetes")
KN_UNKNOWN_LEFT_OUT = "(adults whose diagnosis or treatment was unknown are left out)"
CONVERSIONS = {"A1C": D.HBA1C_NOTE, "GLU": D.GLUCOSE_NOTE}     # only in the tables with converted means and SDs


def write_baseline(src, plans, sample):
    """Table 1 (sample TABLE1_SAMPLE: the people with an HbA1c result; plans of that sample) or Table S5 (sample
    ANY: the whole development cohort and the eligible KNHANES adults without diagnosed or treated diabetes, with
    both outcomes; plans of sample ANY), from one builder (BASELINE_TABLES)."""
    target, table_id = BASELINE_TABLES[sample]
    keys = BASELINE_TABLE_KEYS
    rows, fn = baseline_table(src, plans, keys, extras=False, target=target, sample=sample)
    header = ["Characteristic"] + [D.DATASET_LABELS[BASE_KEYS[k]] for k in keys]
    all_adults = f"{si('all_adults_baseline', target)} describes {D.DATASET_LONG['KN_ALL']}"
    if sample == "ANY":
        notes = [("Values are n (%) unless stated otherwise. The development training and test sets are the people "
                  f"of the development cohort (hospital records); {main_table('baseline')} describes those with a "
                  "same-day HbA1c. The index urinalysis is each person's first urinalysis in the hospital records. "
                  f"The KNHANES column holds {KN_ELIGIBLE} {KN_UNKNOWN_LEFT_OUT}; {all_adults}.")]
        conversions = [CONVERSIONS[o] for o in D.OUTCOMES]
        title = ("Characteristics of the whole development cohort, in its training and test sets (hospital records), "
                 f"and of {D.DATASET_LONG['KN_PRIMARY']}, with the HbA1c and glucose outcomes")
        sources = [BASELINE, LEVELS]
    else:
        notes = [("Values are n (%) unless stated otherwise. Each column holds the people of its set with an HbA1c "
                  "result. The index urinalysis is each person's first urinalysis in the hospital records. "
                  "Development training and test sets (hospital records): the people with a same-day HbA1c, measured "
                  "on the day of the index urinalysis; the two sets were split from the whole development cohort, "
                  f"which {si('baseline_cohort', target)} describes, including the people without a same-day HbA1c. "
                  f"KNHANES column: {KN_ELIGIBLE} who had an HbA1c result {KN_UNKNOWN_LEFT_OUT}; {all_adults}.")]
        conversions = [CONVERSIONS[sample]]
        title = ("Characteristics of the people with an HbA1c result: development training and test sets (hospital "
                 f"records) and {D.DATASET_LONG['KN_PRIMARY']}")
        sources = [BASELINE]
    notes += [share_note(rows)] + fn.lines() + conversions + [
        abbreviations(["HbA1c", "KNHANES", "SD"], rows=rows)]
    order = (MAIN_ORDER if target == "main" else SI_ORDER)[table_id]
    return dict(kind="table", id=table_id, title=title, markdown=table(header, rows), notes=notes, sources=sources,
                target=target, order=order)


def write_all_adults_baseline(src):
    keys = ("KA",)
    rows, fn = baseline_table(src, {}, keys, extras=True, target="si")
    header = ["Characteristic", D.DATASET_LABELS["KN_ALL"]]
    notes = [("Values are n (%) unless stated otherwise. Eligible KNHANES adults: aged 19 years or older, all 11 "
              "inputs recorded, not pregnant, with or without diagnosed or treated diabetes "
              f"({D.DATASET_LONG['KN_PRIMARY']} are described in {si('baseline_cohort', 'si')}, and those of them "
              f"with an HbA1c result in {main_table('baseline')}). The urine dipstick results of these adults, level "
              f"by level, are in {si('inputs', 'si')}.")] + [share_note(rows)]
    notes += fn.lines() + [CONVERSIONS[o] for o in D.OUTCOMES] + [
        abbreviations(["HbA1c", "KNHANES", "SD"], rows=rows)]
    title = f"Characteristics of {D.DATASET_LONG['KN_ALL']}"
    return dict(kind="table", id="all_adults_baseline", title=title, markdown=table(header, rows), notes=notes,
                sources=[BASELINE], target="si", order=SI_ORDER["all_adults_baseline"])
# ------------------------------------------------------------------------------------------------ Table S1
def write_inputs(src, plans, codes):
    header = ["Input and level", "Model value", "KNHANES codes", f"{D.DATASET_LABELS['DEV']}, n (%)",
              f"{D.DATASET_LABELS['KN_ALL']}, n (%)"]
    rows = []
    for name in GRADED_SHOWN + NUMERIC_INPUTS + ("male",):
        plan = plans[name]
        rows.append(section(D.INPUT_LABELS[name] if name != "male" else "Sex", len(header), "*"))
        for i, g in enumerate(plan.groups):
            if name in NUMERIC_INPUTS:
                value, code = "", ""
            else:
                value = ", ".join(D.level_key(x) for x in g)
                code = ", ".join(c.strip() for x in g for c in (codes[name].get(x) or "").split(",") if c.strip())
            label = plan.label(i) if name != "male" else D.LEVEL_LABELS["male"][g[0]]
            rows.append([label, value, code, plan.show("DEV", i), plan.show("KA", i)])
    pooled = pooled_note(plans, PLAN_INPUTS)
    sizes = plans["male"].totals                # the column totals, which the level plans already count as known
    notes = [(f"Development cohort: {D.fmt_count(sizes['DEV'])} people, the training and test sets together (hospital "
              f"records). KNHANES: {D.fmt_count(sizes['KA'])} eligible adults (aged 19 years or older, all 11 inputs "
              "recorded, not pregnant), including those with diagnosed or treated diabetes. Model value: the value an "
              "input takes in the models; dipstick grades are coded 0 (negative), 0.5 (trace), 1, 2 and 3 (1+ to 3+ or "
              "above), and urobilinogen 0.5 holds the normal readings. KNHANES codes: the survey codes seen at that "
              "level among eligible adults (sex: 1, men; 2, women).")]
    if pooled:
        notes.append(f"Levels with few people are shown together so that no cell shows 1-9 people: {pooled}; a "
                     f"pooled row lists its model values and codes. {si('knhanes_codes', 'si')} gives the codes by "
                     "survey year.")
    notes.append("Urine pH and specific gravity enter the models as recorded. Specific gravity is recorded in steps "
                 "of 0.001 in KNHANES and in strip steps of 0.005 in the hospital records; it is shown here in "
                 "intervals of 0.005 that end at a strip step.")
    notes += [share_note(rows), abbreviations(["KNHANES"], rows=rows)]
    title = ("Inputs of the models: levels, model values and KNHANES codes, with counts of people by level for the "
             f"development cohort and for {D.DATASET_LONG['KN_ALL']}")
    return dict(kind="table", id="inputs", title=title, markdown=table(header, rows, "lllrr"), notes=notes,
                sources=[LEVELS, BASELINE], target="si", order=SI_ORDER["inputs"])


# ------------------------------------------------------------------------------------------------ Table S2
CODE_INPUTS = D.GRADED + ("ua_nitrite", "ua_pH")


def code_order(code):
    x = _num(code)
    return (x is None, x if x is not None else Decimal(0), code)


def write_knhanes_codes(src):
    rows_all = src.rows("knhanes_coding.csv", section="dipstick")
    years = sorted({r["year"] for r in rows_all}, key=int)
    header = ["KNHANES code", "Model value"] + years
    rows = []
    for name in CODE_INPUTS:
        part = [r for r in rows_all if r["target"] == name]
        if not part:
            continue
        variables = sorted({r["variable"] for r in part})
        rows.append(section(f"{D.INPUT_LABELS[name]} ({', '.join(variables)})", len(header), "*"))
        hide_zero = name != "ua_pH"
        codes = sorted({r["code"] for r in part if r["code"] != "blank" and not (hide_zero and r["code"] == "0")},
                       key=code_order)
        for code in codes:
            maps = {r["maps_to"] for r in part if r["code"] == code}
            if len(maps) != 1:
                raise ValueError(f"{name} code {code}: more than one model value")
            m = maps.pop()
            if m == "missing":
                value = D.MISSING_LABEL
            elif name == "ua_pH":
                value = D.level_label(name, m)
            else:
                value = f"{D.level_key(m)} ({D.level_label(name, m)})"
            cells = []
            for y in years:
                hit = [r for r in part if r["year"] == y and r["code"] == code]
                if len(hit) > 1:
                    raise ValueError(f"knhanes_coding.csv: {len(hit)} rows for {name} code {code} in {y}")
                cells.append(D.fmt_count(hit[0]["n_adults"]) if hit else "0")
            rows.append([code, value] + cells)
    sg = src.rows("knhanes_coding.csv", section="dipstick", target="ua_sg")
    fine = all(any(_num(r["code"]) is not None and (_num(r["code"]) * 1000) % 5 != 0
                   and D.count(r["n_adults"]) != 0 for r in sg if r["year"] == y) for y in years)
    sg_text = ("Urine specific gravity is recorded as a value in steps of 0.001 in every survey year and enters the "
               "models as recorded." if fine else "Urine specific gravity enters the models as recorded.")
    # the total over all years gives no year's negative readings: the rows of each input leave at least one code a year
    # unlisted beside its masked cells
    adults = D.fmt_count(src.one("cohort_flow.csv", key="kn_adult")["n"])
    n_years = {9: "nine"}.get(len(years), len(years))
    notes = [("Adults (aged 19 years or older) in each survey year with each urine dipstick code, as written in the "
              f"survey files, and the value it takes in the models ({adults} adults over the {n_years} survey years). "
              "Negative readings (code 0, and for urobilinogen "
              "the normal code 0) and missing results are not listed, since with the number of adults in a survey "
              "year they would give the counts of 1-9 (shown as <10) by subtraction. " + sg_text),
             abbreviations(["KNHANES"], rows=rows)]
    title = "KNHANES urine dipstick codes by survey year"
    return dict(kind="table", id="knhanes_codes", title=title, markdown=table(header, rows, "ll" + "r" * len(years)),
                notes=notes, sources=["knhanes_coding.csv", "cohort_flow.csv"], target="si",
                order=SI_ORDER["knhanes_codes"])


# ------------------------------------------------------------------------------------------------ Table S3
LEARNER_LABELS = {"lgb": "LightGBM", "xgb": "XGBoost", "cat": "CatBoost"}
LIBRARY_LABELS = {"lightgbm": "LightGBM", "xgboost": "XGBoost", "catboost": "CatBoost", "optuna": "Optuna",
                  "scikit-learn": "scikit-learn"}
QUIET_PARAMS = ("verbose", "verbosity", "n_jobs", "thread_count", "use_label_encoder")


def search_text(text):
    """'int 100-300 step 50' -> '100-300 (integer, step 50)'; 'float 0.02-0.1 log' -> '0.02-0.1 (log scale)'."""
    if text is None:
        return "Not tuned"
    m = re.fullmatch(r"(int|float) (\S+?)-(\S+?)(?: step (\S+))?( log)?", text.strip())
    if not m:
        raise ValueError(f"unknown search space {text!r}")
    kind, lo, hi, step, log = m.groups()
    extra = (["integer"] if kind == "int" else []) + ([f"step {step}"] if step else []) + (["log scale"] if log
                                                                                          else [])
    return f"{lo}-{hi}" + (f" ({', '.join(extra)})" if extra else "")


def versions_text(text):
    parts = []
    for item in str(text).split(";"):
        lib, _, ver = item.partition("=")
        parts.append(f"{LIBRARY_LABELS.get(lib.strip(), lib.strip())} {ver.strip()}")
    return "; ".join(parts)


def write_ensemble_details(src):
    ts = {o: src.one("train_summary.csv", outcome=o) for o in D.OUTCOMES}
    hp = src.rows("hyperparameters.csv")
    header = ["Item", "Search space"] + [D.OUTCOME_SHORT[o] for o in D.OUTCOMES]
    rows = [section("Training (development training set)", 4)]

    def both(fn_):
        return [fn_(ts[o]) for o in D.OUTCOMES]

    rows.append([f"{PEOPLE}, n", ""] + both(lambda t: D.fmt_count(t["n_train"])))
    rows.append(["Events, n (%)", ""] + both(lambda t: n_with_pct(t["events_train"], t["n_train"],
                                                                  D.fmt_pct(t["prevalence_train"], 2, None))))
    rows.append(["Optuna trials per learner", ""] + both(lambda t: t["trials_per_learner"]))
    rows.append(["Cross-validation folds for tuning (stratified)", ""] + both(lambda t: t["tuning_folds"]))
    rows.append(["Sampler (seed)", ""] + both(lambda t: f"{t['sampler']} ({t['seed']})"))
    rows.append(["Voting of the three learners", ""] + both(lambda t: t["voting"].capitalize()))
    rows.append(["Calibration (folds)", ""] + both(lambda t: f"{t['calibration'].capitalize()} "
                                                             f"({t['calibration_folds']})"))
    rows.append(["Class weighting", ""] + both(lambda t: t["class_weighting"].capitalize()))
    rows.append(["Fewest events in a calibration fold", ""] + both(lambda t: D.fmt_count(
        t["calibration_fold_events_min"])))
    for lr in ("lgb", "xgb", "cat"):
        rows.append([f"Best mean cross-validation AUROC: {LEARNER_LABELS[lr]}", ""] + both(
            lambda t, lr=lr: D.fmt(t[f"cv_auroc_{lr}"], 3)))
    vers = {versions_text(ts[o]["versions"]) for o in D.OUTCOMES}
    if len(vers) != 1:
        raise ValueError("the two ensembles were fitted with different software versions")
    for learner in ("lgb", "xgb", "cat"):
        rows.append(section(LEARNER_LABELS[learner], 4))
        params = []
        for r in hp:
            if r["learner"] == learner and r["param"] not in QUIET_PARAMS and r["param"] not in params:
                params.append(r["param"])
        for p in params:
            got = {o: [r for r in hp if r["learner"] == learner and r["param"] == p and r["outcome"] == o]
                   for o in D.OUTCOMES}
            searches = {r["search"] for o in D.OUTCOMES for r in got[o]}
            if len(searches) != 1 or any(len(got[o]) != 1 for o in D.OUTCOMES):
                raise ValueError(f"{learner} {p}: one row per outcome with one search space expected")
            rows.append([p, search_text(searches.pop())] + [sig(got[o][0]["value"]) for o in D.OUTCOMES])
    notes = [("The ensemble averages the predicted probabilities of LightGBM, XGBoost and CatBoost (soft voting) "
              "and is calibrated by isotonic regression in cross-validation folds; the final prediction is the mean "
              "of the calibrated fold ensembles. Hyperparameters were tuned by Optuna on the mean AUROC of "
              "stratified cross-validation in the development training set; values are shown to three significant "
              "digits. Settings that only control messages, threads or the encoding of the class labels are not "
              f"listed. Software: {vers.pop()}. {training_outcome_note()} {EVENTS_NOTE}"),
             abbreviations(["AUROC", "HbA1c", "TPE"], {"TPE": "tree-structured Parzen estimator"}, rows)]
    title = "The ensemble: training, tuned hyperparameters and settings of the three learners"
    return dict(kind="table", id="ensemble_details", title=title, markdown=table(header, rows, "llrr"), notes=notes,
                sources=["train_summary.csv", "hyperparameters.csv"], target="si", order=SI_ORDER["ensemble_details"])


# ------------------------------------------------------------------------------------------------ Table S4
LR_MODELS = ("LR_AGESEX", "LR_AGESEX_UGLU", "LR11")


def write_lr_coefficients(src):
    fn = D.Footnotes()
    header = ["Term"] + [f"{D.OUTCOME_SHORT[o]}: {w}" for o in D.OUTCOMES for w in ("standardised", "per unit")]
    rows, sizes = [], {}
    for o in D.OUTCOMES:
        rs = src.rows("lr_coefficients.csv", outcome=o)
        sizes[o] = (single([D.count(r["n_train"]) for r in rs], "n_train"),
                    single([D.count(r["events_train"]) for r in rs], "events_train"))
    for m in LR_MODELS:
        rows.append(section(D.MODEL_LABELS[m], 5))
        terms = [r["term"] for r in src.rows("lr_coefficients.csv", outcome=D.OUTCOMES[0], model=m)]
        for term in terms:
            cells = []
            for o in D.OUTCOMES:
                r = src.one("lr_coefficients.csv", outcome=o, model=m, term=term)
                cells.append(D.fmt(r["coef_std"], 3))
                unit = D.fmt(r["coef_unit"], 4)
                if unit == D.NA:
                    unit += fn.mark("na", "Not shown: fewer than 10 people in the training set at one value of "
                                          "this input.")
                cells.append(unit)
            label = "Intercept" if term == "(intercept)" else D.INPUT_LABELS[term]
            rows.append([label] + cells)
    fitted = "; ".join(f"{OUTCOME_WORDS[o]}: {D.fmt_count(sizes[o][0])} people, {D.fmt_count(sizes[o][1])} events"
                       for o in D.OUTCOMES)
    notes = [(f"Fitted in the development training set ({fitted}) with an L2 (ridge) penalty on the standardised "
              f"coefficients. {training_outcome_note()} {EVENTS_NOTE} Standardised: per standard deviation of the "
              "input in the training set (intercept: at the training means). Per unit: per increase of 1 in the "
              "model value (dipstick grades coded 0, 0.5, 1, 2 and 3, so that negative to trace and trace to 1+ are "
              "each an increase of 0.5 and add half the coefficient to the log odds), per unit of pH and of specific "
              "gravity, per year of age, and men versus women; the per-unit intercept applies to the uncentred "
              "inputs, so that the log odds is the intercept plus the sum of each per-unit coefficient times the "
              "input.")] + fn.lines() + [abbreviations(["HbA1c"], rows=rows)]
    title = "Coefficients of the logistic regression comparators"
    return dict(kind="table", id="lr_coefficients", title=title, markdown=table(header, rows), notes=notes,
                sources=["lr_coefficients.csv"], target="si", order=SI_ORDER["lr_coefficients"])


# ------------------------------------------------------------------------------------------------ Tables 2, S12 and S14
PERF_MODELS = ("LR_AGESEX", "LR_AGESEX_UGLU", "LR11", "ENS")
# besides the stepwise rows, the ensemble against age, sex and urine glucose
SECOND_STEP = ("ENS", "LR_AGESEX_UGLU")
COLUMN_DATASET = {"DEV_TEST": "development test set", "KN_PRIMARY": D.DATASET_LABELS["KN_PRIMARY"],
                  "KN_ALL": D.DATASET_LABELS["KN_ALL"]}
NA_COUNT_NOTE = "Not shown because a cell of the two-by-two table of alerts and outcomes held 1-9 people."
# calibration measures: (row label, column of calibration.csv and model_comparison.csv, decimals), and their terms
CAL_MEASURES = (("O:E ratio", "oe", 2), ("Calibration-in-the-large", "citl", 2), ("Calibration slope", "slope", 2),
                ("Brier score", "brier", 3), ("Scaled Brier score", "scaled_brier", 3))
CALIBRATION_TERMS = (
    "O:E, observed events divided by the sum of the predicted risks; calibration-in-the-large, intercept of a "
    "logistic recalibration with the slope held at 1 (ideal 0; negative when the predicted risks are too high); "
    "calibration slope, slope on the log odds of the predicted risk (ideal 1; above 1 when predicted risks are too "
    "close together, below 1 when too spread out; a predicted risk of exactly 0 or 1 "
    "enters at log odds of -20.7 or 20.7); scaled Brier score, the share of the Brier score of predicting the "
    f"prevalence for every person, prevalence {TIMES} (1 - prevalence), that the model removes (ideal 1; 0 when it "
    "removes none; negative when it does worse).")
CHECKUP_GROUPS = (("Checkup day", "on a health check-up day"), ("Other day", "on another day"))


def main_table(table_id):
    """'Table 2' for a main table id."""
    return D.label("table", "main", MAIN_ORDER[table_id])


def by_outcome(main_id, twin_id):
    """'Table 2 for HbA1c and Table S14 for glucose': a main table of the primary outcome and its twin in Data S1 for
    the secondary outcome, as a table of Data S1 cites them."""
    return (f"{main_table(main_id)} for {OUTCOME_WORDS[D.PRIMARY_OUTCOME]} and {si(twin_id, 'si')} for "
            f"{OUTCOME_WORDS[D.SECONDARY_OUTCOME]}")


def performance_tables():
    """'Tables 2, S12 and S14': the tables with the ensemble's results in each whole data set, as a table of Data S1
    cites them."""
    labels = (main_table("performance"), si("all_adults_performance", "si"), si("performance_glucose", "si"))
    return "Tables " + join_and(t.split(" ", 1)[1] for t in labels)


def place(tables, key):
    """(target, id, order) of the table that `tables` ({key: (target, id)}) gives for `key`."""
    target, table_id = tables[key]
    return target, table_id, (MAIN_ORDER if target == "main" else SI_ORDER)[table_id]


def column_header(outcome, dataset):
    return f"{D.OUTCOME_SHORT[outcome]}: {COLUMN_DATASET[dataset]}"


def na_mark(text, fn, note=NA_COUNT_NOTE, key="na"):
    """NA with the marker of `note` (an estimate withheld because of a count of 1-9); other texts unchanged."""
    return text + fn.mark(key, note) if text == D.NA else text


def checkup_rows(src, cols, fn, boots, target):
    """The O:E ratio of the ensemble by the day of the index urinalysis (sensitivity.csv, CHECKUP_DAY) in the
    development test set columns; blank in the KNHANES columns. target: where the table stands ('main' or 'si')."""
    ref = si("sensitivity_analyses", target)
    km = fn.mark("checkup", "Development test set only (blank for KNHANES): the O:E ratio above is for the whole "
                            f"set, and these rows split it by the day of the index urinalysis ({ref}).")
    out = []
    for group, words in CHECKUP_GROUPS:
        cells = []
        for c in cols:
            if c[1] != "DEV_TEST":
                cells.append("")
                continue
            r = src.one("sensitivity.csv", analysis="CHECKUP_DAY", outcome=c[0], dataset="DEV_TEST", model="ENS",
                        subgroup=group)
            if r["n_boot"] is not None:
                boots.append(D.count(r["n_boot"]))
            t = D.fmt_ci(r["oe"], r["oe_lo"], r["oe_hi"], 2)
            cells.append(t + fn.mark("checkup_few", "Fewer than 10 people, events or non-events in a group: counts "
                                                    f"only ({ref}).") if t == D.NA else t)
        out.append([f"O:E ratio, index urinalysis {words}{km}"] + cells)
    return out


def performance_table(src, cols, target):
    fn = D.Footnotes()
    ncol = len(cols) + 1
    perf = {c: src.one("performance.csv", outcome=c[0], dataset=c[1], model="ENS") for c in cols}
    cal = {c: src.one("calibration.csv", outcome=c[0], dataset=c[1], model="ENS") for c in cols}
    you = {c: src.one("operating_points.csv", outcome=c[0], dataset=c[1], model="ENS", threshold_name="YOUDEN")
           for c in cols}

    def mc(c, m, b=None):
        if b is None:
            return src.one("model_comparison.csv", row_type="model", outcome=c[0], dataset=c[1], model=m)
        return src.one("model_comparison.csv", row_type="delta", outcome=c[0], dataset=c[1], model=m, model_b=b)

    for c in cols:
        a, b = D.num(perf[c]["auroc"]), D.num(mc(c, "ENS")["auroc"])
        if a is None or b is None or abs(a - b) > 1e-9:
            raise ValueError(f"{c}: ensemble AUROC differs between performance.csv and model_comparison.csv")
    rows = [[f"{PEOPLE} (events), n"] + [f"{D.fmt_count(perf[c]['n'])} ({D.fmt_count(perf[c]['events'])})"
                                         for c in cols]]
    rows.append(["Prevalence, %"] + [D.fmt_pct(perf[c]["prevalence"]) for c in cols])
    rows.append(["Ensemble, mean predicted risk, %"] + [D.fmt_pct(cal[c]["mean_pred"]) for c in cols])
    rows.append(section("Discrimination, AUROC (95% CI)", ncol))
    dm = fn.mark("delta", "Difference in AUROC with its paired bootstrap 95% CI: the model minus the model above it, "
                          "or the ensemble minus the model named.")
    pm = fn.mark("delong", "DeLong test for two correlated AUROCs.")
    previous = None
    for m in PERF_MODELS:
        rows.append([D.MODEL_LABELS[m]] + [D.fmt_ci(mc(c, m)["auroc"], mc(c, m)["auroc_lo"], mc(c, m)["auroc_hi"], 3)
                                           for c in cols])
        if previous:
            d = {c: mc(c, m, previous) for c in cols}
            rows.append([f"Difference from the model above (95% CI){dm}"] + [
                D.fmt_ci(d[c]["delta"], d[c]["delta_lo"], d[c]["delta_hi"], 3, signed=True) for c in cols])
            rows.append([f"P value{pm}"] + [D.fmt_p(d[c]["delong_p"]) for c in cols])
        previous = m
    first, second = SECOND_STEP
    d = {c: mc(c, first, second) for c in cols}
    rows.append([f"{D.MODEL_LABELS[first]} minus {lc(D.MODEL_LABELS[second])} (95% CI){dm}"] + [
        D.fmt_ci(d[c]["delta"], d[c]["delta_lo"], d[c]["delta_hi"], 3, signed=True) for c in cols])
    rows.append([f"P value{pm}"] + [D.fmt_p(d[c]["delong_p"]) for c in cols])
    cm = fn.mark("calibration", f"{CALIBRATION_TERMS} Logistic regression models: "
                                 f"{si('model_calibration', target)}.")
    rows.append(section(f"Calibration and Brier scores of the ensemble (95% CI){cm}", ncol))
    boots = []
    for label, key, d in CAL_MEASURES:
        rows.append([label] + [D.fmt_ci(cal[c][key], cal[c][f"{key}_lo"], cal[c][f"{key}_hi"], d) for c in cols])
        if key == "oe" and any(c[1] == "DEV_TEST" for c in cols):
            rows += checkup_rows(src, cols, fn, boots, target)
    ym = fn.mark("youden", "Alert when the predicted risk is at or above the threshold, which maximised the Youden "
                           "index (sensitivity + specificity - 1) in the development test set and was applied "
                           "unchanged to KNHANES.")
    rows.append(section(f"Youden operating point of the ensemble (95% CI){ym}", ncol))
    for o in dict.fromkeys(c[0] for c in cols):
        thr = sorted(D.num(you[c]["threshold"]) for c in cols if c[0] == o)
        if thr[-1] - thr[0] > 1e-12:
            raise ValueError(f"{o}: the Youden threshold differs between data sets")
    cells = []
    for c in cols:
        t = threshold_text(you[c]["threshold"])
        if D.flag(you[c]["derivation"]):
            t += fn.mark("derivation", "Derivation set: the threshold was chosen in this set, so its operating point "
                                       "here is an in-sample estimate.")
        cells.append(t)
    rows.append(["Threshold (predicted risk)"] + cells)
    for label, key in (("Alert rate, %", "alert_rate"), ("Sensitivity, %", "se"), ("Specificity, %", "sp"),
                       ("PPV, %", "ppv"), ("NPV, %", "npv")):
        rows.append([label] + [na_mark(D.fmt_pct_ci(you[c][key], you[c][f"{key}_lo"], you[c][f"{key}_hi"]), fn)
                               for c in cols])
    rows.append(["Alerts per case"] + [na_mark(D.fmt_ci(you[c]["alerts_per_case"], you[c]["alerts_per_case_lo"],
                                                        you[c]["alerts_per_case_hi"], PER_CASE_DECIMALS), fn)
                                       for c in cols])
    n_boot = single([D.count(perf[c]["n_boot"]) for c in cols] + [D.count(cal[c]["n_boot"]) for c in cols]
                    + [D.count(you[c]["n_boot"]) for c in cols] + boots
                    + [D.count(r["n_boot"]) for r in src.rows("model_comparison.csv") if (r["outcome"], r["dataset"])
                       in cols], "n_boot")
    header = ["Measure"] + [column_header(*c) for c in cols]
    return header, rows, fn, n_boot


MODEL_NOTE = (f"Ensemble: {lc(D.MODEL_LONG['ENS'])} on the 11 inputs (9 urine dipstick results, age and sex), with "
              "isotonic calibration fitted in cross-validation folds of the development training set. Each logistic "
              "regression model uses the inputs named.")
# the KNHANES calibration rows of Tables 2, S12 and S14 (no updating was done in KNHANES)
AS_THEY_STAND_NOTE = "In KNHANES, the predicted risks are used as they stand, without recalibration."
PER_CASE_NOTE = "Alerts per case: alerts per person with the outcome among those flagged (1/PPV)."
PERFORMANCE_ABBREVIATIONS = ["AUROC", "CI", "HbA1c", "KNHANES", "NPV", "O:E", "PPV"]
PERFORMANCE_SOURCES = ["performance.csv", "model_comparison.csv", "calibration.csv", "operating_points.csv"]


# Table 2 (the primary outcome) and its twin for the secondary outcome in Data S1, written by write_performance
PERFORMANCE_TABLES = {D.PRIMARY_OUTCOME: ("main", "performance"), D.SECONDARY_OUTCOME: ("si", "performance_glucose")}


def performance_title(population, outcome=None):
    return outcome_title("Discrimination of the ensemble and three logistic regression models, and calibration and "
                         "Youden operating point of the ensemble", population, outcome)


def write_performance(src, outcome):
    """Table 2 (the primary outcome) or Table S14 (the secondary outcome): one outcome in the development test set
    and in KNHANES adults without diagnosed or treated diabetes."""
    target, table_id, order = place(PERFORMANCE_TABLES, outcome)
    cols = [(outcome, d) for d in ("DEV_TEST", "KN_PRIMARY")]
    header, rows, fn, n_boot = performance_table(src, cols, target)
    notes = [(f"{outcome_note((outcome,))} {EVENTS_NOTE} KNHANES columns: {D.DATASET_LONG['KN_PRIMARY']} "
              f"({D.DATASET_LONG['KN_ALL']}: {si('all_adults_performance', target)}). {MODEL_NOTE} "
              f"{AS_THEY_STAND_NOTE} {boot_note(n_boot)} {PER_CASE_NOTE}")
             ] + fn.lines() + [abbreviations(outcome_abbreviations(PERFORMANCE_ABBREVIATIONS, (outcome,)), rows=rows)]
    title = performance_title(f"development test set and {D.DATASET_LONG['KN_PRIMARY']}", outcome)
    return dict(kind="table", id=table_id, title=title, markdown=table(header, rows), notes=notes,
                sources=PERFORMANCE_SOURCES + ["sensitivity.csv"], target=target, order=order)


def write_all_adults_performance(src):
    cols = [(o, "KN_ALL") for o in D.OUTCOMES]
    header, rows, fn, n_boot = performance_table(src, cols, "si")
    notes = [(f"{outcome_note(sources=(KNHANES,), threshold=True)} {EVENTS_NOTE} "
              f"{cap(D.DATASET_LONG['KN_ALL']).replace('adults,', 'adults with the measurement,', 1)} (the "
              f"main analysis without those with diagnosed or treated diabetes is in "
              f"{by_outcome('performance', 'performance_glucose')}). This population adds "
              "adults with diagnosed or treated diabetes, who are outside the screening target, so its AUROC is not "
              f"an estimate for screening. {MODEL_NOTE} {AS_THEY_STAND_NOTE} {boot_note(n_boot)} {PER_CASE_NOTE}")
             ] + fn.lines() + [abbreviations(PERFORMANCE_ABBREVIATIONS, rows=rows)]
    title = performance_title(D.DATASET_LONG["KN_ALL"])
    return dict(kind="table", id="all_adults_performance", title=title, markdown=table(header, rows), notes=notes,
                sources=PERFORMANCE_SOURCES, target="si", order=SI_ORDER["all_adults_performance"])


# ------------------------------------------------------------------------------------------------ Tables 3, S13 and S15
STRATEGIES = ("RULE_AGE35", "ENS@MATCH_AGE35", "LR11@MATCH_AGE35", "RULE_UGLU_TRACE", "ENS@MATCH_UGLU_TRACE",
              "LR11@MATCH_UGLU_TRACE")
METRICS = (("alert_rate", "Alert rate"), ("se", "Sensitivity"), ("sp", "Specificity"), ("ppv", "PPV"),
           ("npv", "NPV"))
CONFUSION = ("tp", "fp", "tn", "fn")
SE_THRESHOLDS = ("SENS90", "SENS95")    # beside the age rule in Table 3
SE_AFTER = "LR11@MATCH_AGE35"           # the last row of the age rule
SE_NOTE = ("Ensemble threshold set in the development test set as the largest with at least 90% or 95% sensitivity "
           "there (not set by a rule's alert rate) and applied unchanged to KNHANES; shown beside the age rule for "
           "comparison. No paired comparison with the rule was made.")
MODEL_THRESHOLD_NOTE = ("Threshold set in the development test set to flag the proportion nearest to that of the rule "
                        "above.")


def target_note(src, outcomes):
    """The note of the two columns of the development test set in Tables 3, S13 and S15, with the people of that set
    for each of `outcomes` (comparators_alert.csv). At one decimal, a step of 0.1 is many people there, so no
    count of 1-9 follows from a percentage."""
    sizes = {o: D.fmt_count(single([D.count(r["n"]) for r in src.rows("comparators_alert.csv", outcome=o,
                                                                      dataset="DEV_TEST")], "n")) for o in outcomes}
    people = (f"{sizes[outcomes[0]]} people" if len(outcomes) == 1
              else "; ".join(f"{OUTCOME_WORDS[o]} {n} people" for o, n in sizes.items()))
    return (f"Proportion of people flagged in the development test set ({people}): by the rule (target), and by the "
            "model threshold (achieved; for the thresholds for 90% and 95% sensitivity, which have no target, the "
            "proportion they flag).")


def counts_note(r):
    """Note of a row of comparators_alert.csv or operating_points.csv whose rates are blank because a confusion count
    is 1-9: its four counts as the aggregate gives them ('<10' masked, a blank cell not shown); nothing is worked out
    from them."""
    def part(cell, where):
        return f"{where}, {'not shown' if D.is_blank(cell) else D.fmt_count(cell)}"
    return ("Rates not shown, because a cell of the two-by-two table of alerts and outcomes held 1-9 people. People "
            f"with the outcome: {part(r['tp'], 'flagged')}; {part(r['fn'], 'not flagged')}. People without the "
            f"outcome: {part(r['fp'], 'flagged')}; {part(r['tn'], 'not flagged')}. A count not shown would give "
            "the masked one by subtraction from the totals in the heading row.")


def rate_cells(r, fn, key, where):
    """The five rates and alerts per case of a row: when a confusion count is 1-9, NA with a note that gives the
    counts (counts_note; the shown counts are first checked against n and events); otherwise the formatted values,
    NA marked when blank."""
    if any(D.fmt_count(r[c]) == MASKED for c in CONFUSION):
        n, events = D.count(r["n"]), D.count(r["events"])
        if not (is_int(n) and is_int(events)):
            raise ValueError(f"{where}: n and events are needed to show the counts of a masked row")
        cell = {c: D.count(r[c]) for c in CONFUSION}
        require_block([cell["tp"], cell["fn"]], events, (), f"{where} (people with the outcome)")
        require_block([cell["fp"], cell["tn"]], n - events, (), f"{where} (people without the outcome)")
        if r["alert_rate"] is not None:
            raise ValueError(f"{where}: a row with a count of 1-9 shows its rates")
        return [D.NA + fn.mark(key, counts_note(r))] * (len(METRICS) + 1)
    cells = [na_mark(D.fmt_pct_ci(r[k], r[f"{k}_lo"], r[f"{k}_hi"]), fn) for k, _ in METRICS]
    cells.append(na_mark(D.fmt_ci(r["alerts_per_case"], r["alerts_per_case_lo"], r["alerts_per_case_hi"],
                                  PER_CASE_DECIMALS), fn))
    return cells


def se_rows(src, outcome, dataset, n, events, fn, boots):
    """The ensemble at the thresholds for 90% and 95% sensitivity (operating_points.csv), in the columns of Table 3:
    threshold, no target, the alert rate in the development test set, then the results in `dataset`."""
    out = []
    for t in SE_THRESHOLDS:
        op = src.one("operating_points.csv", outcome=outcome, dataset=dataset, model="ENS", threshold_name=t)
        dev = src.one("operating_points.csv", outcome=outcome, dataset="DEV_TEST", model="ENS", threshold_name=t)
        if (D.count(op["n"]), D.count(op["events"])) != (n, events):
            raise ValueError(f"{outcome} {dataset} {t}: people or events differ from comparators_alert.csv")
        if abs(D.num(op["threshold"]) - D.num(dev["threshold"])) > 1e-12:
            raise ValueError(f"{outcome} {t}: the threshold differs between data sets")
        boots.append(D.count(op["n_boot"]))
        label = f"{D.MODEL_SHORT['ENS']}, {lc(D.THRESHOLD_LABELS[t])}{fn.mark('se', SE_NOTE)}"
        cells = [threshold_text(op["threshold"]), "", na_mark(D.fmt_pct(dev["alert_rate"]), fn)]
        out.append([label] + cells + rate_cells(op, fn, f"counts {outcome} ENS {t}", f"{outcome} {dataset} ENS {t}"))
    return out


def comparators_table(src, dataset, outcomes=D.OUTCOMES):
    """Rows of Table 3 (the primary outcome), Table S15 (the secondary outcome) or Table S13 (both outcomes, KN_ALL):
    a section per outcome, in display order."""
    fn = D.Footnotes()
    shown = [o for o in D.OUTCOMES if o in outcomes]
    tm = fn.mark("target", target_note(src, shown))
    header = ["Strategy", "Threshold", f"Development test set: target alert rate, %{tm}",
              f"Development test set: achieved alert rate, %{tm}"] + [
        f"{'KNHANES: alert rate' if k == 'alert_rate' else lab}, % (95% CI)" for k, lab in METRICS] + [
        "Alerts per case (95% CI)"]
    rows, boots = [], []
    for o in shown:
        rs = src.rows("comparators_alert.csv", outcome=o, dataset=dataset)
        n = single([D.count(r["n"]) for r in rs], "n")
        ev = single([D.count(r["events"]) for r in rs], "events")
        rows.append(section(f"{D.OUTCOME_LABELS[o]}: {D.fmt_count(n)} people, {D.fmt_count(ev)} events",
                            len(header)))
        for s in STRATEGIES:
            r = src.one("comparators_alert.csv", outcome=o, dataset=dataset, strategy=s)
            boots.append(D.count(r["n_boot"]))
            if r["row_type"] == "rule":
                label, thr, achieved = f"{D.RULE_LABELS[r['rule']]} (rule)", "", ""
            else:
                label = D.MODEL_SHORT[r["model"]] + fn.mark("model", MODEL_THRESHOLD_NOTE)
                thr, achieved = threshold_text(r["threshold"]), na_mark(D.fmt_pct(r["dev_test_achieved_rate"]), fn)
            cells = [thr, na_mark(D.fmt_pct(r["dev_test_target_rate"]), fn), achieved]
            rows.append([label] + cells + rate_cells(r, fn, f"counts {o} {s}", f"{o} {dataset} {s}"))
            if s == SE_AFTER:
                rows += se_rows(src, o, dataset, n, ev, fn, boots)
    return header, rows, fn, single(boots, "n_boot")


def comparator_notes(n_boot, dataset, outcomes, target):
    """The first note of Table 3, S15 (KN_PRIMARY, one outcome) or S13 (KN_ALL, both outcomes); target: where the
    table stands."""
    who = (f"{D.DATASET_LONG['KN_PRIMARY']} ({D.DATASET_LONG['KN_ALL']}: {si('all_adults_comparators', target)})"
           if dataset == "KN_PRIMARY" else
           f"{D.DATASET_LONG['KN_ALL']} (the main analysis without those with diagnosed or treated diabetes is in "
           f"{by_outcome('comparators', 'comparators_glucose')})")
    models = (si("performance_glucose", target) if tuple(outcomes) == (D.SECONDARY_OUTCOME,)
              else main_table("performance"))
    return (f"{outcome_note(outcomes)} {EVENTS_NOTE} Rules: age {GE}35 years and urine glucose {GE}trace. Each model "
            "threshold set by a rule was chosen in the development test set to flag the proportion of people nearest "
            "to that flagged by the rule (ties to the larger threshold); every threshold, including those for 90% and "
            "95% sensitivity, was applied unchanged to KNHANES, where the proportions flagged by the rules and by the "
            f"models differ. Alert rate to alerts per case: results in {who}; the differences between each model and "
            f"its rule are in {si('comparator_differences', target)}. Alert when the predicted risk is at or above "
            f"the threshold. {PER_CASE_NOTE} Models as in {models}. {boot_note(n_boot)}")


COMPARATOR_ABBREVIATIONS = ["CI", "HbA1c", "KNHANES", "NPV", "PPV"]
COMPARATOR_SOURCES = ["comparators_alert.csv", "operating_points.csv"]
# Table 3 (the primary outcome) and its twin for the secondary outcome in Data S1, written by write_comparators
COMPARATOR_TABLES = {D.PRIMARY_OUTCOME: ("main", "comparators"), D.SECONDARY_OUTCOME: ("si", "comparators_glucose")}


def comparators_title(population, outcome=None):
    return outcome_title("Simple rules and model thresholds set in the development test set",
                         f"results in {population}", outcome)


def write_comparators(src, outcome):
    """Table 3 (the primary outcome) or Table S15 (the secondary outcome), in KNHANES adults without diagnosed or
    treated diabetes."""
    target, table_id, order = place(COMPARATOR_TABLES, outcome)
    header, rows, fn, n_boot = comparators_table(src, "KN_PRIMARY", (outcome,))
    notes = [comparator_notes(n_boot, "KN_PRIMARY", (outcome,), target)] + fn.lines() + [
        abbreviations(outcome_abbreviations(COMPARATOR_ABBREVIATIONS, (outcome,)), rows=rows)]
    return dict(kind="table", id=table_id, title=comparators_title(D.DATASET_LONG["KN_PRIMARY"], outcome),
                markdown=table(header, rows), notes=notes, sources=COMPARATOR_SOURCES, target=target, order=order)


def write_all_adults_comparators(src):
    header, rows, fn, n_boot = comparators_table(src, "KN_ALL")
    notes = [comparator_notes(n_boot, "KN_ALL", D.OUTCOMES, "si")] + fn.lines() + [
        abbreviations(COMPARATOR_ABBREVIATIONS, rows=rows)]
    return dict(kind="table", id="all_adults_comparators", title=comparators_title(D.DATASET_LONG["KN_ALL"]),
                markdown=table(header, rows), notes=notes, sources=COMPARATOR_SOURCES, target="si",
                order=SI_ORDER["all_adults_comparators"])


# ------------------------------------------------------------------------------------------------ Table S9
DIFF_DATASETS = ("DEV_TEST", "KN_PRIMARY", "KN_ALL")
DIFF_DATASET_LABELS = {"DEV_TEST": "Development test set", "KN_PRIMARY": D.DATASET_LABELS["KN_PRIMARY"],
                       "KN_ALL": D.DATASET_LABELS["KN_ALL"]}
DIFF_DECIMALS = 2           # percentage points: two decimals, so that a small CI is not printed as one value
DIFF_NA_NOTE = ("Not shown because a cell of the two-by-two table of alerts and outcomes of the model or of its rule "
                "held 1-9 people.")


def write_comparator_differences(src):
    """The notes point to the tables with the people and events of each data set and do not repeat them: beside
    differences to 2 decimals, within one table, they would give net differences of 1-9 people between a model and its
    rule."""
    fn = D.Footnotes()
    header = ["Model and data set"] + [f"{lab}, difference (95% CI)" for _, lab in METRICS]
    rows, boots = [], []
    for o in D.OUTCOMES:
        rows.append(section(D.OUTCOME_LABELS[o], len(header)))
        for rule in D.RULES:
            rows.append(section(f"Thresholds set by the rule {lc(D.RULE_LABELS[rule])}", len(header), "*"))
            for m in ("ENS", "LR11"):
                for ds in DIFF_DATASETS:
                    r = src.one("comparators_alert.csv", outcome=o, dataset=ds, strategy=f"{m}@MATCH_{rule}")
                    boots.append(D.count(r["n_boot"]))
                    label = f"{D.MODEL_SHORT[m]}: {lc(DIFF_DATASET_LABELS[ds])}"
                    if D.flag(r["derivation"]):
                        label += fn.mark("derivation", "Derivation set: the thresholds were set here to flag the "
                                                       "proportion nearest to the rule's, so the difference in alert "
                                                       "rate is the gap left by tied predictions.")
                    cells = [na_mark(D.fmt_pct_ci(r[f"d_{k}"], r[f"d_{k}_lo"], r[f"d_{k}_hi"], DIFF_DECIMALS,
                                                  signed=True), fn, DIFF_NA_NOTE) for k, _ in METRICS]
                    rows.append([label] + cells)
    notes = [(f"Differences in percentage points, to {DIFF_DECIMALS} decimals: the model at its threshold minus the "
              f"rule, on the same people; 95% CIs from {D.fmt_count(single(boots, 'n_boot'))} paired bootstrap "
              f"resamples. Thresholds as in {by_outcome('comparators', 'comparators_glucose')}. The people and events "
              f"of each data set are in {performance_tables()}. {outcome_note()} {EVENTS_NOTE} {kn_labels_note()}")
             ] + fn.lines() + [abbreviations(["CI", "HbA1c", "KNHANES", "NPV", "PPV"], rows=rows)]
    title = "Differences between each model threshold and its rule, on the same people"
    return dict(kind="table", id="comparator_differences", title=title, markdown=table(header, rows), notes=notes,
                sources=["comparators_alert.csv"], target="si", order=SI_ORDER["comparator_differences"])


# ------------------------------------------------------------------------------------------------ Table S8
def write_se_thresholds(src):
    """The development test set only: the KNHANES results at these thresholds are in Tables 3, S13 and S15."""
    fn = D.Footnotes()
    header = ["Operating point", "Threshold"] + [f"{lab}, % (95% CI)" for _, lab in METRICS] + [
        "Alerts per case (95% CI)"]
    rows, boots = [], []
    for o in D.OUTCOMES:
        rs = {t: src.one("operating_points.csv", outcome=o, dataset="DEV_TEST", model="ENS", threshold_name=t)
              for t in SE_THRESHOLDS}
        n = single([D.count(r["n"]) for r in rs.values()], "n")
        ev = single([D.count(r["events"]) for r in rs.values()], "events")
        rows.append(section(f"{D.OUTCOME_LABELS[o]}: {D.fmt_count(n)} people, {D.fmt_count(ev)} events", len(header)))
        for t, r in rs.items():
            boots.append(D.count(r["n_boot"]))
            label = D.THRESHOLD_LABELS[t]
            if D.flag(r["derivation"]):
                label += fn.mark("derivation", "Derivation set: the threshold was chosen here as the largest with at "
                                               "least that sensitivity, so the operating point here is in-sample and "
                                               "its point estimate of sensitivity is at least 90% or 95% by "
                                               "construction.")
            cells = [threshold_text(r["threshold"])]
            cells += [na_mark(D.fmt_pct_ci(r[k], r[f"{k}_lo"], r[f"{k}_hi"]), fn) for k, _ in METRICS]
            cells.append(na_mark(D.fmt_ci(r["alerts_per_case"], r["alerts_per_case_lo"], r["alerts_per_case_hi"],
                                          PER_CASE_DECIMALS), fn))
            rows.append([label] + cells)
    notes = [("Ensemble in the development test set (hospital records), where the thresholds were set; alert when the "
              f"predicted risk is at or above the threshold. {PER_CASE_NOTE} {boot_note(single(boots, 'n_boot'))} "
              f"{outcome_note(sources=(HOSPITAL,))} {EVENTS_NOTE} The same thresholds were applied unchanged to "
              f"KNHANES: their results are in {by_outcome('comparators', 'comparators_glucose')} "
              f"({D.DATASET_LONG['KN_PRIMARY']}), "
              f"and in {si('all_adults_comparators', 'si')} ({D.DATASET_LONG['KN_ALL']}).")] + fn.lines() + [
        abbreviations(["CI", "HbA1c", "KNHANES", "NPV", "PPV"], rows=rows)]
    title = ("Operating points of the ensemble at the thresholds for 90% and 95% sensitivity, in the development test "
             "set")
    return dict(kind="table", id="se_thresholds", title=title, markdown=table(header, rows), notes=notes,
                sources=["operating_points.csv"], target="si", order=SI_ORDER["se_thresholds"])


# ------------------------------------------------------------------------------------------------ Table S10
SUB_VARS = ("age_band", "sex", "period")
SUB_LEVELS = {"age_band": list(D.AGE_BAND_LABELS), "sex": list(D.SEX_LABELS), "period": list(D.PERIOD_LABELS)}


def write_subgroups(src):
    """KN_PRIMARY only, so that the table holds no pair of rows for nested_problems (the KN_ALL rows of subgroups.csv
    stay in numbers.csv)."""
    fn = D.Footnotes()
    header = ["Subgroup", f"{PEOPLE}, n", "Events, n", "Prevalence, %", "AUROC (95% CI)", "O:E (95% CI)"]
    rows, boots = [], []
    hidden_note = "Not shown, since with the All row it would let a count of 1-9 in this group of rows be worked out."
    few_note = "Fewer than 10 events or non-events: counts only."
    for o in D.OUTCOMES:
        rows.append(section(D.OUTCOME_LABELS[o], len(header)))
        allr = src.one("subgroups.csv", outcome=o, dataset="KN_PRIMARY", model="ENS", subgroup_var="all")
        blocks = [("all", [allr])]
        for var in SUB_VARS:
            blocks.append((var, [src.one("subgroups.csv", outcome=o, dataset="KN_PRIMARY", model="ENS",
                                         subgroup_var=var, subgroup=lev) for lev in SUB_LEVELS[var]]))
        for var, rs in blocks:
            hide_n, hide_e = set(), set()
            if var != "all":
                rows.append(section(D.SUBGROUP_VAR_LABELS[var], len(header), "*"))
                hide_n = hide_for_block([D.count(r["n"]) for r in rs], D.count(allr["n"]))
                hide_e = hide_for_block([D.count(r["events"]) for r in rs], D.count(allr["events"]), hide_n)
            for i, r in enumerate(rs):
                if r["n_boot"] is not None:
                    boots.append(D.count(r["n_boot"]))
                hidden = D.NA + fn.mark("hidden", hidden_note) if (i in hide_n or i in hide_e) else None
                n_txt = hidden if i in hide_n else D.fmt_count(r["n"])
                e_txt = hidden if i in hide_e else D.fmt_count(r["events"])
                prev = hidden if i in hide_e else D.fmt_pct(r["prevalence"])
                if r["auroc"] is None:
                    auroc, oe = D.NA + fn.mark("few", few_note), D.NA
                else:
                    auroc = D.fmt_ci(r["auroc"], r["auroc_lo"], r["auroc_hi"], 3)
                    oe = D.fmt_ci(r["oe"], r["oe_lo"], r["oe_hi"], 2)
                label = "All" if var == "all" else D.subgroup_label(var, r["subgroup"])
                rows.append([label, n_txt, e_txt, prev, auroc, oe])
    notes = [(f"Ensemble. The row All gives the whole sample; events are the people with the outcome. 95% CIs: "
              f"percentile bootstrap with {D.fmt_count(single(boots, 'n_boot'))} resamples drawn within each subgroup. "
              "O:E, observed events divided by the sum of the predicted risks. KNHANES records ages of 80 years or "
              f"more as 80. {outcome_note(sources=(KNHANES,))}")] + fn.lines() + [
        abbreviations(["AUROC", "CI", "HbA1c", "KNHANES", "O:E"], rows=rows)]
    title = ("Discrimination and calibration of the ensemble by age group, sex and survey period in "
             f"{D.DATASET_LONG['KN_PRIMARY']}")
    return dict(kind="table", id="subgroups", title=title, markdown=table(header, rows), notes=notes,
                sources=["subgroups.csv"], target="si", order=SI_ORDER["subgroups"])


# ------------------------------------------------------------------------------------------------ Table S11
STRATA = ("Negative", "Trace or more")            # sensitivity.csv UGLU_STRATUM, in this order
STRATA_MODELS = ("LR_AGESEX", "LR11")             # comparison models of the strata: a column each, AUROC only
PAIR_NOTE = ("Counts only: one of the two groups (days of the index urinalysis, or strata of urine glucose) has 1-9 "
             "people, events or non-events, which the totals of the data set would give by subtraction.")
FEW_NOTE = "Fewer than 10 events or non-events in the group: counts only."
NESTED_NOTE = (f"Counts only: with the rows of {D.DATASET_LONG['KN_PRIMARY']}, these rows would give by subtraction "
               "a count of 1-9 among the other adults (diagnosed or treated diabetes, or status unknown).")
# the cells of the KN_ALL strata that NESTED_NOTE withholds (as a counts-only row of sensitivity.csv has them blank);
# their people too when the difference in people is 1-9
NESTED_GONE = ("events", "prevalence", "prevalence_lo", "prevalence_hi", "mean_pred", "auroc", "auroc_lo", "auroc_hi",
               "oe", "oe_lo", "oe_hi", "n_boot")


def strata_note():
    return (f"Each data set split by its urine glucose reading, in one row per stratum: negative, or {GE}trace (the "
            "people that the urine glucose rule flags). The last three columns give the AUROC of each model in the "
            "people of that row. A within-stratum AUROC counts only the pairs of a person with the outcome and a "
            "person without it from the same stratum, so the AUROCs of the two strata do not combine to that of the "
            f"whole data set ({performance_tables()}), and both can be lower than it. In the {GE}trace stratum, "
            "the urine glucose grade still varies (trace to 3+ or above), and the ensemble and the logistic "
            "regression model with all 11 inputs use it. Differences between the models within a stratum are "
            "descriptive: only each model's own 95% CI was computed, and overlapping CIs do not show that two models "
            "are alike.")


def write_sensitivity_analyses(src):
    fn = D.Footnotes()
    header = ["Analysis and group", f"{PEOPLE}, n", "Events, n", "Prevalence, % (95% CI)", "Mean predicted risk, %",
              "O:E (95% CI)"] + [f"AUROC (95% CI): {lc(D.MODEL_SHORT[m])}" for m in ("ENS",) + STRATA_MODELS]
    no_comparison = [""] * len(STRATA_MODELS)       # the comparison models have values only within strata
    rows, boots = [], []
    hidden_note = "Not shown, since with the totals it would let a count of 1-9 be worked out."

    def why_of(rs):
        """Footnote of the counts-only rows of a pair of groups: the pair rule of s06 (it blanks the events
        of both groups), or too few events or non-events in one group."""
        return ("pair", PAIR_NOTE) if any(r["events"] is None for r in rs) else ("few", FEW_NOTE)

    def stats_cells(r, hide_n=False, hide_e=False, why=("few", FEW_NOTE)):
        """People, events, prevalence (95% CI), mean predicted risk, O:E (95% CI) and AUROC (95% CI) of an ensemble
        row; counts only, NA marked with the note `why`, when its rates are blank."""
        if r["n_boot"] is not None:
            boots.append(D.count(r["n_boot"]))
        hidden = D.NA + fn.mark("hidden", hidden_note) if (hide_n or hide_e) else None
        n_txt = hidden if hide_n else D.fmt_count(r["n"])
        e_txt = hidden if (hide_n or hide_e) else D.fmt_count(r["events"])
        if r["auroc"] is None:
            mark = fn.mark(*why)
            n_txt, e_txt = (t + mark if t == D.NA else t for t in (n_txt, e_txt))
            first = D.NA if D.NA + mark in (n_txt, e_txt) else D.NA + mark
            return [n_txt, e_txt, first, D.NA, D.NA, D.NA]
        prev = D.NA if (hide_n or hide_e) else D.fmt_pct_ci(r["prevalence"], r["prevalence_lo"], r["prevalence_hi"])
        return [n_txt, e_txt, prev, D.fmt_pct(r["mean_pred"]), D.fmt_ci(r["oe"], r["oe_lo"], r["oe_hi"], 2),
                D.fmt_ci(r["auroc"], r["auroc_lo"], r["auroc_hi"], 3)]

    def counts_hidden(rs, dataset, outcome):
        """Cells of the n and events of a pair of groups to show as NA, against the totals of the data set."""
        perf = src.one("performance.csv", outcome=outcome, dataset=dataset, model="ENS")
        hide_n = hide_for_block([D.count(r["n"]) for r in rs], D.count(perf["n"]))
        return hide_n, hide_for_block([D.count(r["events"]) for r in rs], D.count(perf["events"]), hide_n)

    rows.append(section(f"{D.SENSITIVITY_LABELS['CHECKUP_DAY']} (development test set)", len(header)))
    for o in D.OUTCOMES:
        rs = [src.one("sensitivity.csv", analysis="CHECKUP_DAY", outcome=o, dataset="DEV_TEST", model="ENS",
                      subgroup=g) for g, _ in CHECKUP_GROUPS]
        hide_n, hide_e = counts_hidden(rs, "DEV_TEST", o)
        for i, (r, (_, words)) in enumerate(zip(rs, CHECKUP_GROUPS)):
            rows.append([f"{D.OUTCOME_SHORT[o]}: index urinalysis {words}"]
                        + stats_cells(r, i in hide_n, i in hide_e, why_of(rs)) + no_comparison)
    wm = fn.mark("weights", "Weighted by the KNHANES interview and examination weights (wt_itvex) pooled over the survey years; "
                            "the 95% CIs come from resamples of the records that keep each record's weight and "
                            "ignore the strata and clusters of the survey design, so they are approximate.")
    rows.append(section(f"{D.SENSITIVITY_LABELS['WEIGHTED']} (KNHANES){wm}", len(header)))
    for o in D.OUTCOMES:
        shown = {}                          # (n, events) of each row as shown; (None, None) for a hidden row
        for ds in KN_PAIR:
            pair = {w: src.one("sensitivity.csv", analysis="WEIGHTED", outcome=o, dataset=ds, model="ENS",
                               subgroup="All", weighted=w) for w in ("False", "True")}
            hide = weighted_hidden(pair["False"], pair["True"])
            shown[ds] = {w: (None, None) if hide and w == "True" else (D.count(r["n"]), D.count(r["events"]))
                         for w, r in pair.items()}
            for w, word in (("False", "unweighted"), ("True", "weighted")):
                rows.append([f"{D.OUTCOME_SHORT[o]}, {D.DATASET_LABELS[ds]}: {word}"]
                            + stats_cells(pair[w], hide and w == "True") + no_comparison)
        # KN_ALL less KN_PRIMARY, from the rows above: all records, those with a positive weight, those without one
        # (a weighted row that is shown has whole counts, as has its unweighted row: weighted_hidden)
        no_weight = [(None, None) if None in s["True"] else tuple(a - b for a, b in zip(s["False"], s["True"]))
                     for s in (shown[ds] for ds in KN_PAIR)]
        for (inner, outer), what in (((shown["KN_PRIMARY"]["False"], shown["KN_ALL"]["False"]), "unweighted"),
                                     ((shown["KN_PRIMARY"]["True"], shown["KN_ALL"]["True"]), "weighted"),
                                     (no_weight, "records without a positive weight")):
            require_nested(inner, outer, f"{si('sensitivity_analyses', 'si')} {o} survey weights, {what}")
    sm = fn.mark("strata", strata_note())
    rows.append(section(f"{D.SENSITIVITY_LABELS['UGLU_STRATUM']}{sm}", len(header)))
    for o in D.OUTCOMES:
        # a stratum whose KN_ALL less KN_PRIMARY gives 1-9 people, events or non-events: the KN_ALL strata of this
        # outcome become counts only (both strata, since with the totals of the data set one gives the other)
        kn = {ds: [src.one("sensitivity.csv", analysis="UGLU_STRATUM", outcome=o, dataset=ds, model="ENS",
                           subgroup=g) for g in STRATA] for ds in KN_PAIR}
        nested = set().union(*(nested_problems(*[(D.count(kn[ds][i]["n"]), D.count(kn[ds][i]["events"]))
                                                 for ds in KN_PAIR], f"{si('sensitivity_analyses', 'si')} {o} {g}")
                               for i, g in enumerate(STRATA)))
        for ds in DIFF_DATASETS:
            rows.append(section(f"{D.OUTCOME_SHORT[o]}: {lc(D.DATASET_LABELS[ds])}", len(header), "*"))
            ens = [src.one("sensitivity.csv", analysis="UGLU_STRATUM", outcome=o, dataset=ds, model="ENS",
                           subgroup=g) for g in STRATA]
            hide_n, hide_e = counts_hidden(ens, ds, o)
            why, shown_ens = why_of(ens), ens
            if ds == "KN_ALL" and nested:
                gone = dict.fromkeys(NESTED_GONE + (("n",) if "people" in nested else ()))
                why, shown_ens = ("nested", NESTED_NOTE), [dict(r, **gone) for r in ens]
            for i, (g, r, s) in enumerate(zip(STRATA, ens, shown_ens)):
                cells = stats_cells(s, i in hide_n, i in hide_e, why)
                marked = s["auroc"] is None                         # a counts-only row carries its note once
                for m in STRATA_MODELS:
                    x = src.one("sensitivity.csv", analysis="UGLU_STRATUM", outcome=o, dataset=ds, model=m, subgroup=g)
                    if (x["n"], x["events"]) != (r["n"], r["events"]):
                        raise ValueError(f"{o} {ds} {g}: the people or events of {m} differ from the ensemble's")
                    if x["n_boot"] is not None and s is r:
                        boots.append(D.count(x["n_boot"]))
                    auroc = D.NA if s is not r else D.fmt_ci(x["auroc"], x["auroc_lo"], x["auroc_hi"], 3)
                    cells.append(auroc + fn.mark(*why) if auroc == D.NA and not marked else auroc)
                    marked = marked or auroc == D.NA
                rows.append([D.SENSITIVITY_LABELS[g]] + cells)
    left = [o for o in D.OUTCOMES for ds in ("KN_PRIMARY", "KN_ALL")
            if src.one("sensitivity.csv", analysis="WEIGHTED", outcome=o, dataset=ds, model="ENS", subgroup="All",
                       weighted="True")["n"] != src.one("sensitivity.csv", analysis="WEIGHTED", outcome=o, dataset=ds,
                                                        model="ENS", subgroup="All", weighted="False")["n"]]
    kept = ("Records without a positive weight were left out of the weighted analyses." if left else
            "Every record had a positive weight.")
    notes = [("The columns up to the ensemble's AUROC describe the ensemble; the two columns of logistic regression "
              "models have values only within strata of urine glucose. The health check-up day analysis splits the "
              "development test set by the day of the index urinalysis; it says nothing about fasting, which was not "
              "recorded. Weighted prevalence, mean predicted risk and O:E are weighted means, "
              "and the weighted AUROC weights each pair of people by the product of their weights. "
              f"{kept} Unweighted rows repeat {performance_tables()}. "
              f"95% CIs from {D.fmt_count(single(boots, 'n_boot'))} bootstrap resamples. "
              f"{outcome_note(threshold=True)} {EVENTS_NOTE} {kn_labels_note(auroc_caveat=True)}")
             ] + fn.lines() + [abbreviations(["AUROC", "CI", "HbA1c", "KNHANES", "O:E"], rows=rows)]
    title = ("Sensitivity analyses: index urinalysis on a health check-up day in the development test set, survey "
             "weights in KNHANES, and results within strata of urine glucose")
    return dict(kind="table", id="sensitivity_analyses", title=title, markdown=table(header, rows), notes=notes,
                sources=["sensitivity.csv", "performance.csv"], target="si", order=SI_ORDER["sensitivity_analyses"])


# ------------------------------------------------------------------------------------------------ Table S7
def write_model_calibration(src):
    """Calibration and Brier scores of the four models (model_comparison.csv, point estimates; the ensemble's rows
    are checked against calibration.csv), under the people and events of each column (the same for all four models)."""
    cols = [(o, d) for o in D.OUTCOMES for d in DIFF_DATASETS]
    header = ["Model and measure"] + [column_header(o, d) for o, d in cols]
    sizes = {}
    for c in cols:
        rs = [src.one("model_comparison.csv", row_type="model", outcome=c[0], dataset=c[1], model=m)
              for m in PERF_MODELS]
        sizes[c] = tuple(single([D.count(r[k]) for r in rs], f"{c} {k}") for k in ("n", "events"))
    for o in D.OUTCOMES:
        require_nested(sizes[(o, KN_PAIR[0])], sizes[(o, KN_PAIR[1])], f"{si('model_calibration', 'si')} {o}")
    rows = [[f"{PEOPLE} (events), n"] + [f"{D.fmt_count(sizes[c][0])} ({D.fmt_count(sizes[c][1])})" for c in cols]]
    for m in PERF_MODELS:
        rows.append(section(D.MODEL_LABELS[m], len(header)))
        r = {c: src.one("model_comparison.csv", row_type="model", outcome=c[0], dataset=c[1], model=m) for c in cols}
        for label, key, d in CAL_MEASURES:
            if m == "ENS":
                for c in cols:
                    a = D.num(src.one("calibration.csv", outcome=c[0], dataset=c[1], model="ENS")[key])
                    b = D.num(r[c][key])
                    if (a is None) != (b is None) or (a is not None and abs(a - b) > 1e-9):     # two blanks agree
                        raise ValueError(f"{c} {key}: the ensemble differs between calibration.csv and "
                                         "model_comparison.csv")
            rows.append([label] + [D.fmt(r[c][key], d) for c in cols])
    notes = [(f"Point estimates, without CIs (the ensemble's CIs are in {performance_tables()}). Columns: the "
              "development test set; "
              f"{D.DATASET_LONG['KN_PRIMARY']} ({D.DATASET_LABELS['KN_PRIMARY']}); {D.DATASET_LONG['KN_ALL']} "
              f"({D.DATASET_LABELS['KN_ALL']}). The predicted risks of every model are used as they are, with no "
              f"updating in KNHANES. {CALIBRATION_TERMS} {outcome_note(threshold=True)} {EVENTS_NOTE}"),
             abbreviations(["CI", "HbA1c", "KNHANES", "O:E"], rows=rows)]
    title = ("Calibration and Brier scores of the ensemble and three logistic regression models: development test set "
             "and KNHANES")
    return dict(kind="table", id="model_calibration", title=title, markdown=table(header, rows), notes=notes,
                sources=["model_comparison.csv"], target="si", order=SI_ORDER["model_calibration"])


# ------------------------------------------------------------------------------------------------ main
def main():
    # first: remove every output this script writes, so that a run that stops leaves no out-of-date table
    for target, ids in (("main", MAIN_ORDER), ("si", SI_ORDER)):
        D.reset_index("table", target, ids=ids)
    tables_md = D.out_path("manuscript", "tables.md", create=False)
    if os.path.exists(tables_md):
        os.remove(tables_md)
    src = Sources()
    plans, codes = level_plans(src)                         # sample ANY: Tables S1 and S5
    main_plans, _ = level_plans(src, TABLE1_SAMPLE)         # Table 1
    primary, secondary = D.PRIMARY_OUTCOME, D.SECONDARY_OUTCOME
    specs = [write_baseline(src, main_plans, TABLE1_SAMPLE), write_performance(src, primary),
             write_comparators(src, primary),
             write_inputs(src, plans, codes), write_knhanes_codes(src), write_ensemble_details(src),
             write_lr_coefficients(src), write_baseline(src, plans, "ANY"), write_all_adults_baseline(src),
             write_model_calibration(src), write_se_thresholds(src), write_comparator_differences(src),
             write_subgroups(src), write_sensitivity_analyses(src), write_all_adults_performance(src),
             write_all_adults_comparators(src), write_performance(src, secondary), write_comparators(src, secondary)]
    ids = {target: sorted(s["id"] for s in specs if s["target"] == target) for target in D.TARGETS}
    if ids != {"main": sorted(MAIN_ORDER), "si": sorted(SI_ORDER)}:
        raise ValueError(f"the tables written differ from MAIN_ORDER and SI_ORDER: {ids}")
    paths = {}
    for spec in specs:
        paths[spec["id"]] = D.write_fragment(spec["kind"], spec["id"], spec["title"], spec["markdown"],
                                             spec["notes"], spec["sources"], target=spec["target"],
                                             order=spec["order"])
    main_specs = sorted((s for s in specs if s["target"] == "main"), key=lambda s: s["order"])
    texts = []
    for s in main_specs:
        with open(paths[s["id"]], encoding="utf-8") as fh:
            texts.append(fh.read().strip())
    D.write_text(tables_md, "\n\n".join(texts))
    pooled = sum(1 for p in plans.values() if p.pooled())
    pooled_main = sum(1 for p in main_plans.values() if p.pooled())
    n_si = sum(1 for s in specs if s["target"] == "si")
    print(f"s08_tables: {len(main_specs)} main and {n_si} supplementary tables; pooled levels in {pooled} inputs "
          f"(Tables S1 and S5) and {pooled_main} (Table 1)")


if __name__ == "__main__":
    D.run(main)
