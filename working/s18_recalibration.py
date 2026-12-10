"""s18 - recalibration of the ensembles within KNHANES over random half splits (run by the data holder).

Reads, through cohort.read_preds, the ensemble predictions that s03 wrote for the KNHANES adults without diagnosed or
treated diabetes (cache/preds_ENS_<OUTCOME>_KN_PRIMARY.parquet; only y and p are used), and the tables
performance.csv, calibration.csv, train_summary.csv and cohort_flow.csv. Before any split is drawn, each prediction
file must be the one that was evaluated (its hash as in performance.csv), hold labels of 0 or 1 and predictions within
0-1, have the persons and events of the three tables and at least 20 events and 20 non-events, and give the
calibration measures of calibration.csv again (within 1e-6).

Per outcome, each of 100 random splits (seed 42) puts half of the events and half of the non-events in a fitting half
and the others in an evaluation half, which takes the extra person of an odd class. Two updates are fitted in the
fitting half on the log odds of the predicted risk: an intercept with the slope held at 1 (intercept update), and an
intercept and a slope (logistic recalibration). The evaluation half gives, for the risks as they stand and after each
update, O:E, calibration-in-the-large, calibration slope, Brier score, scaled Brier score and net benefit at
threshold probabilities 0.05 and 0.10. The script adds one file to the aggregate tables:

  recalibration.csv   one row per outcome, state (AS_VALIDATED, INTERCEPT, INTERCEPT_SLOPE) and measure: persons and
                      events of the sample and of the two halves, the number of splits, and the mean and the 2.5th
                      and 97.5th percentiles of the measure over the splits; the fitted intercepts and the fitted
                      slope in the same form

The percentiles show the variation between random splits of one sample; they are not confidence limits. A net benefit
is left blank where an alert table holds a count of 1-9: for the risks as they stand the table of the whole sample
(the one decision_curve.csv is judged by), after an update the table of any evaluation half. The table is deleted at
the start and written once at the end, so a run that stops leaves none.

Run from the working folder:
    s=s18_recalibration; python $s.py > logs/$s.out 2> cache/$s.err
"""
import os
import time

import numpy as np
import pandas as pd

import runlog
from runlog import count_text, say

MODEL, DATASET = "ENS", "KN_PRIMARY"
N_SPLITS = 100
MIN_VALUES = 100            # fewest split values behind a percentile
STATES = ("AS_VALIDATED", "INTERCEPT", "INTERCEPT_SLOPE")
MEASURES = ("oe", "citl", "slope", "brier", "scaled_brier")
NB_GRID = (0.05, 0.10)      # threshold probabilities of the net benefit rows
TOL = 1e-6                  # agreement with calibration.csv, and of the slopes before and after the intercept update
CELLS = ("tp", "fp", "tn", "fn")
TABLE = "recalibration.csv"
COUNT_COLS = ["n", "events", "n_fit", "events_fit", "n_eval", "events_eval"]
REST_PAIRS = (("n", "events"), ("n_fit", "events_fit"), ("n_eval", "events_eval"))     # (persons, the part shown)
COLS = (["outcome", "dataset", "model", "state", "measure", "threshold_prob"] + COUNT_COLS
        + ["n_splits", "mean", "p025", "p975"])


# ------------------------------------------------------------------------------------------------ splits
def row_keys():
    """(state, measure, threshold probability or None) of the rows of one outcome, in table order."""
    keys = []
    for state in STATES:
        keys += [(state, m, None) for m in MEASURES] + [(state, "nb", pt) for pt in NB_GRID]
        if state != "AS_VALIDATED":
            keys.append((state, "fit_intercept", None))
        if state == "INTERCEPT_SLOPE":
            keys.append((state, "fit_slope", None))
    return keys


def half_sizes(n, events):
    """(n_fit, events_fit, n_eval, events_eval) of every split of n persons with these events."""
    events_fit = events // 2
    n_fit = (n - events) // 2 + events_fit
    return n_fit, events_fit, n - n_fit, events - events_fit


def halves(y, rng):
    """(fitting rows, evaluation rows) of one split, both sorted; the evaluation half takes the extra person."""
    fit, ev = [], []
    for c in (0, 1):                    # class 0, then class 1: the first half of a random order fits
        idx = rng.permutation(np.flatnonzero(y == c))
        fit.append(idx[:len(idx) // 2])
        ev.append(idx[len(idx) // 2:])
    return np.sort(np.concatenate(fit)), np.sort(np.concatenate(ev))


def updates(common, y_fit, lp_fit, lp_ev):
    """{state: (risk in the evaluation rows, fitted intercept, fitted slope or None)} of the two updates."""
    a = common.fit_offset_intercept(y_fit, lp_fit)      # arguments (y, lp): the slope on lp is held at 1
    a2, b2 = common.fit_logistic_1d(lp_fit, y_fit)      # arguments (x, y): intercept and slope
    return {"INTERCEPT": (common.expit(a + lp_ev), a, None),
            "INTERCEPT_SLOPE": (common.expit(a2 + b2 * lp_ev), a2, b2)}


def small_cells(c):
    """True when one of tp, fp, tn, fn of an alert table is 1-9 (0 is not small)."""
    return any(0 < int(c[k]) < runlog.SMALL for k in CELLS)


def half_values(common, y, p, lp, fit, ev):
    """(value by row key, small-cell flag by (state, threshold probability)) of one split, measured in rows ev."""
    y_ev = y[ev]
    risks = {"AS_VALIDATED": (p[ev], None, None), **updates(common, y[fit], lp[fit], lp[ev])}
    values, small = {}, {}
    for state, (risk, a, b) in risks.items():
        if np.isfinite(risk).all():
            cal = common.calib_stats(y_ev, risk)
            nb = [r["nb_model"] for r in common.net_benefit(y_ev, risk, NB_GRID)]
            hide = [small_cells(common.confusion_at(y_ev, risk, pt)) for pt in NB_GRID]
        else:                           # a fit that did not converge: split_values counts the split and stops
            cal, nb, hide = dict.fromkeys(MEASURES, np.nan), [np.nan] * len(NB_GRID), [False] * len(NB_GRID)
        values.update({(state, m, None): cal[m] for m in MEASURES})
        values.update({(state, "nb", pt): v for pt, v in zip(NB_GRID, nb)})
        small.update({(state, pt): h for pt, h in zip(NB_GRID, hide)})
        if a is not None:
            values[(state, "fit_intercept", None)] = a
        if b is not None:
            values[(state, "fit_slope", None)] = b
    return values, small


def split_values(common, y, p, n_splits, seed):
    """dict(values by row key, small flags, sizes, covered): arrays over n_splits splits and the half counts."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    lp = common.logit(p)
    n, events = len(y), int(y.sum())
    sizes = half_sizes(n, events)
    # calib_stats clips an updated risk again, which moves the slope when an event lies at a stored risk of 0 or a
    # non-event at 1; a split with such a person in its evaluation half is left out of the slope guard
    edge = ((y == 1) & (p <= common.EPS)) | ((y == 0) & (p >= 1 - common.EPS))
    rng = np.random.RandomState(seed)
    values, small, covered = [], [], []
    for _ in range(n_splits):
        fit, ev = halves(y, rng)
        both = np.sort(np.concatenate([fit, ev]))
        whole = len(both) == n and np.array_equal(both, np.arange(n))
        assert whole and (len(fit), int(y[fit].sum()), len(ev), int(y[ev].sum())) == sizes, \
            "a split is not two halves of the sample with half of each class in the fitting half"
        v, s = half_values(common, y, p, lp, fit, ev)
        values.append(v)
        small.append(s)
        covered.append(not edge[ev].any())
    out = {k: np.array([v[k] for v in values], float) for k in row_keys()}
    bad = int((~np.isfinite(np.column_stack(list(out.values())))).any(axis=1).sum())
    assert bad == 0, f"{bad:,} of {n_splits:,} splits gave a value that is not finite (a fit that did not converge)"
    return dict(values=out, small={k: np.array([s[k] for s in small], bool) for k in small[0]}, sizes=sizes,
                covered=np.array(covered, bool))


def summarize(values):
    """(mean, 2.5th percentile, 97.5th percentile) of the split values of one row."""
    v = np.asarray(values, float)
    bad = int((~np.isfinite(v)).sum())
    assert len(v) >= MIN_VALUES and bad == 0, \
        f"a summary needs {MIN_VALUES:,} or more finite values: {len(v):,} values, {bad:,} of them not finite"
    lo, hi = np.percentile(v, [2.5, 97.5])
    return float(v.mean()), float(lo), float(hi)


# ------------------------------------------------------------------------------------------------ table
def outcome_rows(common, outcome, y, p, n_splits, seed):
    """(rows of recalibration.csv, net benefit rows left blank, splits the slope guard covered) of one outcome."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    where = f"{outcome} {DATASET} {MODEL}:"
    s = split_values(common, y, p, n_splits, seed)
    v, covered = s["values"], s["covered"]
    # the intercept update moves every log odds by the same amount, so it leaves the calibration slope as it was
    gap = np.abs(v[("INTERCEPT", "slope", None)] - v[("AS_VALIDATED", "slope", None)])
    off = int((gap[covered] > TOL).sum())
    assert off == 0, f"{where} the intercept update changed the slope in {off:,} of {int(covered.sum()):,} splits"
    n_fit, events_fit, n_eval, events_eval = s["sizes"]
    base = dict(outcome=outcome, dataset=DATASET, model=MODEL, n=len(y), events=int(y.sum()), n_fit=n_fit,
                events_fit=events_fit, n_eval=n_eval, events_eval=events_eval, n_splits=n_splits)
    rows, blank = [], 0
    for state, measure, pt in row_keys():
        mean, lo, hi = summarize(v[(state, measure, pt)])
        if measure == "nb":
            # as validated: the alert table of the whole sample, as for nb_ens of decision_curve.csv; after an
            # update: the alert table of any evaluation half
            hide = (small_cells(common.confusion_at(y, p, pt)) if state == "AS_VALIDATED"
                    else bool(s["small"][(state, pt)].any()))
            if hide:
                mean = lo = hi = None
                blank += 1
        rows.append(dict(base, state=state, measure=measure, threshold_prob=pt, mean=mean, p025=lo, p975=hi))
    return rows, blank, int(covered.sum())


def small_counts(t):
    """Number of counts of 1-9 that the table would hold or give by difference (persons minus the part shown)."""
    cells = [t[c] for c in COUNT_COLS] + [t[a] - t[b] for a, b in REST_PAIRS]
    return int(sum(((c > 0) & (c < runlog.SMALL)).sum() for c in cells))


def table_of(rows):
    """The frame that is written: the rows of every outcome in table order, with no count of 1-9."""
    t = pd.DataFrame(rows, columns=COLS)
    off = int((t.groupby("outcome", sort=False).size() != len(row_keys())).sum())
    assert len(t) > 0 and off == 0, f"{off:,} outcomes do not have {len(row_keys()):,} rows"
    k = small_counts(t)
    assert k == 0, f"{k:,} counts of the table, written or left by difference, are 1-9"
    return t


def write(rows):
    """Write recalibration.csv from the rows of every outcome."""
    return runlog.write_table(table_of(rows), TABLE, COUNT_COLS)


# ------------------------------------------------------------------------------------------------ inputs
def table_row(t, outcome, name):
    """The row of performance.csv or calibration.csv for one outcome, KN_PRIMARY and the ensemble."""
    r = t[(t["outcome"] == outcome) & (t["dataset"] == DATASET) & (t["model"] == MODEL)]
    assert len(r) == 1, f"{name} has {len(r):,} rows for one outcome, dataset and model"
    return r.iloc[0]


def same_count(cell, value):
    """True when a count cell of a table ('<10' for 1-9) agrees with a count."""
    return 0 < value < runlog.SMALL if cell == "<10" else cell.isdigit() and int(cell) == value


def close(cell, value):
    """True when a number cell of a table is within TOL of a value."""
    try:
        return abs(float(cell) - value) <= TOL
    except ValueError:
        return False


def checked_input(common, C, outcome, perf, cal, summary):
    """(y, p) of one prediction file, once it is the evaluated file and agrees with the tables of s01 to s03."""
    where = f"{outcome} {DATASET} {MODEL}:"
    C.summary_row(summary, outcome)                     # the tables come from a run with the same SYNTHETIC setting
    f = C.read_preds(MODEL, outcome, DATASET)
    assert f.attrs["preds_sha256"] == C.recorded_sha(MODEL, outcome, DATASET, perf), \
        f"{where} the prediction file differs from the one that was evaluated"
    y, p = f["y"].to_numpy(float), f["p"].to_numpy(float)
    bad = int((~np.isin(y, (0.0, 1.0))).sum())
    assert bad == 0, f"{where} {count_text(bad)} labels are not 0 or 1"
    bad = int((~np.isfinite(p) | (p < 0) | (p > 1)).sum())
    assert bad == 0, f"{where} {count_text(bad)} predictions missing or outside 0-1"
    n, events = len(y), int(y.sum())
    C.check_counts(outcome, DATASET, n, events)
    rows = [table_row(perf, outcome, "performance.csv"), table_row(cal, outcome, "calibration.csv")]
    off = sum(not same_count(r[col], val) for r in rows for col, val in (("n", n), ("events", events)))
    assert off == 0, f"{where} {off:,} of 4 n and events cells of performance.csv and calibration.csv differ"
    least = 2 * C.MIN_CLASS             # each half then holds at least MIN_CLASS events and MIN_CLASS non-events
    assert min(events, n - events) >= least, f"{where} fewer than {least:,} events or non-events"
    now = common.calib_stats(y, p)
    off = sum(not close(rows[1][k], now[k]) for k in MEASURES)
    assert off == 0, f"{where} {off:,} of {len(MEASURES):,} calibration measures differ from calibration.csv"
    return y, p


# ------------------------------------------------------------------------------------------------ main
def main():
    t0 = time.time()
    import common
    import cohort as C

    C.remove_files([os.path.join(runlog.HERE, TABLE)])
    assert N_SPLITS >= MIN_VALUES, "fewer splits than a percentile needs"
    perf, cal, summary = (C.read_table(name) for name in ("performance.csv", "calibration.csv", "train_summary.csv"))
    say(f"splits: {N_SPLITS:,}")
    data = {outcome: checked_input(common, C, outcome, perf, cal, summary) for outcome in C.OUTCOMES}
    say(f"prediction files agree with performance.csv and calibration.csv: {len(data):,} of {len(C.OUTCOMES):,}")

    rows, blank = [], 0
    for outcome, (y, p) in data.items():
        t1 = time.time()
        part, hidden, covered = outcome_rows(common, outcome, y, p, N_SPLITS, C.SEED)
        rows += part
        blank += hidden
        r = part[0]
        say(f"{outcome} {DATASET} {MODEL}: {count_text(r['n'])} persons, {count_text(r['events'])} events; "
            f"fitting half {count_text(r['n_fit'])} ({count_text(r['events_fit'])}), "
            f"evaluation half {count_text(r['n_eval'])} ({count_text(r['events_eval'])}) ({time.time() - t1:.0f} s)")
        say(f"{outcome} {DATASET} {MODEL}: slope guard covered {covered:,} of {N_SPLITS:,} splits")

    write(rows)
    say(f"net benefits left blank: {blank:,}")
    say("tables written: " + TABLE)
    say(f"s18 done ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    runlog.run(main, __file__)
