"""s01 - development cohort, eligible KNHANES adults, the person-level split and the cohort tables
(run by the data holder).

Writes the person-level caches cache/dev.parquet and cache/knhanes.parquet, and these aggregate tables:

  cohort_flow.csv                flow steps, exclusion reasons and analysis populations (n, events)
  cohort_checks.csv              consistency counts, rule counts, unit medians and the split
  baseline_characteristics.csv   persons per sample and dataset, inputs and outcomes in stored units
  input_levels.csv               levels of the inputs, with the KNHANES codes behind each level
  knhanes_coding.csv             KNHANES codes per year and variable, and the value each one becomes

When a check stops the run, cohort_checks.csv (and knhanes_coding.csv, once the survey files are read) are written
up to that point, with a last row saying so. Command, in the working folder:
    python s01_build_cohort.py > logs/s01_build_cohort.out 2> cache/s01_build_cohort.err
"""
import os
import time

import numpy as np
import pandas as pd

import runlog
from runlog import count_text, say

OUTPUTS = ("cohort_flow.csv", "cohort_checks.csv", "baseline_characteristics.csv", "input_levels.csv",
           "knhanes_coding.csv")
FLOW_COLS = ["source", "sample", "order", "key", "parent", "kind", "label", "n", "excluded", "events"]
CHECK_COLS = ["source", "item", "n", "value", "note"]
BASE_COLS = ["sample", "dataset", "variable", "level", "n", "pct", "mean", "sd", "median", "q1", "q3", "unit"]
LEVEL_COLS = ["source", "input", "level", "n", "pct", "kn_codes"]
CODING_COLS = ["section", "year", "variable", "target", "code", "maps_to", "n_records", "n_adults"]
BANDS = ["not measured", "below", "at or above"]
STATS = ("mean", "sd", "median", "q1", "q3")


def masked_pct(df):
    """pct blank where the row's n is 1-9."""
    small = df["n"].between(1, runlog.SMALL - 1)
    df.loc[small, "pct"] = np.nan
    return df


def write_checks(rows):
    runlog.write_table(pd.DataFrame(rows, columns=CHECK_COLS), "cohort_checks.csv", ["n"])


def write_coding(rows):
    runlog.write_table(pd.DataFrame(rows, columns=CODING_COLS), "knhanes_coding.csv", ["n_records", "n_adults"])


# ------------------------------------------------------------------------------------------------ split
def split_checks(C, dev, ck):
    """SPLIT rows; asserts disjoint roles and the stratification of the split."""
    role = dev["role"].to_numpy(object)
    tr, te = role == "DEV_TRAIN", role == "DEV_TEST"
    assert (tr | te).all(), "development cohort persons without a role"
    both = len(set(dev["id"].to_numpy()[tr]) & set(dev["id"].to_numpy()[te]))
    ck += [dict(source="SPLIT", item="development cohort persons", n=len(dev), value=None, note="logged"),
           dict(source="SPLIT", item="training persons", n=int(tr.sum()), value=None, note="logged"),
           dict(source="SPLIT", item="test persons", n=int(te.sum()), value=None, note="logged"),
           dict(source="SPLIT", item="persons in both training and test", n=both, value=None, note="asserted 0")]
    assert both == 0, f"{count_text(both)} persons in both training and test"
    st = dev["stratum"].to_numpy(int)
    worst = 0.0
    for k in range(9):
        text = f"glucose {BANDS[k // 3]}, HbA1c {BANDS[k % 3]}"
        nk = int((st == k).sum())
        for name, m in (("training", tr), ("test", te)):
            ck.append(dict(source="SPLIT", item=f"{name} persons in stratum {k}", n=int((m & (st == k)).sum()),
                           value=text, note="logged"))
        if nk:
            worst = max(worst, abs(int((te & (st == k)).sum()) - nk * te.sum() / len(dev)))
    ck.append(dict(source="SPLIT", item="largest gap between a stratum's test persons and its share (persons)", n=None,
                   value=round(worst, 2), note="asserted below 1"))
    assert worst < 1 + 1e-9, "a stratum's test persons differ from its share by one person or more"
    off = int(((st // 3 == 0) != ~dev["in_glu"].to_numpy(bool)).sum()
              + ((st % 3 == 0) != ~dev["in_a1c"].to_numpy(bool)).sum())
    ck.append(dict(source="SPLIT", item="persons whose stratum disagrees with the same-day lab flags", n=off,
                   value=None, note="asserted 0"))
    assert off == 0 and (st > 0).all(), f"{count_text(off)} persons whose stratum disagrees with the same-day lab flags"


# ------------------------------------------------------------------------------------------------ baseline
def summary(v):
    v = v[~np.isnan(v)]
    if len(v) < 100:
        return {s: np.nan for s in STATS}
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    return dict(mean=v.mean(), sd=v.std(ddof=1), median=med, q1=q1, q3=q3)


def as_levels(C, values):
    """Coded values as level text, '(missing)' where NaN."""
    v = pd.Series(np.asarray(values, float))
    lut = {u: C.level_text(u) for u in v.dropna().unique()}
    return v.map(lut).fillna("(missing)").to_numpy(object)


def ordered(keys, order=None):
    """Levels to write: all of order (zero counts included), then other numeric levels, then '(...)' levels."""
    first = list(order or [])
    rest = [k for k in keys if k not in first]
    num = sorted((k for k in rest if not k.startswith("(")), key=lambda k: (pd.to_numeric(k, errors="coerce"), k))
    return first + num + sorted(k for k in rest if k.startswith("("))


def describe(rows, C, sample, dataset, d, source):
    """Rows of baseline_characteristics.csv for one sample and dataset."""
    n = len(d)

    def add(variable, level, k, stats=None, unit=""):
        rows.append(dict(sample=sample, dataset=dataset, variable=variable, level=level, n=int(k),
                         pct=100.0 * k / n if n else np.nan, **(stats or {s: np.nan for s in STATS}), unit=unit))

    def cont(variable, values, unit, absent=None):
        v = np.asarray(values, float)
        add(variable, "", int((~np.isnan(v)).sum()), summary(v), unit)
        if absent:
            add(variable, absent, int(np.isnan(v).sum()))

    def cat(variable, values, order=None):
        vc = pd.Series(values, dtype=object).fillna("(missing)").value_counts()
        for k in ordered(list(vc.index), order):
            add(variable, k, int(vc.get(k, 0)))

    add("persons", "", n)
    cont("age", d["age"], "years")
    cat("age_band", C.age_band(d["age"].to_numpy(float)), C.AGE_BANDS)
    cat("male", as_levels(C, d["male"]))
    for c in C.DIPSTICK:
        cat(c, as_levels(C, d[c]))
    for c in ("ua_pH", "ua_sg"):
        cont(c, d[c], "")
    glu = d["glu_value"].to_numpy(float)
    if source == "KN":                  # fasting plasma glucose: fasting 8 hours or longer (the GLU sample) only
        glu = np.where(d["in_glu"].to_numpy(bool), glu, np.nan)
    cont("glucose", glu, "mg/dL", "(not measured)")
    cont("hba1c", d["a1c_value"], "%", "(not measured)")
    for key, o in (("glu_label", C.OUTCOMES["GLU"]), ("a1c_label", C.OUTCOMES["A1C"])):
        m = d[o["sample"]].to_numpy(bool)
        lab = np.full(n, "(not measured)", dtype=object)
        y = C.outcome_label(d[o["value"]].to_numpy()[m], d[o["cmp"]].to_numpy(object)[m], o["threshold"])
        lab[m] = np.where(y == 1, "1", "0")
        cat(key, lab, ["0", "1", "(not measured)"])
    if source == "DEV":
        cat("checkup_day", np.where(d["checkup_day"].to_numpy(bool), "1", "0"), ["0", "1"])
        cat("urine_period", C.urine_period(d["urine_year"].to_numpy(int)), C.URINE_PERIODS)
    else:
        cat("period", d["period"].to_numpy(object), C.KN_PERIODS)
        cont("fast_hours", d["fast_hours"], "hours", "(missing)")
        fh = d["fast_hours"].to_numpy(float)
        cat("fasted_8h", np.where(np.isnan(fh), None, np.where(fh >= C.FAST_MIN_HOURS, "1", "0")),
            ["0", "1", "(missing)"])
        for c in ("diagnosis", "treatment"):
            cat(c, d[c].to_numpy(object), list(C.MEANINGS))


def baseline(C, dev, kn):
    rows = []
    role = dev["role"].to_numpy(object)
    for sample, col in (("ANY", None), ("GLU", "in_glu"), ("A1C", "in_a1c")):
        dm = np.ones(len(dev), bool) if col is None else dev[col].to_numpy(bool)
        km = np.ones(len(kn), bool) if col is None else kn[col].to_numpy(bool)
        for dataset, m in (("DEV", dm), ("DEV_TRAIN", dm & (role == "DEV_TRAIN")),
                           ("DEV_TEST", dm & (role == "DEV_TEST"))):
            describe(rows, C, sample, dataset, dev[m], "DEV")
        for dataset, m in (("KN_ALL", km), ("KN_PRIMARY", km & kn["primary"].to_numpy(bool))):
            describe(rows, C, sample, dataset, kn[m], "KN")
    out = masked_pct(pd.DataFrame(rows, columns=BASE_COLS))
    out["pct"] = out["pct"].astype(float).round(2)
    for c in STATS:                     # rounded for display only after any unit conversion (s08)
        out[c] = out[c].astype(float).round(8)
    return out


def input_levels(C, dev, kn):
    rows = []
    for source, d in (("DEV", dev), ("KN", kn)):
        for c in C.DIPSTICK + ["male"]:
            lev = as_levels(C, d[c])
            if source == "KN":
                raw = (np.where(d["male"].to_numpy(float) == 1, "1", "2") if c == "male"
                       else C.code_texts(d[C.KN_RAW[c]]).to_numpy(object))
            vc = pd.Series(lev).value_counts()
            for k in ordered(list(vc.index)):
                codes = ""
                if source == "KN":
                    found = pd.unique(raw[lev == k])
                    codes = ",".join(sorted(found, key=lambda x: (pd.to_numeric(x, errors="coerce"), x)))
                rows.append(dict(source=source, input=c, level=k, n=int(vc[k]), pct=100.0 * vc[k] / len(d),
                                 kn_codes=codes))
    out = masked_pct(pd.DataFrame(rows, columns=LEVEL_COLS))
    out["pct"] = out["pct"].round(2)
    return out


# ------------------------------------------------------------------------------------------------ main
def main():
    t0 = time.time()
    import cohort as C
    for f in OUTPUTS:
        p = os.path.join(runlog.HERE, f)
        if os.path.exists(p):
            os.remove(p)
    for p in (C.DEV_CACHE, C.KN_CACHE):
        if os.path.exists(p):
            os.remove(p)

    checks, coding = [], []
    try:
        table = C.load_code_table(checks=checks)
        say(f"code table: {count_text(len(table))} rows")
        dev, dev_flow, _ = C.dev_cohort(checks)
        dev.insert(1, "role", pd.array(C.person_split(dev), dtype="string"))
        split_checks(C, dev, checks)
        dev_flow += C.dev_final_rows(dev)
        train = int((dev["role"] == "DEV_TRAIN").sum())
        say(f"development cohort: {count_text(len(dev))} persons; training {count_text(train)}, "
            f"test {count_text(len(dev) - train)} ({time.time() - t0:.0f} s)")
        kn, kn_flow, _, _ = C.kn_cohort(table, checks, coding)
        say(f"KNHANES eligible adults: {count_text(len(kn))} ({time.time() - t0:.0f} s)")
    except Exception:
        checks.append(dict(source="RUN", item="s01 stopped at a failed check; rows above were written before it",
                           n=None, value=None, note="stopped"))
        write_checks(checks)
        if coding:
            write_coding(coding)
        raise

    dev_flow.sort(key=lambda r: r["order"])
    flow = pd.DataFrame(dev_flow + kn_flow, columns=FLOW_COLS)
    runlog.write_table(flow, "cohort_flow.csv", ["n", "excluded", "events"])
    write_checks(checks)
    write_coding(coding)
    base = baseline(C, dev, kn)
    runlog.write_table(base, "baseline_characteristics.csv", ["n"])
    levels = input_levels(C, dev, kn)
    runlog.write_table(levels, "input_levels.csv", ["n"])
    say(f"tables: flow {count_text(len(flow))} rows, checks {count_text(len(checks))}, "
        f"baseline {count_text(len(base))}, input levels {count_text(len(levels))}, coding {count_text(len(coding))}")

    C.write_cache(dev, kn)
    for outcome in C.OUTCOMES:
        for dataset in C.DATASETS:
            X, y, keys = C.outcome_frame(outcome, dataset)
            missing = int(X.isna().sum().sum())
            assert missing == 0, f"{count_text(missing)} missing inputs in an outcome frame"
            assert len(keys) == len(y) == len(X), "outcome frame parts differ in length"
            C.check_counts(outcome, dataset, len(y), int(y.sum()))
            say(f"{outcome} {dataset}: persons {count_text(len(y))}, events {count_text(int(y.sum()))}")
    say(f"s01 done ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    runlog.run(main, __file__)
