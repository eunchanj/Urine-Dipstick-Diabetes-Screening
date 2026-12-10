# Urine dipstick results, age, and sex to rank adults for glycated hemoglobin and glucose testing: Development and external validation study

This repository holds the analysis code of the paper with the title above. It holds no data, no model files, and no results.

## Authors

- Eun Chan Jang, https://orcid.org/0009-0002-4745-0167
- Pado Song, https://orcid.org/0000-0002-8302-6833
- Joung Eun Kim, https://orcid.org/0009-0002-1893-1156
- Myung Hwa Han, https://orcid.org/0000-0002-2335-9492
- Kiheon Lee (corresponding author), https://orcid.org/0000-0002-7139-2342

## What the code does

The code develops and evaluates models that use urine dipstick results, age, and sex to rank adults for a blood test. It has two outcomes, and each has its own ensemble, comparators, and thresholds.

- **HbA1c outcome:** glycated hemoglobin (HbA1c) ≥48 mmol/mol (6.5%), measured on the day of the index urinalysis in the hospital records and at the examination in the survey.
- **Glucose outcome:** glucose ≥7.0 mmol/L (126 mg/dL): same-day serum glucose in the hospital records, with fasting status not recorded, and fasting glucose after a fast of at least 8 hours in the survey. The glucose outcome therefore differs between the two data sets.
- **Development:** hospital records, split by person into a training set and a test set. Each outcome is analyzed in the people of a set who have its measurement. All thresholds are set in the test set.
- **External validation:** the Korea National Health and Nutrition Examination Survey (KNHANES) 2016-2024. The survey is used only for evaluation, except in the recalibration analysis (`s18_recalibration.py`). `KN_PRIMARY` is eligible adults without diagnosed or treated diabetes; `KN_ALL` is all eligible adults.
- **Models:** for each outcome, LightGBM, XGBoost, and CatBoost learners, tuned with Optuna, combined by soft voting, and calibrated by isotonic regression.
- **Comparators:** three logistic regressions for each outcome, and two simple rules, age ≥35 years and urine glucose ≥trace.

## Inputs

Each ensemble has the same 11 inputs: nine urine dipstick results (glucose, protein, ketones, bilirubin, blood, nitrite, urobilinogen, pH, and specific gravity), age, and sex.

Leukocyte esterase is not an input, because the survey has no such field.

## Scripts

Scripts s00-s07 and s18 read individual-level data and are run by the data holder. Scripts s08-s11 build the tables, figures, and numbers from the aggregate tables that these scripts write, and open no individual-level file.

An aggregate table is a CSV or JSON file at the top level of `working/` (`environment.txt` is plain text), with counts of 1-9 shown as `<10`. Person-level files stay in `working/cache/` and in the model folder.

| Script | Reads | Writes |
|---|---|---|
| `s00_env_check.py` | The file details and single columns of the hospital and survey files | `environment.txt`, `knhanes_variables.csv`, `knhanes_values.csv`, `knhanes_numeric.csv`, `dev_schema.csv`, `dev_values.csv`, `dev_numeric.csv`, `data_checks.csv` |
| `s01_build_cohort.py` | The hospital and survey files, `notes/knhanes_codes.csv` | Person-level `cache/dev.parquet`, `cache/knhanes.parquet`; `cohort_flow.csv`, `cohort_checks.csv`, `baseline_characteristics.csv`, `input_levels.csv`, `knhanes_coding.csv` |
| `s02_train.py` | The training set in `cache/dev.parquet`, `cohort_flow.csv` | In the model folder: `ens_GLU.joblib`, `ens_A1C.joblib`, six `optuna_<outcome>_<learner>.csv`, `ens_config.json`, a `.gitignore`; `hyperparameters.csv`, `train_summary.csv` |
| `s03_predict_evaluate.py` | The ensembles, `cache/dev.parquet`, `cache/knhanes.parquet`, `train_summary.csv`, `cohort_flow.csv` | Six person-level `cache/preds_ENS_<outcome>_<dataset>.parquet`; `performance.csv`, `calibration.csv`, `calibration_bins.csv`, `prediction_histogram.csv`, `roc_points.csv` |
| `s04_comparators.py` | The two caches, the predictions of s03, `train_summary.csv`, `performance.csv`, `cohort_flow.csv` | 18 person-level `cache/preds_<regression>_<outcome>_<dataset>.parquet`; six `lr_<regression>_<outcome>.joblib` in the model folder; `model_comparison.csv`, `roc_points_lr.csv`, `lr_coefficients.csv` |
| `s05_thresholds.py` | The two caches, the predictions of s03 and s04, `performance.csv`, `model_comparison.csv`, `cohort_flow.csv` | `thresholds.json`, `operating_points.csv`, `comparators_alert.csv`, `decision_curve.csv` |
| `s06_subgroups_sensitivity.py` | The two caches, the predictions of s03 and s04, `performance.csv`, `calibration.csv`, `model_comparison.csv`, `cohort_flow.csv` | `subgroups.csv`, `sensitivity.csv` |
| `s07_shap.py` | The ensembles, the two caches (only the development test set is used), the predictions of s03, `train_summary.csv`, `performance.csv`, `cohort_flow.csv` | Person-level `cache/shap_GLU.parquet`, `cache/shap_A1C.parquet`; `shap_summary.csv`, `shap_by_level.csv` |
| `s18_recalibration.py` | The predictions of s03 for `KN_PRIMARY`, `performance.csv`, `calibration.csv`, `train_summary.csv`, `cohort_flow.csv` | `recalibration.csv` |
| `s08_tables.py` | The aggregate tables | `manuscript/tables/`, `manuscript/tables.md`, `supplement/tables/` |
| `s09_figures.py` | The aggregate tables | `figures/`, `supplement/figures/` |
| `s10_supplement.py` | The outputs of s08 and s09 under `supplement/` | `supplement/Supporting_Information.md`, `supplement/supplement_index.csv` |
| `s11_numbers.py` | The aggregate tables | `manuscript/numbers.csv` |

In these names `<outcome>` is `GLU` or `A1C`, `<dataset>` is `DEV_TEST`, `KN_PRIMARY`, or `KN_ALL`, `<learner>` is `lgb`, `xgb`, or `cat`, and `<regression>` is `LR_AGESEX`, `LR_AGESEX_UGLU`, or `LR11`. The folders of s08-s11 lie next to `working/`.

s08 writes Tables 1 to 3 (`manuscript/tables/`) and Tables S1 to S14 (`supplement/tables/`). s09 writes Figures 1 to 4 (`figures/`), each as two panel files, `<id>_a` for panel A and `<id>_b` for panel B, and Figures S1 to S4 (`supplement/figures/`), each as one image. s10 assembles the supplement, headed "Supplemental Digital Content 1", in `supplement/Supporting_Information.md`. Tables and figures that show both outcomes give HbA1c first, then glucose; this is an order of presentation only.

The other files of `working/` are shared code: `cohort.py` (cohorts and person-level files), `recipe.py` (tuning and fitting of an ensemble), `common.py` (statistics), `runlog.py` (status lines and masked counts), `display.py` and `figstyle.py` (formats of the tables and figures), and `aggregate_guard.py` (keeps s08-s11 away from individual-level files). In `cohort.py` and `s00_env_check.py`, "atlas" names the two derived hospital tables, `LAB_DAY` and `DIPSTICK_EPISODE`.

The scripts that assemble the manuscript files are not included. `s10_supplement.py` therefore leaves the article title, the first author, and the methods paragraphs of its output as `[[TEXT: ...]]` placeholders.

This copy was prepared for readers after the analysis was run: comments, messages, and some setting names were edited, the listings of `s00_env_check.py` differ slightly, and `aggregate_guard.py` names only the output folders of these scripts. In a trial on made-up data it gave the same cohorts and predictions as the code that was run, and on the study's aggregate tables its s08-s11 gave the same tables, figures, and numbers. Both trials were made before `s18_recalibration.py` was added and before the latest changes to s08-s11.

## Environment

Python 3.13.5, with the versions below, which `requirements.txt` also pins:

| Package | Version |
|---|---|
| catboost | 1.2.8 |
| cycler | 0.11.0 |
| joblib | 1.4.2 |
| lightgbm | 4.6.0 |
| matplotlib | 3.10.0 |
| numpy | 2.1.3 |
| optuna | 4.8.0 |
| pandas | 2.2.3 |
| pillow | 11.1.0 |
| pyarrow | 19.0.0 |
| pyreadstat | 1.3.5 |
| scikit-learn | 1.6.1 |
| scipy | 1.15.3 |
| xgboost | 3.1.2 |

```sh
pip install -r requirements.txt
```

The commands in this file are for a macOS or Linux shell. On macOS, LightGBM and XGBoost need OpenMP: `brew install libomp`.

`s09_figures.py` draws the main figures in Arial and stops when that font is not installed.

The analysis was run with a NumPy built on OpenBLAS. With another build, such as NumPy from pip on macOS (Accelerate), the predictions of the logistic regressions can differ in the last bits, and ties among them can then separate. In a trial on made-up data the results of the ensemble did not change, and those of the comparators changed slightly.

## Data

The Korea Disease Control and Prevention Agency makes the KNHANES data public (https://knhanes.kdca.go.kr).

The hospital records are not publicly available because of Korea's Personal Information Protection Act and the hospital's privacy rules. Requests go to the corresponding author (the address is at the end of `LICENSE`) and need the approval of the hospital's review board.

The model files are available from the corresponding author on reasonable request. None are in this repository. A received ensemble can be loaded with joblib under the versions above and given a table with the columns of `INPUTS` in `cohort.py`, in that order and coding. s03-s07 accept only an ensemble whose SHA-256 is in the `train_summary.csv` that s02 wrote with it, and they need the hospital files.

## Hospital files

The scripts that made these four files from the hospital's records are not included. To use other records, build files with the same columns. The two CSV files are in UTF-8.

- `DATA_PATH`, CSV: `일련번호` (person number, a whole number; a person's first row is used), `소변검사일자` (urine test date), `age_at_urine_test`, `성별` (M or F), `days_difference` (days to the nearest blood test; used in checks only), `수진일자` (health checkup date, blank if none), `ua_glucose`, `ua_protein`, `ua_ketone`, `ua_bilirubin`, `ua_blood`, `ua_urobilinogen`, `ua_nitrite`, `ua_pH`, `ua_sg`; optional `Glucose` and `hba1c` (agreement counts). It holds people with a first urinalysis and a blood test within 365 days.
- `RAW_FIRST`, CSV, one row per person: `일련번호`, `소변검사일시` (date and time), `ua_nitrite` as text (POSITIVE, +, NEGATIVE, -, 0).
- `LAB_DAY`, Parquet, one row per person and day: `id`, `date`, `glucose` (mg/dL), `hba1c` (%), each with `_cmp` (blank, =, <, <=, >, >=) and `_nrep`, then `age`, `adult`, `is_checkup`.
- `DIPSTICK_EPISODE`, Parquet: `id`, `dt`, `nitrite_pos` (a cross-check of nitrite).

Graded results are numbers: 0, 0.5, 1, 2, 3 (urine glucose also 4), nitrite 0 or 1. Text such as Trace counts as missing (a missing nitrite is then taken from `RAW_FIRST`). s01 stops when median glucose is outside 80-130 mg/dL or median HbA1c outside 5-7%, which catches a wrong unit. The study period is `STUDY_START` and `STUDY_END` of `cohort.py`; the flow labels in its `dev_cohort()` name the period and need the same change. No made-up data are included.

## How to run

Run everything in a terminal, from the `working` folder, in the order below. Set up once:

```sh
cd working
cp paths_local.example.py paths_local.py
mkdir -p logs cache
```

Then replace the placeholder paths in `paths_local.py`. `.gitignore` keeps that file, `cache/`, `logs/`, and every output out of the repository.

Each of s00-s07 and s18 is run in the same way. Standard output goes to `logs/<script>.out` and holds only counts and elapsed seconds. Standard error goes to `cache/<script>.err`. A traceback can hold values from the data, so keep `cache/` on your own computer. Each script also writes one line to `logs/<script>.status`: `OK`, or `FAIL <exception type> <file>:<line>`. When `grep` shows no status line, the script stopped before it began its work, for example at an import.

Long steps need a computer that stays awake and plugged in. `s02_train.py` takes the longest.

### Step 0: environment and data layout (s00)

```sh
rm -f logs/s00_env_check.status
python s00_env_check.py > logs/s00_env_check.out 2> cache/s00_env_check.err
grep -H . logs/s00_env_check.status
```

`notes/knhanes_codes.csv` gives the meaning of each survey code for diagnosis, treatment, pregnancy, and fasting time, by year. Compare it with `knhanes_variables.csv`, `knhanes_values.csv`, and the survey's codebook. s01 stops when this file is missing or when the data hold a code that it does not list.

If you edit the table in Excel, save it as "CSV UTF-8". s01 also accepts CP949, the plain CSV of Korean Excel, and no other encoding: a "Unicode text" file stops it with `UnicodeDecodeError`. The row `code table encoding` of `cohort_checks.csv` says which one was read.

### Step 1: cohorts and split (s01)

```sh
rm -f logs/s01_build_cohort.status
python s01_build_cohort.py > logs/s01_build_cohort.out 2> cache/s01_build_cohort.err
grep -H . logs/s01_build_cohort.status
```

When a check stops the run, `cohort_checks.csv` (and `knhanes_coding.csv`, once the survey files are read) are written up to that point, with a last `RUN` row, and the status line points to the line of that check.

Two settings of `cohort.py` decide rare hospital values: `GLU4_RULE` (urine glucose 4+ is merged with 3+) and `SEX_MISSING_RULE` (a person whose sex is not recorded is left out). The `RULE` rows of `cohort_checks.csv` count the people concerned. After changing either, go on as in "Running again" below.

### Step 2: fitting the ensembles (s02)

```sh
rm -f logs/s02_train.status
python s02_train.py > logs/s02_train.out 2> cache/s02_train.err
grep -H . logs/s02_train.status
```

The model folder is `MODEL_DIR` of `paths_local.py`. CatBoost also writes `catboost_info/` to the working folder. s02 never overwrites a fitted ensemble: it stops when `ens_*.joblib` are already in the model folder. To fit again, first move them to a subfolder, from inside the model folder:

```sh
mkdir -p old && mv ens_*.joblib old/
```

### Step 3: evaluation, comparators, thresholds, subgroups, and SHAP (s03-s07)

```sh
rm -f logs/s03_predict_evaluate.status logs/s04_comparators.status logs/s05_thresholds.status \
      logs/s06_subgroups_sensitivity.status logs/s07_shap.status
for s in s03_predict_evaluate s04_comparators s05_thresholds s06_subgroups_sensitivity s07_shap; do
  python $s.py > logs/$s.out 2> cache/$s.err || break
done
grep -H . logs/s0[3-7]_*.status
```

The loop stops at the first failure, and the scripts after it have no status file.

### Step 4: recalibration within the survey (s18)

```sh
rm -f logs/s18_recalibration.status
python s18_recalibration.py > logs/s18_recalibration.out 2> cache/s18_recalibration.err
grep -H . logs/s18_recalibration.status
```

s18 reads the predictions of s03 for `KN_PRIMARY` and stops unless they are the ones that `performance.csv` and `calibration.csv` describe. It then fits intercept and slope updates of the ensembles in one half of the survey sample and evaluates the risks as they stand and after each update in the other half, over repeated random splits. It writes `recalibration.csv` and no person-level file.

### Step 5: tables, figures, and numbers (s08-s11)

```sh
PYTHONDONTWRITEBYTECODE=1 python s08_tables.py
PYTHONDONTWRITEBYTECODE=1 python s09_figures.py
PYTHONDONTWRITEBYTECODE=1 python s10_supplement.py
PYTHONDONTWRITEBYTECODE=1 python s11_numbers.py
```

Each ends with a one-line summary (s09 prints a few note lines before it), exits with status 1 on a problem, and writes the list of the files it opened to `logs/opened_<script>.txt`. s08, s09, and s10 also say that `text_patterns.py` is missing and that the optional word checks were skipped. That is expected: that local file of writing checks is not part of this repository.

These four scripts were written for this study's tables. On other data s08 and s09 can stop where a count of 1-9 would be shown or would follow by subtraction, for example a flow step that excludes 1-9 people. The aggregate tables of s00-s07 and s18 are complete by then. s08-s11 also refuse any path with a folder whose name starts with `00_` or `03_`, so keep the repository outside such folders.

### Running again

Each of s01-s11 and s18 removes its own outputs when it starts. s00 overwrites them, so after a failed section older `knhanes_*.csv` can remain; the section rows of `data_checks.csv` say which sections ran. Later scripts check the SHA-256 of earlier outputs, so when the output of a step changes, run that step and all the steps after it.

- When the cohort changes, move `ens_*.joblib` to `old/` as in step 2 and go on from s02. Otherwise s03 and s04 stop, since the training set then differs from `train_summary.csv`.
- After s02, run s03-s07 again.
- After s03, run s18 again.
- After any of s01-s07 or s18, run s08-s11 again. No later script reads the outputs of s00.

To see every status line at once: `grep -H . logs/*.status`

## License

MIT, with the note at the end of `LICENSE`.

## Generative artificial intelligence

The use of generative artificial intelligence is described in the Methods of the paper.

## Citation

```text
Eun Chan Jang, Pado Song, Joung Eun Kim, Myung Hwa Han and Kiheon Lee. Urine dipstick results, age, and sex to rank adults for glycated hemoglobin and glucose testing: Development and external validation study. 2026.
```
