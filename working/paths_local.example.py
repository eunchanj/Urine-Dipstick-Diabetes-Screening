"""Local settings of the scripts that read individual-level data (s00-s07).

Copy this file to paths_local.py in the same folder and replace each placeholder path. paths_local.py stays on your
computer: .gitignore keeps it out of the repository. s08-s11 do not use it.
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))

# True only for a trial on made-up data: transport (.xpt) survey files are then accepted, and the variables
# URINE_SYNTH_TRIALS and URINE_SYNTH_BOOT can lower the Optuna trials and the bootstrap resamples. False for a real run.
SYNTHETIC = False

# hospital records; the columns are named at the top of cohort.py (PROC_COLS, LAB_COLS) and in its dev_cohort()
DATA_PATH = "/path/to/hospital/processed_first_visit.csv"       # each person's first urinalysis (first row is used)
RAW_FIRST = "/path/to/hospital/raw_first_visit.csv"             # the same urinalyses as recorded, nitrite as text
LAB_DAY = "/path/to/hospital/derived/lab_day_wide.parquet"      # one row per person and day with blood results
DIPSTICK_EPISODE = "/path/to/hospital/derived/dipstick_episode_wide.parquet"    # one row per urinalysis

# KNHANES: one SAS file per survey year, from https://knhanes.kdca.go.kr
KN_YEARS = list(range(2016, 2025))
KN_FILES = {y: f"/path/to/knhanes/hn{str(y)[-2:]}_all.sas7bdat" for y in KN_YEARS}
KN_CODE_TABLE = os.path.join(HERE, os.pardir, "notes", "knhanes_codes.csv")     # kept in this repository

# fitted models: keep this folder outside the repository; s02 and s04 create it
MODEL_DIR = "/path/to/models"
