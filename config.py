# -*- coding: utf-8 -*-
"""
Global configuration for the CO2 emission prediction pipeline.
Modify this file to change data paths, model settings, or feature options.
"""

import os

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
FULL_DATA   = os.path.join(BASE_DIR, "data", "raw",       "merged_data.csv")
SAMPLE_DATA = os.path.join(BASE_DIR, "data", "sample",    "sample_data.csv")
# Use the full dataset if present; otherwise fall back to the bundled sample
# (50 counties x 2001-2020) so the pipeline runs out of the box.
RAW_DATA    = FULL_DATA if os.path.exists(FULL_DATA) else SAMPLE_DATA
DATA_DIR    = os.path.join(BASE_DIR, "data", "processed")
OUTPUT_ROOT = os.path.join(BASE_DIR, "data", "predict")

# ── Data split scales ─────────────────────────────────────────────────────────
# 's' = spatial split (80/20 by uid), 't' = temporal split (2001-2016 / 2017-2020)
SCALES = ['s', 't']

# ── Target variable ───────────────────────────────────────────────────────────
TARGET_COL = 'co2'   # 'co2' (NTL-downscaled CEADs, main results) or 'co2_edgar' (EDGAR validation, Fig. S6)

# ── Feature selection ─────────────────────────────────────────────────────────
# Options: 'mi' (mutual information), 'rf' (random forest), 'pearson', None
FEATURE_METHODS = [None]
SELECT_K_LIST   = [20]

# Variable whitelist applied before feature selection.
# Set to [] or None to use all columns except the target.
SELECTED_FEATURES = [
    'prov_id', 'uid', 'year', 'dew', 'temp', 'pop',
    'gdp', 'area_crop', 'area_forest', 'area_urban', 'val_ind',
    'export', 'import', 'val_pri', 'val_sec', 'val_ter',
    'inc_urban', 'inc_rural', 'pass_vol', 'cars', 'coal_raw',
    'coal_clean', 'briquettes', 'coke', 'gas_coke', 'oil_crude',
    'gasoline', 'kerosene', 'diesel', 'oil_fuel', 'lpg',
    'gas_ref', 'gas_nat', 'heat', 'elec', 'evap',
    'wind', 'press', 'solar', 'precip', 'pm25',
]

# ── Training ──────────────────────────────────────────────────────────────────
K_FOLDS        = 5
GRID_MODE      = 'quick'  # 'quick': up to 2 values per hyperparameter; 'full': complete grids (Table S2)
N_BOOTSTRAP    = 5
DO_UNCERTAINTY = True
RANDOM_SEED    = 0
