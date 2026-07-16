"""
Minimal notebook usage for migration step 1.
"""

from pathlib import Path

from regimes_original import (
    load_regimes_original_data,
    load_regimes_original_state,
    save_regimes_original_data,
    save_regimes_original_state,
)


DATA_DIR = Path("data")
STATE_DIR = Path("state")


# Normal startup after the data have been built and saved once:
raw_data_df, economic_variables_df, ff6_df = load_regimes_original_data(DATA_DIR)


# Run after rebuilding the three canonical DataFrames:
# saved_paths = save_regimes_original_data(
#     raw_data_df=raw_data_df,
#     economic_variables_df=economic_variables_df,
#     ff6_df=ff6_df,
#     data_dir=DATA_DIR,
#     save_excel_copies=True,
# )


# Save a selected checkpoint:
# checkpoint = save_regimes_original_state(
#     STATE_DIR / "regimes_original_checkpoint.pkl",
#     namespace=globals(),
#     include=[
#         "raw_data_df",
#         "economic_variables_df",
#         "ff6_df",
#     ],
# )


# Inspect a checkpoint without modifying the notebook namespace:
# state = load_regimes_original_state(checkpoint)


# Restore a checkpoint explicitly:
# load_regimes_original_state(
#     checkpoint,
#     target_namespace=globals(),
#     restore=True,
#     overwrite=False,
# )
