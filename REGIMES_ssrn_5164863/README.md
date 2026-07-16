# `regimes_original` — migration step 1

This folder begins the clean reference implementation of the original REGIMES
academic paper.

## Naming

- `regimes_original`: original academic-paper implementation
- `regimes_extension`: later extension notebook/package
- RF + BL: unchanged for now

## Included in step 1

### Data access

- `load_fred_csv`
- `load_cboe_vix`
- `load_ff6_data`

### Canonical data persistence

- `save_regimes_original_data`
- `load_regimes_original_data`
- `regimes_original_data_exists`

The three canonical objects are:

1. `raw_data_df`
2. `economic_variables_df`
3. `ff6_df`

### Notebook-state persistence

- `save_regimes_original_state`
- `load_regimes_original_state`

## Not moved yet

Preprocessing, distance, timing, statistics, and plotting functions remain in
the notebook. This is deliberate: migration will occur in small groups and
each group will be verified before its notebook definitions are removed.

## Add this near the beginning of the notebook

```python
from pathlib import Path

from regimes_original import (
    load_regimes_original_data,
    load_regimes_original_state,
    save_regimes_original_data,
    save_regimes_original_state,
)

DATA_DIR = Path("data")
STATE_DIR = Path("state")
```

## Normal data load

```python
raw_data_df, economic_variables_df, ff6_df = load_regimes_original_data(DATA_DIR)
```

## Save the three canonical DataFrames

```python
saved_paths = save_regimes_original_data(
    raw_data_df=raw_data_df,
    economic_variables_df=economic_variables_df,
    ff6_df=ff6_df,
    data_dir=DATA_DIR,
    save_excel_copies=True,
)
```

## Save a notebook checkpoint

Prefer an explicit list of important objects:

```python
checkpoint = save_regimes_original_state(
    STATE_DIR / "regimes_original_checkpoint.pkl",
    namespace=globals(),
    include=[
        "raw_data_df",
        "economic_variables_df",
        "ff6_df",
    ],
)
```

To save all suitable nonprivate notebook data objects:

```python
checkpoint = save_regimes_original_state(
    namespace=globals(),
)
```

## Load without restoring

```python
state = load_regimes_original_state(checkpoint)
```

## Restore into the notebook

```python
load_regimes_original_state(
    checkpoint,
    target_namespace=globals(),
    restore=True,
    overwrite=False,
)
```

State files use pickle/cloudpickle. Only load files you created and trust.
