# Phase 2 Implementation Log — Module 1: Data Preparation

**Date:** 2026-11-10  
**Status:** ✅ Complete

---

## Objective

Load the raw `atp_tennis.csv`, clean it, and produce three chronologically split CSV files
(`train.csv`, `val.csv`, `holdout.csv`) in `data/processed/`.

---

## Files Created

| File | Purpose |
|---|---|
| `src/data_prep.py` | Module 1 — `load_data()` and `split_data()` functions |
| `data/processed/train.csv` | Earliest 70% of cleaned rows |
| `data/processed/val.csv` | Next 15% of cleaned rows |
| `data/processed/holdout.csv` | Most recent 15% of cleaned rows (used in Module 5) |
| `tests/test_data_prep.py` | 6 pytest tests covering all Phase 8 data-prep checks |

---

## Steps Executed

### 1. Data Profiling

Before writing any code, the raw CSV was profiled to confirm:
- **Shape:** 69,100 rows × 17 columns.
- **Sentinel usage:** `Rank_1`/`Rank_2` use `-1` for 14/12 rows respectively; `Pts_1`/`Pts_2` use `-1` for ~15,652 rows.
- **No true NaN values** — all missing data was encoded as `-1`.
- **Surface / Round / Series / Court** cardinalities confirmed for Phase 3 encoding.

### 2. `load_data()` Implementation

Cleaning steps applied in order:

| Step | Action |
|---|---|
| Parse `Date` | `pd.read_csv(…, parse_dates=["Date"])` |
| Drop leakage cols | `Odd_1`, `Odd_2`, `Score` removed via `df.drop()` |
| Replace Pts sentinels | `Pts_1`, `Pts_2`: `-1` → `NaN`, cast to float |
| Replace Rank sentinels | `Rank_1`, `Rank_2`: `-1` → `NaN` |
| Drop missing ranks | `df.dropna(subset=["Rank_1", "Rank_2"])` |
| Derive target | `p1_wins = (Winner == Player_1).astype(int)` |
| Sort chronologically | `df.sort_values("Date").reset_index(drop=True)` |

### 3. `split_data()` Implementation

- Pure index-based slice on the already-sorted DataFrame — no `train_test_split`, no shuffling.
- Writes three CSV files to `data/processed/`.
- Returns `(train, val, holdout)` tuple for in-memory use by later modules.

### 4. Data Generated

| Split | Rows | Actual % |
|---|---|---|
| Train | 48,351 | 70.0% |
| Val | 10,361 | 15.0% |
| Holdout | 10,362 | 15.0% |
| **Total** | **69,074** | **100%** |

> 26 rows were removed: 14 with `Rank_1 == -1` and 12 with `Rank_2 == -1`.

### 5. Tests — All Passed ✅

6 pytest tests in `tests/test_data_prep.py`:

| Test | Check |
|---|---|
| `test_leakage_columns_absent` | `Odd_1`, `Odd_2`, `Score` not in cleaned output |
| `test_pts_sentinels_replaced` | No `-1` values remain in `Pts_1` / `Pts_2` |
| `test_split_sizes` | Train ≈ 70%, Val ≈ 15%, Holdout ≈ 15% (±2pp tolerance) |
| `test_p1_wins_binary` | `p1_wins` contains only `{0, 1}` |
| `test_chronological_order` | `Date` column is monotonically increasing |
| `test_no_missing_ranks` | `Rank_1` and `Rank_2` have zero NaN after cleaning |

```
6 passed, 1 warning in 2.74s
```
*(Warning is a pytest cache permissions issue — unrelated to correctness.)*

---

## Deviations from Plan

None. All steps completed exactly as specified in `IMPLEMENTATION_PLAN.md`.

---

## Decisions Made

- `Rank_1` / `Rank_2` `-1` sentinels are replaced with `NaN` **before** the `dropna` call,
  rather than filtering with `df[df["Rank_1"] != -1]`, to keep the logic consistent with
  how `Pts` columns are handled.
- `Pts_1` / `Pts_2` are cast to `float` (not `Int64`) for compatibility with scikit-learn
  imputers in Phase 3.
- The `save=True` default in `split_data()` writes files automatically when run as a script,
  but tests pass `save=False` to avoid touching the filesystem.

---

## Next Phase

**Phase 3 — Module 2: Feature Engineering** (`src/feature_engineering.py`)
