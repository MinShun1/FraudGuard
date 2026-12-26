# 1_Data

The dataset is **not** stored in this repository. Its licence does not allow sharing adapted
versions, and the raw file is large; see `docs/data_licence.md`.

## Getting the data

1. Open the Kaggle page listed in `Link to Kaggle Dataset.txt`
   (https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022).
2. Download **`Base.csv`** only (the other five files are variants that FraudGuard does not use
   yet).
3. Save it as `1_Data/raw/Base.csv`.

## Checking and preparing it

```powershell
uv run dvc repro --single-item validate
```

This runs only the `validate` stage of `dvc.yaml`. The stage reads the whole dataset, all months
and labels included, and checks its integrity: schema, 1,000,000 rows, 32 columns, 11,029 fraud
cases (the counts printed by the original notebook), and the SHA-256 pinned in
`configs/data.yaml`. If every check passes, it writes the Parquet copy
`1_Data/processed/base_validated.parquet` and the validation summary
`reports/data/validation_summary.json`, replacing earlier versions.

**Always give both `--single-item` and the stage name.** If either is missing, DVC can also run the
diagnostic and training stages on the real dataset. See
[Running the pipeline safely](../README.md#running-the-pipeline-safely).

## What is tracked and what is not

| Path | In git? |
|---|---|
| `raw/Base.csv` | No (git-ignored; DVC records its hash in `raw/Base.csv.dvc`) |
| `raw/Base.csv.dvc` | Yes (a small pointer file with the hash, no data) |
| `processed/` | No (built by DVC, kept in the local DVC cache) |
| `Link to Kaggle Dataset.txt` | Yes (original file, unchanged) |
