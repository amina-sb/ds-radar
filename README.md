# ds-radar

Compare two snapshots of a dataset - last week's training data and today's
scoring batch, yesterday's warehouse extract and today's - and see what moved:
per-column distribution drift, schema changes, and spikes in missing values or
cardinality.

> Status: early development, nothing is released yet. See [ROADMAP.md](ROADMAP.md).

## Install (development)

```bash
git clone https://github.com/amina-sb/ds-radar
cd ds-radar
pip install -e ".[dev]"
pytest
```

## Drift metrics

Each metric takes the reference and current values of one column and returns a
`DriftResult` (`statistic`, `p_value` for tests, `effect_size` where one
exists, and the non-missing sample sizes). Numeric columns are binned at
deciles of the reference; categorical columns get one bin per category,
including categories that only appear in the current data.

```python
import numpy as np
from ds_radar import chi_square_test, js_distance, ks_test, psi

rng = np.random.default_rng(0)
train_age = rng.normal(40, 10, 50_000)
score_age = rng.normal(43, 10, 20_000)  # the scoring population got older

print(f"PSI     {psi(train_age, score_age).statistic:.3f}")
print(f"JS      {js_distance(train_age, score_age).statistic:.3f}")
print(f"KS      {ks_test(train_age, score_age).statistic:.3f}")

train_plan = rng.choice(["free", "pro", "team"], 50_000, p=[0.70, 0.25, 0.05])
score_plan = rng.choice(["free", "pro", "team", "trial"], 20_000, p=[0.55, 0.25, 0.05, 0.15])
res = chi_square_test(train_plan, score_plan)
print(f"plan    chi2={res.statistic:.0f}  Cramer's V={res.effect_size:.2f}")
print(f"plan    PSI={psi(train_plan, score_plan).statistic:.2f}")
```

| Function | Kind | Statistic | Notes |
| --- | --- | --- | --- |
| `psi` | numeric, categorical | population stability index | < 0.1 stable, 0.1-0.25 moderate, > 0.25 significant (rule of thumb) |
| `js_distance` | numeric, categorical | Jensen-Shannon distance, base 2 | bounded in [0, 1]; a true metric |
| `ks_test` | numeric | max gap between the empirical CDFs | no binning; p-value saturates on large samples |
| `chi_square_test` | numeric, categorical | chi-square homogeneity, Cramer's V | sparse bins pooled before testing |

How the bins are chosen, why empty bins are smoothed the way they are, and the
closed-form values the tests check against are in [docs/design.md](docs/design.md).

## Compare two snapshots

`compare` runs every check on two data frames and grades each finding `ok`,
`warn` or `drift`. A size-type finding (PSI, KS, a jump in missing values or
duplicates) is only raised when its test is also significant, so small
snapshots do not produce alarms from sampling noise.

```python
import numpy as np
import pandas as pd
from ds_radar import compare

rng = np.random.default_rng(1)


def snapshot(n, first_id, age_mean=40.0):
    return pd.DataFrame(
        {
            "user_id": [f"u{first_id + i}" for i in range(n)],
            "age": rng.normal(age_mean, 10, n),
            "plan": rng.choice(["free", "pro", "team"], n, p=[0.7, 0.25, 0.05]),
            "spend": rng.lognormal(3, 1, n),
        }
    )


ref = snapshot(10_000, 0)
cur = snapshot(10_000, 10_000, age_mean=47.0)
cur.loc[:799, "plan"] = "trial"  # a plan the model has never seen
cur.loc[1_000:1_599, "spend"] = np.nan  # an upstream join started failing

res = compare(ref, cur, overrides={"spend": {"missing_drift": 0.2}})
print(f"overall: {res.status.value}")
for col in res.columns:
    print(f"{col.column:<8} {col.status.value:<6}", end=" ")
    print(col.skipped or "; ".join(f.message for f in col.findings if f.status.value != "ok"))
```

`user_id` is recognised as an identifier and only checked for missing and
constant values. Options:

| Argument | Purpose |
| --- | --- |
| `thresholds` | a `Thresholds` with the warn / drift levels and `alpha` for every column |
| `overrides` | per-column `Thresholds`, or a dict of the fields to change (`{"psi_drift": 0.5}`) |
| `kinds` | force `"numeric"` or `"categorical"`, e.g. for integer codes |
| `ignore` | columns to leave out of every check, including duplicates |
| `keys` | columns that identify a row, for the duplicate check |

Why the defaults are what they are is in [docs/design.md](docs/design.md),
section 9.

## Command line

```bash
ds-radar train.csv today.csv                     # text summary, exit 1 on drift
ds-radar train.parquet today.parquet -o report.md
ds-radar train.csv today.csv -o report.html --title "Nightly customers"
ds-radar train.csv today.csv -f json --fail-on warn --dates created_at
```

The exit status is 0 when the overall status is below `--fail-on` (`drift` by
default; `warn` or `never` also work), 1 when it is at or above it, and 2 on
bad arguments or unreadable input, so the command can gate a pipeline step.
Reports are `text` (only the problems, `-v` for every column), `markdown`,
`html` or `json`; the format follows the `--output` extension unless `-f` is
given. The HTML report is a single file with no scripts or external
resources, so it can be kept as a CI artifact; it adds a chart of the
reference and current share of rows per bin for every compared column.
Parquet input needs `pip install "ds-radar[parquet]"`.

Settings that belong to a pipeline go in a JSON file passed with `--config`:

```json
{
  "thresholds": {"alpha": 0.001},
  "columns": {
    "age": {"psi_warn": 0.2, "psi_drift": 0.5},
    "zip_code": {"kind": "categorical"},
    "comment": {"ignore": true}
  },
  "keys": ["order_id"],
  "dates": ["created_at"]
}
```

Command-line `--ignore`, `--dates`, `--categorical` and `--numeric` add to the
file; `--keys` and `--alpha` replace it. From Python, the same reports come
from `ds_radar.render.to_text` / `to_markdown` / `to_html` and
`ds_radar.report.to_json`.

## License

MIT
