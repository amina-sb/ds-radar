# ds-radar

Compare two snapshots of a dataset - last week's training data and today's
scoring batch, yesterday's warehouse extract and today's - and see what moved:
per-column distribution drift, schema changes, values outside the range the
reference covered, and spikes in missing values or cardinality.

> Status: 0.9.0. The API and the JSON report format may change before 1.0. See [ROADMAP.md](ROADMAP.md) for what is next and
> [CHANGELOG.md](CHANGELOG.md) for what changed.

## Install

```bash
pip install "ds-radar @ git+https://github.com/amina-sb/ds-radar"
```

Requires Python 3.10+, NumPy, SciPy and pandas; add `[parquet]` after the
package name to read Parquet files, and `[multivariate]` for the
multivariate drift test (scikit-learn). To work on the code or run the bundled
example:

```bash
git clone https://github.com/amina-sb/ds-radar.git
cd ds-radar
pip install -e ".[dev]"
pytest
```

## Quickstart

[`examples/data`](examples/data) holds two monthly extracts of a synthetic
loan-applications table, made by
[`examples/make_example.py`](examples/make_example.py). October is the
reference, the data a credit model was trained on; November has four upstream
changes injected: a new lending partner whose integration sends income in
thousands, credit-bureau timeouts that blank `credit_score`, a new `gig`
employment type, and duplicate submissions from retries.
[`examples/radar.json`](examples/radar.json) names the key column, the
timestamp column, and `term_months` as a categorical code. From the
repository root:

```bash
ds-radar examples/data/applications_2026-10.csv examples/data/applications_2026-11.csv \
    --config examples/radar.json
```

```text
status: DRIFT
rows: 3000 reference, 3045 current; 4 of 9 columns flagged (2 drift, 2 warn), 2 skipped

(table)          drift  duplicate rows 0.00% -> 1.48%, p<0.001
employment_type  drift  PSI 0.291, p<0.001; 1 new category, 4.7% of rows, p<0.001
annual_income    drift  PSI 0.271, p<0.001; KS 0.223, p<0.001; 22.2% below the reference range, p<0.001
channel          warn   PSI 0.130, p<0.001
credit_score     warn   missing 2.1% -> 10.2%, p<0.001
```

The command exits with status 1 because the overall status is `drift`, so in a
pipeline the scoring step would stop here. Each line is one of the injected
changes: retried submissions show up as duplicate `application_id`s; the new
category moves `employment_type`; the incomes in thousands pile up in the
lowest income bin (PSI and KS both above their drift levels), and 22% of
November's incomes are below the lowest one in October; the partner
channel's growth is a moderate shift in `channel`; and the bureau timeouts
raise the missing rate of `credit_score` by eight points while the scores that
are present keep their distribution. `application_id` and `submitted_at` are
skipped as an identifier and a timestamp. Add `-o report.html` for a
report with a chart of every column's bins, or `-f json` for one a later step
can read.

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
`warn` or `drift`:

| Scope | Checks |
| --- | --- |
| table | added / removed / retyped columns, duplicate rows |
| every column | missing-value rate, collapse to a single value |
| numeric column | PSI, KS, share of values outside the reference range |
| categorical column | PSI, share of rows in categories the reference never had |

A size-type finding (PSI, KS, a jump in missing values or duplicates, a share
of new categories or out-of-range values) is only raised when its test is also
significant, so small snapshots do not produce alarms from sampling noise.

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
constant values; so is an integer key such as an auto-increment `order_id`
(distinct integers, sorted or with few gaps). Options:

| Argument | Purpose |
| --- | --- |
| `thresholds` | a `Thresholds` with the warn / drift levels and `alpha` for every column |
| `overrides` | per-column `Thresholds`, or a dict of the fields to change (`{"psi_drift": 0.5}`) |
| `kinds` | force `"numeric"` or `"categorical"`, e.g. for integer codes; a column with a set kind is never skipped as an identifier |
| `ignore` | columns to leave out of every check, including duplicates |
| `keys` | columns that identify a row, for the duplicate check |
| `weights`, `default_weight` | grade by column weight instead of the worst column (below) |

By default the overall status is the worst finding, so a drifting column that
nothing depends on fails a gate like the most important one. With `weights`,
for example a model's feature importances, a `weighted_drift` table finding
takes over from the column statuses: `drift` when drifted columns hold a
quarter of the weight, `warn` when flagged ones hold a tenth
(`weighted_drift` / `weighted_warn` in `Thresholds`). Schema and duplicate
findings still gate on their own.

```python
import numpy as np
import pandas as pd
from ds_radar import compare

rng = np.random.default_rng(2)
features = ["tenure", "spend", "visits", "age", "region_code"]
ref = pd.DataFrame({c: rng.normal(0, 1, 5_000) for c in features})
cur = pd.DataFrame({c: rng.normal(0, 1, 5_000) for c in features})
cur["region_code"] += 1.0  # moved, but the model hardly uses it

importance = {"tenure": 0.45, "spend": 0.3, "visits": 0.15, "age": 0.08, "region_code": 0.02}
print("worst-of:", compare(ref, cur).status.value)
res = compare(ref, cur, weights=importance, default_weight=0.0)
print("weighted:", res.status.value, "-", res.table_findings[-1].message)
```

Why the defaults are what they are is in [docs/design.md](docs/design.md),
section 9.

## Multivariate drift

The checks above look at one column at a time. A relation between columns can
change while every column keeps its distribution: here two columns stop being
correlated, and `compare` sees nothing. `domain_classifier_test` trains a
classifier on half of the rows to tell the snapshots apart and measures on the
other half how well it does (held-out ROC AUC, 0.5 = indistinguishable, with
an exact Mann-Whitney p-value):

```python
import numpy as np
import pandas as pd
from ds_radar import compare, domain_classifier_test

rng = np.random.default_rng(3)


def snapshot(n, rho):
    x = rng.normal(size=n)
    y = rho * x + np.sqrt(1 - rho**2) * rng.normal(size=n)
    return pd.DataFrame({"x": x, "y": y, "z": rng.normal(size=n)})


ref, cur = snapshot(5_000, 0.6), snapshot(5_000, 0.0)
print(f"compare: {compare(ref, cur).status.value}")
res = domain_classifier_test(ref, cur)
print(f"held-out AUC {res.auc:.3f}, p={res.p_value:.1e}")
for column, drop in sorted(res.importance.items(), key=lambda kv: -kv[1]):
    print(f"  {column}: AUC drops {drop:.3f} when shuffled")

graded = compare(ref, cur, multivariate=True)
print(f"compare(multivariate=True): {graded.status.value}")
print(next(f.message for f in graded.table_findings if f.check == "multivariate"))
```

`compare` reports `ok`; the classifier reaches a held-out AUC of 0.65
(p around 1e-77), and shuffling `x` or `y` costs it 0.15 each because either
one breaks the relation, while `z` costs nothing. By default the classifier
uses the columns `compare` would compare, leaving out timestamps and
identifiers, which separate two batches by construction. It needs
scikit-learn (`pip install "ds-radar[multivariate]"`).

`compare(..., multivariate=True)` runs the same test and grades it as a table
finding on the held-out AUC (`auc_warn` 0.55, `auc_drift` 0.60, gated by the
p-value like every other check). The example comparison becomes `drift`, with
the finding "classifier AUC 0.652, p<0.001; separated most by 'x', 'y'". On
the command line the check is `--multivariate`. Derivation, model choice,
measured power and how the AUC levels were chosen are in
[docs/design.md](docs/design.md), section 10.

## Compare with the previous run

A pipeline that checks every batch against the same reference sees accepted,
known problems on every run. `diff_reports` compares a JSON report with the
previous run's and labels each finding `new`, `worse`, `unchanged`, `better`
or `resolved`, so a gate can fail on what changed:

```python
import numpy as np
import pandas as pd
from ds_radar import Change, compare, diff_reports
from ds_radar.report import to_dict

rng = np.random.default_rng(2)


def batch(n, spend_scale=1.0):
    return pd.DataFrame(
        {
            "age": rng.normal(40, 10, n),
            "spend": rng.lognormal(3, 1, n) * spend_scale,
            "plan": rng.choice(["free", "pro"], n, p=[0.8, 0.2]),
        }
    )


ref = batch(5_000)
monday = batch(5_000).drop(columns="plan")  # known: plan was dropped upstream
tuesday = batch(5_000, spend_scale=100.0).drop(columns="plan")  # new: spend in cents

previous = to_dict(compare(ref, monday))  # in a pipeline: read_report("monday.json")
diff = diff_reports(previous, to_dict(compare(ref, tuesday)))
for c in diff.changes:
    print(f"{c.change.value:<10} {c.column:<6} {c.check:<15} {c.message}")
print("fail on:", diff.regression_status().value)
assert {c.column for c in diff.of(Change.NEW)} == {"spend"}
```

Findings are matched by column and check, from the stored JSON alone, so the
previous snapshot is not needed. On the command line this is `--previous`
(below). Design notes are in [docs/design.md](docs/design.md), section 11.

## Compare period by period

When the current table spans days or months (a backfill, a month of appended
batches), `compare_periods` slices it by a timestamp column and compares each
period with the same reference. It answers *since when* a column has been
off, and whether it still is:

```python
import numpy as np
import pandas as pd
from ds_radar import Status, compare_periods
from ds_radar.render_periods import periods_to_text

rng = np.random.default_rng(3)


def orders(n, start, days, price_scale=1.0):
    return pd.DataFrame(
        {
            "created_at": pd.Timestamp(start) + pd.to_timedelta(rng.uniform(0, days, n), "D"),
            "price": rng.lognormal(3, 0.5, n) * price_scale,
            "channel": rng.choice(["web", "app"], n, p=[0.6, 0.4]),
        }
    )


ref = orders(5_000, "2026-10-01", 31)
cur = pd.concat(
    [
        orders(1_800, "2026-11-01", 6),
        orders(1_200, "2026-11-07", 4, price_scale=1.4),  # prices up 40% from the 7th
    ]
)
res = compare_periods(ref, cur, time_column="created_at", freq="D")
print(periods_to_text(res))
assert res.onset("price", Status.DRIFT).label == "2026-11-07"

# each day against the day before: the jump is flagged once, then the new level is normal
steps = compare_periods(ref, cur, time_column="created_at", freq="D", against="previous")
assert [s.value for s in steps.column_statuses("price")] == ["ok"] * 6 + ["drift"] + ["ok"] * 3
```

```text
status: DRIFT (worst period); latest period 2026-11-10: DRIFT
rows: 5000 reference, 3000 current in 10 periods of 'D' by 'created_at', 10 compared

       2026-11-01 .. 2026-11-10
price  ......DDDD  drift in the latest period, flagged since 2026-11-07
```

Every period between the first and last timestamp is listed, so a day without
data shows up as a period with no rows; periods with fewer than `min_rows`
rows (100 by default) are listed but not compared. Other keyword arguments go
to `compare`. `res.statuses()` and `res.values("psi")` give column-by-period
tables. With `against="previous"` each period is compared with the previous
compared one (the first with the reference), for data with a trend where only
a sudden change should be flagged. With `against="season", season=7` each day
is compared with the same weekday a week earlier (the first week with the
reference), so a weekly pattern sliced by day is not flagged; a lasting change
is flagged for one season. On the command line this is
`--by-period created_at --freq D`, with `--against previous` or
`--against season --season 7` for the other modes (below). Each period is graded at the same `alpha`, so the more periods, the
more likely one of them is flagged by chance; docs/design.md, section 12, has
measured rates and when to lower `alpha`.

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

To fail only on what changed since the last run, keep the JSON report and pass
it back with `--previous`:

```bash
ds-radar train.csv today.csv --previous radar.json --fail-on-new -o radar.json
```

The text, Markdown and HTML reports then start with the findings that are new,
worse, better or resolved since that report, and `--fail-on-new` applies
`--fail-on` to the new and worsened findings only, so a known problem stops
the pipeline once instead of on every run. The previous report is read before
the new one is written, so both options can name the same file. If the file
does not exist yet (the first run), there is nothing to compare with: the
command says so on stderr and gates on every finding.

To see when a change started in a table that spans several periods:

```bash
ds-radar train.csv backfill.csv --by-period created_at --freq W -o weekly.md
```

Each week of `backfill.csv` is compared with `train.csv`; `--fail-on` applies
to the worst week and `--min-rows` sets the smallest week that is compared.
The time column is parsed as timestamps in the current file and need not be in
the reference. With `-o weekly.html` the report is a column-by-week grid in
which each cell links to that week's findings. `--against previous` compares
each week with the week before instead, and `--against season --season 52`
with the week 52 weeks earlier (with `--freq M --season 12`, the same month a
year earlier). `--previous` does not combine with
`--by-period`.

The JSON report keeps every statistic but not, by default, the bins behind
them. `--bin-counts` (`to_json(..., bins=True)` from Python) adds each compared
column's bin edges or categories with the reference and current counts, so a
stored report can be re-drawn or its PSI checked later without the snapshots:

```python
import json

import numpy as np
import pandas as pd

from ds_radar import compare
from ds_radar.metrics import psi_from_counts
from ds_radar.report import bins_from_dict, to_json

rng = np.random.default_rng(0)
ref = pd.DataFrame({"spend": rng.lognormal(3, 1, 5_000)})
cur = pd.DataFrame({"spend": rng.lognormal(3.2, 1, 5_000)})
stored = json.loads(to_json(compare(ref, cur), bins=True))  # e.g. read back from disk

col = stored["columns"][0]
bins = bins_from_dict(col)
print(bins.labels[:3], bins.reference[:3], bins.current[:3])
assert psi_from_counts(bins.reference, bins.current) == col["drift"]["psi"]["statistic"]
```

The counts are not capped like the category lists, so a categorical column
with many values makes the report correspondingly larger.

A stored report can also be rendered again, in any format. With the bin
counts the HTML page is the same as the one drawn from the snapshots;
without them it has no charts:

```bash
ds-radar ref.csv cur.csv --bin-counts -o report.json   # in the pipeline
ds-radar --from-report report.json -o report.html      # later, without the data
```

`--previous` and `--fail-on` work with `--from-report` as with snapshots.
A report by period is read back the same way, and its HTML grid re-drawn:

```bash
ds-radar train.csv backfill.csv --by-period created_at --freq W --bin-counts -o weekly.json
ds-radar --from-report weekly.json -o weekly.html
```

From Python, `ds_radar.report.comparison_from_dict` reads the parsed report
back into a `Comparison`, and `periods_from_dict` a report by period into a
`PeriodComparison`, for any of the renderers.

Settings that belong to a pipeline go in a JSON file passed with `--config`:

```json
{
  "thresholds": {"alpha": 0.001},
  "columns": {
    "age": {"psi_warn": 0.2, "psi_drift": 0.5, "weight": 3},
    "zip_code": {"kind": "categorical"},
    "latency_ms": {"range_trim": 2},
    "comment": {"ignore": true}
  },
  "keys": ["order_id"],
  "dates": ["created_at"],
  "multivariate": true
}
```

A `weight` on any column, or a top-level `default_weight`, grades by column
weight (see [Compare two snapshots](#compare-two-snapshots)). On the command
line, `--weights importance.json` takes a JSON object of column weights, such
as a model's feature importances, and `--default-weight 0` lets only those
columns count:

```bash
ds-radar train.csv today.csv --weights importance.json --default-weight 0
```

The range check compares current values with the reference minimum and
maximum, so one stray extreme in the reference (a request that hung, a test
row with `1e9`) hides everything up to it. `range_trim: k`, in `thresholds`
or for one column, takes the range from the `(k + 1)`-th smallest to the
`(k + 1)`-th largest reference value instead; its p-value stays exact
(docs/design.md, section 8).

Ignored columns, from the file or `--ignore`, are not read at all, so a wide
free-text column costs neither parsing time (for Parquet) nor memory. Their
names are still checked against the file headers, so a typo is an error.

Command-line `--ignore`, `--dates`, `--categorical`, `--numeric` and
`--weights` add to the file; `--keys`, `--alpha` and `--default-weight`
replace it. With weights, `--fail-on-new` also gates on the table findings
only, so a new drift on a column without weight is listed but does not fail. From Python, the same reports come
from `ds_radar.render.to_text` / `to_markdown` / `to_html` and
`ds_radar.report.to_json`; for a comparison by period, from
`ds_radar.render_periods.periods_to_text` / `periods_to_markdown` /
`periods_to_html` and `ds_radar.report.periods_to_json`.

## License

MIT
