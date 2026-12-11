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

## License

MIT
