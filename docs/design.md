# Design notes

Why `ds-radar` computes things the way it does, what else was considered, and
where the methods stop working. Sections follow the modules.

## 1. Conventions

- **Reference and current.** Every comparison has a *reference* snapshot (the
  data a model was trained on, or last known-good extract) and a *current* one.
  The reference defines the bins; the current sample is measured against it.
- **Missing values** are dropped before any drift metric. A column that went
  from 1% to 30% missing has drifted, but that is a data-quality finding with
  its own check (stage 2), and mixing it into PSI would make the two
  impossible to tell apart in a report.
- **Column kind.** Integer and float columns are numeric; booleans, strings,
  pandas categoricals and anything else are categorical
  (`binning.infer_kind`). The kind is read from the reference and can be
  overridden, e.g. to treat a small-integer code column as categorical.

## 2. Binning (`binning.py`)

PSI, JS distance and the chi-square test all compare two count vectors over
the same bins, so binning is done once, in one place.

### Numeric columns: reference quantiles

Interior edges are the `1/B, ..., (B-1)/B` quantiles of the reference (default
`B = 10`), and bins are right-closed with open outer bins:
`(-inf, e1], (e1, e2], ..., (e_{B-1}, inf)`. Values outside the reference range
land in the outer bins instead of being dropped.

Why reference quantiles:

- Each bin holds about `1/B` of the reference, so no bin starts nearly empty
  and every bin carries information. Equal-width bins put most of a skewed
  column (prices, counts, durations) into one or two bins and let a single
  outlier set the range.
- Bins depend on the reference only, so repeated comparisons against the same
  reference use the same bins and their PSI values are comparable over time.
  Quantiles of the pooled sample would move with every new current snapshot.

**Ties.** Quantiles use the inverted-CDF definition (`numpy.quantile(...,
method="inverted_cdf")`), so every edge is an observed reference value, and
duplicate edges are removed. A 0/1 column then gets the bins `(-inf, 0]`,
`(0, 1]`, `(1, inf)` - one per value plus an empty tail - rather than nine
interpolated edges between 0 and 1 and many empty bins. Interpolated quantiles
would also put edges at values that never occur, which makes bin labels in a
report hard to read.

### Categorical columns

One bin per category observed in either snapshot. Categories that appear only
in the current snapshot are kept as bins with a reference count of 0; they are
often the most important finding (a new country code, a new error status).

## 3. Population stability index (`metrics.psi`)

With reference proportions `e_i` and current proportions `a_i`:

```
PSI = sum_i (a_i - e_i) * ln(a_i / e_i)
```

**PSI is the symmetric (Jeffreys) KL divergence of the binned distributions.**
Splitting the sum,

```
sum_i (a_i - e_i) ln(a_i / e_i) = sum_i a_i ln(a_i / e_i) + sum_i e_i ln(e_i / a_i)
                                = KL(a || e) + KL(e || a)
```

which explains its properties: it is non-negative, zero only for identical
proportions, and symmetric in the two snapshots.

**A check with a closed form.** For `N(0, 1)` against `N(mu, 1)`,
`KL = mu^2 / 2` in each direction, so the continuous PSI is `mu^2`. Binning is
a deterministic map of the data, so by the data-processing inequality the
binned PSI can only be smaller. The test suite checks that PSI with 20 quantile
bins on large samples lands just below `mu^2` (`test_psi_of_normal_mean_shift_is_close_to_jeffreys_divergence`).

**Empty bins.** `ln(a_i / e_i)` is infinite when a bin is empty in one
snapshot. Options considered:

| Option | Problem |
| --- | --- |
| Drop empty bins | Hides exactly the case that matters: mass appearing where there was none. |
| Add a pseudo-count to counts (Laplace) | The effect depends on sample size; small snapshots are smoothed much more. |
| Add `eps` to proportions and renormalise (chosen) | Size-independent; an empty bin still produces a large term. |

With `eps = 1e-4`, a bin that is empty in the reference and holds a share `s`
of the current data contributes about `s * ln(s / eps)`; for `s = 0.05` that is
0.31, over the usual "significant shift" threshold on its own.

**Thresholds.** The common reading (below 0.1 stable, 0.1-0.25 moderate,
above 0.25 significant) comes from credit-scorecard monitoring practice
(Siddiqi, 2006). Yurdakul (2018) derives the sampling distribution of PSI and
shows it depends on the number of bins and both sample sizes, so a fixed
threshold is a rule of thumb, not a test. `ds-radar` therefore reports PSI
together with a test statistic and lets thresholds be configured.

## 4. Jensen-Shannon distance (`metrics.js_distance`)

```
JSD(p, q) = 1/2 KL(p || m) + 1/2 KL(q || m),   m = (p + q) / 2
JS distance = sqrt(JSD)
```

With base-2 logarithms the divergence lies in `[0, 1]` (Lin, 1991), with 1 for
disjoint supports. Its square root is a true metric (Endres & Schindelin,
2003), which makes values easier to compare across columns than PSI: the
scale is fixed and the triangle inequality holds. Because `m_i > 0` wherever
`p_i > 0` or `q_i > 0`, empty bins need no smoothing.

It is computed directly rather than through
`scipy.spatial.distance.jensenshannon` so that zero bins are skipped explicitly
and the result is clipped to `[0, 1]` against rounding; the tests check that
both agree.

## 5. Kolmogorov-Smirnov test (`metrics.ks_test`)

`D = sup_x |F_ref(x) - F_cur(x)|` on the raw values, via
`scipy.stats.ks_2samp`. It needs no bins, which makes it a useful cross-check
on PSI: if PSI is high but `D` is small, the binning may be the cause.

**Closed-form check.** For `N(0, 1)` against `N(mu, 1)`, the gap
`Phi(x) - Phi(x - mu)` is maximised where both densities are equal, at
`x = mu / 2`, giving `D = 2 Phi(mu / 2) - 1` (0.383 for `mu = 1`). The test
suite checks the sample statistic against this value.

**p-values on large tables.** Under the null, `D` shrinks like
`sqrt((n + m) / (n m))`. With a million rows in each snapshot a `D` of 0.002
is already significant at the 5% level, although no one would act on it. The
p-value is reported, but grading (stage 3) uses the statistic.

**Ties.** The KS null distribution assumes continuous data. With heavy ties
(integer counts, rounded prices) the reported p-value is conservative.

**Exact p-values.** `ks_2samp` computes the exact p-value for samples up to
10,000 rows. For two samples of equal size that are nearly identical (a
period against the previous one, `D` of a few rows' worth) the exact
computation can fail; SciPy then uses the asymptotic p-value, which is close
to 1 there, and emits a `RuntimeWarning`. `ks_test` keeps the fallback and
silences that one warning, which said nothing a user could act on and
showed up in about one in a hundred daily comparisons of integer columns.

**Large samples.** Above 10,000 values in either sample `ks_test` no longer
calls `ks_2samp`. SciPy sorts both samples and then ranks the pooled sample,
a third sort, although `compare` already passes sorted columns (section 13).
Both empirical CDFs are step functions that change only at sample values,
so `D` is reached at one of them. A stable sort of the concatenated sorted
samples is a single merge (Timsort detects the two runs), a running count of
the positions taken from the reference gives `n F_ref` and `m F_cur` at each
pooled value, and only the last position of a run of equal values is kept,
so ties are counted once. The p-value is the one `ks_2samp` uses at that
size: the one-sample Kolmogorov distribution at the effective size
`round(n m / (n + m))`, `kstwo.sf(D, round(n m / (n + m)))` (Hodges, 1958,
on the two-sample approximation; Simard & L'Ecuyer, 2011, on computing the
distribution). The statistic is
the exact fraction where SciPy's carries round-off from `linspace`
(0.04826 instead of 0.048260000000000025), so reports can differ in the last
digit; the tests compare both to 1e-12 with ties, unequal sizes, infinite
values and unsorted input. Up to 10,000 values `ks_2samp` and its exact
p-value are kept: there the sort is cheap.

## 6. Chi-square test of homogeneity (`metrics.chi_square_test`)

The two snapshots are the rows of a `2 x k` table of bin counts, and
`scipy.stats.chi2_contingency` tests whether both rows share one distribution
(`k - 1` degrees of freedom). It applies to categorical columns and to the
quantile bins of numeric ones.

**Sparse bins.** The chi-square approximation is poor when expected counts are
small; the usual guideline is an expected count of at least 5 in each cell
(Cochran, 1954). Bins below that are merged into a single pooled bin rather
than dropped, so rare categories still contribute their observations. A single
sparse bin is left alone (there is nothing to merge it with). If fewer than
two bins remain, the samples cannot be distinguished and the result is
statistic 0, p-value 1.

**No continuity correction.** Yates' correction is defined for `2 x 2` tables
and is known to be conservative; applying it only when `k = 2` would make
results jump between columns with two and three categories.

**Effect size.** Cramer's V, `sqrt(chi2 / (n * (min(r, c) - 1)))`, reduces to
`sqrt(chi2 / n)` for two rows. It is 0 for identical proportions and 1 when no
bin is shared, independent of sample size - the same reason as for KS: on big
tables the p-value alone saturates.

## 7. Schema diff (`schema.py`)

Columns are matched by name, compared as strings, because a snapshot that went
through CSV has string headers even if it was written from a frame with integer
column labels. Column order is ignored: reordering columns is not a change a
downstream consumer that selects by name would notice. Duplicate names are
rejected rather than silently matched to the first occurrence.

A dtype change records whether the column also changed *kind* (numeric vs
categorical). The distinction matters because the common case of an integer
column becoming `float64` only means missing values appeared - the missing-rate
check reports that - while `int64 -> object` usually means a parsing or upstream
format change and the column can no longer be compared with numeric metrics.

## 8. Data-quality changes (`quality.py`)

### Missing-value rate

Reported as both rates and the absolute change in percentage points; a
relative change ("missing rate up 10x") is misleading when the reference rate
is 0.1%. Significance comes from Fisher's exact test on the 2 x 2 table of
(missing, present) counts. A chi-square test was the alternative, but the
common case of a column with no missing values in the reference gives an empty
cell with zero expected count, where the approximation is invalid; Fisher's
test has no such restriction and is cheap at these table sizes.

### Cardinality

The headline number is `new_share`: the fraction of current rows whose value
was never seen in the reference. A model with a fixed vocabulary, target
encoder or one-hot encoder maps all of these rows to an "unknown" bucket, so
this is closer to the actual impact than the count of new categories - one new
category holding 20% of rows is worse than fifty that hold 0.1% between them.

### Values outside the reference range

For a numeric column, `range_change` counts the current values strictly below
the reference minimum or above its maximum and reports their share. It is the
numeric counterpart of `new_share`: a value no training row came close to is
extrapolation for most models, and tree models clamp it to the nearest leaf
without any warning.

It exists because the drift metrics miss the most common way a numeric
column breaks. A unit error, a missing scaling step or a sentinel such as
`-999` in a few percent of rows moves those rows far away, but PSI and KS only
see how much probability mass moved, and a few percent of it is not much
(section 11, bundled example: 10% of incomes in thousands gives PSI 0.07 and
KS 0.11). The range check sees exactly those rows.

**Test.** Under no change the `n` reference and `m` current values are
exchangeable, so the reference values occupy a uniformly random `n`-subset of
the `N = n + m` ranks of the pooled sample. A current value is outside the
reference range when its rank is below the lowest or above the highest
reference rank. Let `K` be the number of such values. If `K = j`, the
reference ranks span a block of `N - j` consecutive ranks with reference
values at both ends; the block can start at `j + 1` positions and the other
`n - 2` reference ranks fill `N - j - 2` interior places, so

```
P(K = j) = (j + 1) C(N - j - 2, n - 2) / C(N, n)
```

Summing the tail with the hockey-stick identity `sum_{j >= k} C(N - 2 - j, n - 2)
= C(N - 1 - k, n - 1)` gives the closed form used for the p-value:

```
P(K >= k) = [(k + 1) C(N - 1 - k, n - 1) + C(N - 1 - k, n)] / C(N, n)
```

evaluated in log space with `gammaln`. Its mean is `2m / (n + 1)`, the
classical result that a new draw falls outside the range of `n` earlier ones
with probability `2 / (n + 1)` (Wilks, 1941; the count of such exceedances is
studied in Gumbel & von Schelling, 1950). The test assumes nothing about the
distribution. Ties can only keep values inside the range, so on discrete
columns it is conservative. The test suite checks the formula against
enumeration of every rank set for small `n` and `m`, and its level on samples
from one distribution.

**Alternatives considered.** Fisher's exact test against a reference count of
zero, as for new categories, treats the range as fixed, but it comes from the
reference sample itself. Under no change it rejects about twice as often as
its level: at `alpha = 0.01` it flags 1.7-2.0% of comparisons for `n = m`
between 100 and 100,000 (computed from the exact distribution of `K` above). A range widened by a margin (the reference range plus
10% of its width) would need a margin per column and still says nothing about
significance. Quantile bands (share below the reference 0.1% quantile) are
more robust to a single outlier in the reference, but a sentinel or unit error
lands beyond any band, and the plain range is easier to explain in a report.

**Trimmed range.** One extreme value in the reference widens the range for
good: a reference with a stray `1e9` cannot flag anything below it.
`range_trim = t` (a `Thresholds` field, so it can be set per column) takes
the bounds from the `r`-th smallest and `r`-th largest reference values,
`r = t + 1`, so that `t` stray values at either end are passed over. Unlike
a quantile band, this keeps an exact distribution-free test. With the
reference holding a random `n`-subset of the `N` pooled ranks, `K = j`
means `a` current values below the `r`-th reference rank and `j - a` above
the `r`-th from the top; the two ends are arranged in `C(a + r - 1, r - 1)`
and `C(j - a + r - 1, r - 1)` ways and the `n - 2r` other reference values
fill `N - 2r - j` middle places. Summing over `a` with the negative-binomial
identity `sum_a C(a + r - 1, r - 1) C(j - a + r - 1, r - 1) = C(j + 2r - 1, 2r - 1)`
gives

```
P(K = j) = C(j + 2r - 1, 2r - 1) C(N - 2r - j, n - 2r) / C(N, n)
```

which is the law of the number of current values ranked before the `2r`-th
reference value. So `K >= k` exactly when the first `k + 2r - 1` pooled
ranks hold at most `2r - 1` reference values, and the p-value is a
hypergeometric tail, a sum of `2r` terms evaluated in log space:

```
P(K >= k) = sum_{i=0}^{2r-1} C(n, i) C(m, k + 2r - 1 - i) / C(N, k + 2r - 1)
```

For `t = 0` it equals the closed form above (tested, as is the law against
enumeration of every rank set for small `n`, `m` and `t`). Its mean is
`2m r / (n + 1)`: each trimmed value makes room for about `2m / (n + 1)`
more current values by chance, so the test needs correspondingly more of
them before it calls a share significant. The trim is lowered to
`(n - 1) // 2` for a reference of `n` values, where the two bounds meet.
The report keeps the reference extremes and adds the trim and the bounds
used (`trim`, `lower`, `upper` in the JSON).

The default stays `t = 0`. A trim is a statement about the reference (it
is known to hold a few bad rows), and with it a current snapshot can have a
few values beyond the reference extremes without being flagged, which the
plain range would have caught.

### Constant columns

A column that varied in the reference and holds one value now is reported on
its own (`became_constant`), even though PSI would also flag it. The two have
different causes: drift is usually the population changing, while a column
that collapsed to one value is almost always a pipeline fault - a default
filled in upstream, a join that stopped matching, a feature computed from a
stale constant - and the report should say so directly. The share of the most
frequent value is reported as well, because "99.5% zeros" is the same fault
with a few stragglers and would not trip an exact `n_unique == 1` test. A
column with no non-missing values counts as constant; the missing-rate check
reports why.

Distinct values are counted among the values a snapshot holds, not the
categories a `category` dtype declares (`Series.value_counts` lists unused
categories with a count of zero, which once hid a collapsed column). For a
numeric column the count and the most frequent value come from a sorted copy
(section 13); when several values tie for most frequent, the smallest is
reported, and for other columns the first to appear.

### Duplicate rows

A duplicate is a row equal to an earlier row of the same snapshot
(`DataFrame.duplicated(keep="first")`), so `k` identical rows count as `k - 1`
duplicates: that is the number of rows a deduplication would remove. Missing
values compare equal, which is what a double-loaded batch with empty fields
looks like.

By default the comparison uses the columns both snapshots share. Using all
columns of each frame would make a newly added column (a load timestamp, say)
turn every duplicate into a unique row and hide the problem. Passing key
columns as `subset` catches duplicate keys whose other fields differ, which is
often the more serious fault (two versions of the same order).

The rate change is tested with Fisher's exact test for the same reason as the
missing rate: the reference usually has zero duplicates.

A column holding a distinct, non-missing value in every row makes every row
distinct, so `compare` passes the columns its column reports found unique
(`unique_reference`, `unique_current`) and a snapshot with such a column
among the compared ones is not hashed at all (section 13).

## 9. Grading (`compare.py`)

`compare` turns every check into a `Finding` graded `ok`, `warn` or `drift`.
A column's status is its worst finding; the comparison's status is the worst of
the table findings (schema, duplicates) and all columns. Worst-of keeps the
rule easy to state in a CI gate ("fail on any drift") at the cost of not
weighting columns by importance; per-column overrides cover single columns,
and weighted grading (below) replaces the rule when the columns are a model's
features with known importances.

### Effect size, gated by significance

Each size-type check has a warn and a drift threshold on an effect size (PSI,
KS statistic, change in a rate), and is only graded above `ok` if its test is
significant at `alpha` (default 0.01):

| Check | Graded value | Gate |
| --- | --- | --- |
| `psi` | PSI | chi-square test on the same bins |
| `ks` | KS statistic `D` | KS p-value |
| `missing` | increase in missing rate | Fisher exact test |
| `new_categories` | share of current rows in unseen categories | Fisher exact test |
| `out_of_range` | share of current values outside the reference range | exact rank test (section 8) |
| `duplicates` | increase in duplicate-row rate | Fisher exact test |

Neither half works alone. A p-value on a million-row table flags changes no
one would act on (section 5). A fixed PSI threshold fires on noise in small
snapshots: under no drift, `n m / (n + m) * PSI` is asymptotically
`chi2(B - 1)` (Yurdakul, 2018; locally PSI is the Pearson statistic of the
`2 x B` table divided by `n m / (n + m)`), so

```
E[PSI | no drift] ~ (B - 1) * (1/n + 1/m)
```

With `B = 10` bins that is 0.18 for 100 rows in each snapshot, 0.018 for
1,000 and 0.0018 for 10,000. At 100 rows the *expected* PSI of two samples from
the same population is above the 0.1 warn level. Measured on 200 pairs of
identical 100-row snapshots, ungated PSI and KS flagged 181 of them; gated, 4
(two tests at `alpha = 0.01` each, so about 2% is the expected rate).

The chi-square test gates PSI because it runs on exactly the same bins and is
the test PSI's own null distribution comes from. Its sparse-bin pooling has
one side effect worth knowing: a column where every value is distinct pools
into a single bin and gets p = 1, so a high PSI on such a column is never
graded. Identifier columns are skipped anyway (below).

**Alternatives considered.** A Bonferroni or Holm correction across columns
would hold the table-wide false-alarm rate fixed as columns are added, but it
makes a column's verdict depend on how many other columns the table has, which
is hard to explain in a report; `alpha` can be lowered instead. Gating on a
bootstrap confidence interval for PSI is more exact for small samples but costs
hundreds of rebinnings per column.

### Default thresholds

- **PSI** 0.1 / 0.25, the conventional levels (section 3).
- **KS** 0.125 / 0.2, chosen so both metrics grade a location shift alike. For
  a normal column shifted by `mu` standard deviations, PSI is about `mu^2`
  (section 3) and `D = 2 Phi(mu / 2) - 1` (section 5). PSI = 0.1 and 0.25 give
  `mu` = 0.316 and 0.5, hence `D` = 0.126 and 0.197.
- **Missing rate** +2 / +10 percentage points. Only increases are graded: a
  falling missing rate is usually a fix, and when it comes from a new default
  filled in upstream, PSI on the column catches the changed distribution.
- **Unseen-category share** 1% / 5% of current rows (section 8).
- **Out-of-range share** 1% / 5% of current values, the same levels as unseen
  categories. A column that grows by design (an account age, a cumulative
  count) moves past its reference maximum every batch; give it a per-column
  override or ignore it.
- **Duplicate rate** +0.1 / +1 percentage points. Duplicates are rare in a
  healthy table and each one is a double-counted fact, so these are tight.

### Findings that are not thresholded

- A removed column is `drift`: any consumer that reads it breaks.
- An added column is `warn`: nothing breaks, but someone should know.
- A dtype change is `warn`, or `drift` if the column moved between numeric and
  categorical (section 7); such a column gets no drift metrics, because its
  values in the two snapshots are not comparable.
- A column that became constant is `drift` (section 8).

### Columns whose distribution is not compared

Some columns change between snapshots by construction and would always be
graded `drift`:

- **Datetime, timedelta and period columns.** A `created_at` column in this
  week's batch lies entirely after last week's.
- **Identifier-like strings.** A categorical column where at least 95% of the
  reference values are distinct, and there are at least 50 of them (an order
  ID, a UUID). Every current value is a new category. The minimum count keeps
  short tables with a handful of distinct labels from being caught.

- **Integer keys.** A numeric column whose non-missing reference values are at
  least 50 distinct integers that are either monotone in row order or fill at
  least 90% of the integers between their minimum and maximum (an
  auto-increment `order_id`, sorted or shuffled). The next batch continues
  where the reference stopped, so KS would be 1 and every value would be out of
  range. Float columns with integral values count, because that is how a CSV
  reader stores an integer column with gaps.

These columns still get the missing-value and constant checks - an ID column
that is suddenly empty or constant is a real fault - and their report says why
the rest was skipped. A column whose kind is set explicitly with `kinds` is
never treated as an identifier.

Distinct integers alone would not do for the numeric rule: whole-dollar
amounts over a few hundred rows are often all distinct (with `n` values drawn
from a range of `R`, the expected number of collisions is about `n^2 / 2R`,
under 1 for 300 amounts between 1,000 and 500,000). What separates a key from
such a feature is how it was produced. Keys are assigned in sequence, so a
table is either written in key order or, if it was shuffled, its keys leave
few gaps; a sample of amounts is neither sorted nor dense (300 values spread
over 499,000 integers have density 0.06%). The rule looks only at the
reference, so a current snapshot cannot switch its own checks off by looking
like a key. It can still misfire in two ways: a table exported sorted by an
all-distinct integer feature loses that feature's distribution checks (set its
kind to `numeric` in `kinds`), and a shuffled key with many deleted rows is
neither sorted nor dense (put it in `ignore`).

### Configuration

`overrides` takes either a full `Thresholds` for a column or a dict of the
fields to change from the global thresholds. The dict form is what a config
file produces in the CLI (section 11), and it means a column override does not silently
reset every other threshold to its default. Every column name in `ignore`,
`overrides`, `kinds` and `keys` must exist in at least one snapshot; a typo
raises instead of disabling a check.

Ignored columns are dropped before the schema diff and the duplicate check, so
a per-row load timestamp, present in both snapshots, does not make every
double-loaded row look unique.

### Weighted grading

`compare(..., weights={column: w}, default_weight=1.0)` grades the columns
by weight instead. Each column shared by both snapshots gets its named weight
or `default_weight`; with total weight `W`, two shares are computed:

```
s_drift   = sum of w_i over columns graded drift          / W
s_flagged = sum of w_i over columns graded warn or drift  / W
```

The table finding `weighted_drift` is `drift` when `s_drift >=
weighted_drift` (default 0.25), else `warn` when `s_flagged >=
weighted_warn` (default 0.1), else `ok`; its value is `s_drift`. The
comparison's status is then the worst *table* finding: schema changes,
duplicates and the multivariate check still gate on their own, while a
column gates only through its share of the weight. Column statuses and
findings are computed exactly as before and still reported. When every
weight is zero the finding is `ok` and says so.

Two shares rather than one weighted score, because a single score has to
trade warnings against drift. With a score of 1 per drifted and 0.5 per
warned column, a top feature holding 60% of the weight at `warn` scores 0.3
and becomes `drift`; with warnings left out it scores 0 and the change is
not reported at all. Keeping the levels apart means a warning never adds up
to a drift and a drift on a negligible column is still visible as a warning
once enough weight is flagged.

**What the weights mean.** They are relative; only `w_i / W` enters. The
intended source is a model's feature importances (permutation importance,
mean absolute SHAP), with `default_weight=0` so that columns the model does
not read are reported but do not gate. `weights={}` gives every column the
same weight: the gate then fails when a quarter of the columns drift, the
rule some monitoring tools call dataset drift (there usually at a half).

**Defaults.** 0.25 and 0.1 are a quarter and a tenth of the importance mass.
They are levels, not tests: the column findings are already gated by their
own tests, and `s_drift` is a sum of their verdicts. Their consequences,
from `benchmarks/weighted_grading.py` (20 normal features, importance
`1 / rank`: the top feature holds 27.8%, the top three 51.0%, the bottom ten
18.6%; 200 runs per row):

| Moved | Rows | Weight moved | Worst-of: drift / warn+ | Importance: drift / warn+ | Equal: drift / warn+ |
| --- | ---: | ---: | --- | --- | --- |
| nothing | 200 | 0 | 19.0% / 41.5% | 2.5% / 6.5% | 0.0% / 9.0% |
| nothing | 2,000 | 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| least important, 1 sd | 2,000 | 1.4% | 100% / 100% | 0 / 0 | 0 / 0 |
| five least important, 1 sd | 2,000 | 7.8% | 100% / 100% | 0 / 0 | 100% / 100% |
| most important, 1 sd | 2,000 | 27.8% | 100% / 100% | 100% / 100% | 0 / 0 |
| features 4-8, 1 sd | 2,000 | 24.6% | 100% / 100% | 0 / 100% | 100% / 100% |
| top three, 0.4 sd | 2,000 | 51.0% | 7.5% / 100% | 3.0% / 100% | 0 / 100% |

On small snapshots, where single columns are graded `drift` by chance,
worst-of fails the gate in 19% of runs with nothing changed and weighted
grading in 2.5%: those are the runs in which the false alarm fell on the top
feature, whose 27.8% alone exceeds 0.25. That is the general rule: a column
whose weight is at least `weighted_drift` of the total gates like it does
under worst-of, and a set of columns gates when their weights add up to it.
The "features 4-8" row sits just below the level and only warns, which is
the price of any fixed level. Equal weights miss a drift on the top feature
(one column is 5% of the weight) - they are for tables whose columns matter
alike, not for model features.

**Alternatives considered.** A weighted average of PSI (or of any metric)
across columns mixes statistics that are not on one scale (PSI, KS `D`,
rates of missing values) and lets a large PSI on one column hide behind many
small ones. Weighting inside each check (a lower `psi_drift` for important
columns) is what `overrides` already does, one column at a time; weights
state the same intent once for the whole table. Thresholds on the weighted
count of `drift` findings rather than columns would count a column twice
when PSI and KS agree.

## 10. Multivariate drift (`multivariate.py`)

Every check above looks at one column. Two columns that were correlated and
no longer are, or a plan that used to depend on the device and now does not,
leave every marginal distribution unchanged, and `compare` reports `ok`.
`domain_classifier_test` asks the joint question: can a model tell which
snapshot a row came from?

### The classifier two-sample test

Label reference rows 0 and current rows 1, train a classifier on part of the
rows, and score the rest (Friedman 2003; Lopez-Paz & Oquab 2017). If both
snapshots come from the same distribution, no classifier can do better than
chance on rows it has not seen, so the held-out ROC AUC is 0.5 up to noise.

The held-out split is what gives an exact null without resampling. The model
`f` is a function of the training rows only. Under the null, the held-out
rows are i.i.d. draws from one distribution with labels attached at random,
so the scores `f(x)` of held-out reference and current rows are exchangeable.
The held-out AUC is the Mann-Whitney statistic of those scores scaled to
[0, 1] (Hanley & McNeil 1982):

    AUC = U / (n_0 n_1),   U = sum of current-row ranks - n_1 (n_1 + 1) / 2

with midranks for ties, so a tie counts one half. Under the null `U` has the
Mann-Whitney distribution (Mann & Whitney 1947), mean `n_0 n_1 / 2` and
variance `n_0 n_1 (n_0 + n_1 + 1) / 12` without ties; the p-value is its upper
tail (`scipy.stats.mannwhitneyu`, one-sided, with tie correction). With 500
held-out rows per snapshot the null standard deviation of the AUC is
`sqrt(1001 / (12 * 500 * 500)) = 0.018`, so an AUC of 0.55 is already about
2.7 standard deviations out.

Alternatives considered:

- **Cross-fitting** (out-of-fold scores from K models) uses every row for
  both training and testing and has more power, but scores from different
  models are not exchangeable with each other, so the Mann-Whitney null no
  longer holds. Fixing that needs a permutation test over the whole fit, K
  times B model fits instead of one.
- **A permutation test on the training AUC** has the same cost problem and
  needs the model not to overfit, which a flexible model does.
- **Kernel tests (MMD)** need a distance between rows that mixes numeric
  and categorical columns, with missing values, on comparable scales; the
  choice of that distance decides what the test can see.

Half of the rows go to training by default (`test_size=0.5`). A larger
training share gives a better model and a noisier AUC.

### Model and features

The classifier is scikit-learn's `HistGradientBoostingClassifier` (100
iterations, 15 leaves, balanced class weights), an optional dependency. A
linear model would miss the main use case: two standard normal columns whose
correlation changes keep the same means and variances, and only a product
term `x y` separates them; trees find that interaction without being given
it. Gradient boosting also needs no scaling and handles missing values (a
missing value is a split direction of its own) and categorical codes
natively.

- Numeric columns go in as floats; `+inf` and `-inf` become the largest and
  smallest finite doubles, so they land in the outer bins rather than
  failing the fit.
- Categorical columns are encoded as codes of their 63 most frequent values
  over both snapshots, with every other value pooled into one code and
  missing kept missing. A new category that is frequent gets its own code;
  many rare new ones raise the share of the pooled code. Values are compared
  as strings, so `1` and `"1"` are one category.
- By default the features are the columns `compare` would compare: shared,
  the same kind in both snapshots, and not skipped as timestamps or
  identifiers (section 9). A timestamp or a key separates two batches
  perfectly and would make every comparison drift.
- Each snapshot is subsampled to at most 20,000 rows (`max_rows`) before the
  split. The test takes about 0.1 s at 5,000 rows per snapshot on a two-core
  machine.

### Which columns separate the snapshots

A rejected test says the snapshots differ, not where. `importance` is the
permutation importance (Breiman 2001) on the held-out rows: the mean drop in
AUC when one column is shuffled across held-out rows, over `n_repeats`
shuffles. Shuffling one column of a pair whose relation changed destroys the
relation, so both columns of the pair show a large drop; a column the model
does not use shows a drop near zero, sometimes slightly negative from noise.
Correlated columns that carry the same information share the credit, so a
low importance does not prove a column is unchanged.

### Size and power

`benchmarks/multivariate_power.py`, 500 replications per cell: two standard
normal columns with correlation 0.5 in the reference and `rho_cur` in the
current snapshot, plus one unrelated column. The marginals never change, so
the univariate checks reject at their nominal rate at most. Share of
replications with `p < alpha`:

| rows per snapshot | `rho_cur` | alpha = 0.01 | alpha = 0.05 |
| --- | --- | --- | --- |
| 1,000 | 0.5 (null) | 0.004 | 0.038 |
| 1,000 | 0.4 | 0.024 | 0.092 |
| 1,000 | 0.3 | 0.108 | 0.286 |
| 1,000 | 0.2 | 0.390 | 0.632 |
| 1,000 | 0.0 | 0.960 | 0.986 |
| 5,000 | 0.5 (null) | 0.020 | 0.064 |
| 5,000 | 0.4 | 0.180 | 0.386 |
| 5,000 | 0.3 | 0.948 | 0.982 |
| 5,000 | 0.2 | 1.000 | 1.000 |
| 5,000 | 0.0 | 1.000 | 1.000 |

The null rows are within Monte Carlo error of the nominal level (the standard
error of a 1% rate over 500 replications is 0.45 points, so 2.0% is 2.2 of
them, and the two sample sizes together give 1.2% and 5.1%). Power grows
quickly with the sample: a drop in correlation from 0.5 to 0.3 is found one
time in ten at 1,000 rows and nineteen times in twenty at 5,000.

### Grading in `compare`

`compare(..., multivariate=True)` (`--multivariate`, or `"multivariate": true`
in a config file) runs the test and adds a table finding `multivariate`. It is
opt-in: it needs scikit-learn and costs a model fit plus `n_repeats` scoring
passes per column for the importances, and on a table with univariate drift it
mostly repeats what the column checks already say. On a two-core machine,
`compare` on 10 numeric columns takes 0.05 s without it and 0.5 s with it at
5,000 rows per snapshot, 0.1 s and 1.1 s at 20,000.

It is a table finding, not a column finding. The importances say which
columns the model used, but they are not tests: columns that carry the same
information share the credit, and a broken pair puts the whole change on both
halves. A flagged finding names up to three columns whose shuffling costs at
least 0.005 AUC; the Markdown and HTML reports list all importances.

The graded value is the held-out AUC, gated by the Mann-Whitney p-value at
`alpha` like the other size-type checks (section 9): on 20,000 rows a p-value
alone rejects for relations no one would act on.

**Threshold levels.** For a location shift of `mu` standard deviations in a
normal column the likelihood ratio is monotone in the value, so the best
possible score is the value itself, and its AUC is

    AUC = P(X_cur > X_ref) = P(N(mu, 2) > 0) = Phi(mu / sqrt(2)).

PSI reaches its warn and drift levels at `mu = 0.316` and `0.5` (section 9),
which gives a Bayes-optimal AUC of 0.588 and 0.638. A model trained on half of
a finite sample reaches less, and how much less depends on the sample size.
`benchmarks/multivariate_thresholds.py`, 100 replications per row, one changed
and one unrelated standard normal column (the correlation rows: two columns,
reference correlation 0.5, Bayes AUC by Monte Carlo from the exact likelihood
ratio), default `alpha = 0.01`:

| change | Bayes AUC | rows per snapshot | mean AUC | graded warn or drift | graded drift |
| --- | --- | --- | --- | --- | --- |
| none | 0.500 | 1,000 / 5,000 / 20,000 | 0.501 / 0.499 / 0.500 | 0 / 0 / 0 | 0 / 0 / 0 |
| shift 0.316 (PSI 0.1) | 0.588 | 1,000 | 0.540 | 0.27 | 0.00 |
| | | 5,000 | 0.559 | 0.82 | 0.00 |
| | | 20,000 | 0.578 | 1.00 | 0.00 |
| shift 0.5 (PSI 0.25) | 0.638 | 1,000 | 0.585 | 0.99 | 0.18 |
| | | 5,000 | 0.614 | 1.00 | 0.93 |
| | | 20,000 | 0.631 | 1.00 | 1.00 |
| correlation 0.5 -> 0.3 | 0.563 | 1,000 | 0.523 | 0.06 | 0.00 |
| | | 5,000 | 0.535 | 0.02 | 0.00 |
| | | 20,000 | 0.549 | 0.37 | 0.00 |
| correlation 0.5 -> 0.0 | 0.637 | 1,000 | 0.586 | 0.97 | 0.21 |
| | | 5,000 | 0.611 | 1.00 | 0.88 |
| | | 20,000 | 0.629 | 1.00 | 1.00 |

The defaults, `auc_warn = 0.55` and `auc_drift = 0.60`, sit just below the
AUC the model reaches at 5,000 rows on the shifts PSI grades `warn` and
`drift`, so from about 5,000 rows a change is graded like a univariate shift
of the same Bayes AUC. Smaller tables are graded about one level lower: with
500 training rows per snapshot the model is too noisy to reach the
asymptotic AUC. Setting the levels at the Bayes values (0.59 / 0.64) instead
would grade almost none of these changes at any of the three sizes.

The correlation rows show the effect-size gate at work. A drop from 0.5 to
0.3 has a Bayes AUC of 0.563, a smaller change than a PSI-0.1 shift; the test
detects it at 5,000 rows nineteen times in twenty (power table above), but it
is graded `ok` 98% of the time, with its p-value in the JSON report. A drop
from 0.5 to 0.0 is as separable as the PSI-drift shift (0.637 against 0.638)
and is graded `drift` 88% of the time at 5,000 rows, while every column check
stays `ok`.

**Scope.** The features are the columns `compare` computed drift metrics
for: shared, not ignored, not skipped (section 9) and the same kind in both
snapshots. `kinds` also sets the encoding, so a numeric code column compared
as categorical gets one code per value rather than splits on its numbers.
Per-column overrides do not apply; `auc_warn` and `auc_drift` are global. When
there is no such column, or a snapshot has fewer than 50 rows, the finding is
`ok` with "not run" and the reason, so a report shows that the check was
asked for. The seed defaults to 0, so the same pair of snapshots always gets
the same result and a comparison with the previous report does not flicker.

Alternatives considered: grading on the p-value alone (rejected for the size
reason above); thresholds that depend on the sample size, e.g. the levels
read off the table for the actual row count, which would be more uniform but
would make the meaning of `auc_warn` depend on the data; and one finding per
column from the importances, rejected because importances are not tests.

### Limits

- The test is only as good as the model. A change the model cannot represent
  in 100 shallow trees, or one confined to a few rows, goes unnoticed.
- It sees marginal changes too, so on a table with univariate drift it will
  reject for the same reason; the importances then point at the columns the
  univariate checks already flagged.
- Half of the rows train the model, so its power is that of a test on half
  the data.
- The graded AUC depends on the sample size as well as on the change (the
  table above): the same change is graded lower on a small table.

## 11. Reports and the command line (`report.py`, `render.py`, `cli.py`)

### JSON layout

`report.to_dict` is the machine-readable form: every finding, every metric with
its p-value and sample sizes, the schema diff, the duplicate counts and the
thresholds that were applied, so a stored report can be re-read without
re-running the comparison. It carries a `schema_version`; within a version,
fields may be added but are never renamed or removed, so a consumer that reads
known keys keeps working.

- `NaN` and infinities become `null`. JSON has no NaN, and Python's `json`
  would otherwise write the non-standard token `NaN` that other parsers reject
  (`to_json` uses `allow_nan=False` so this cannot regress silently).
- Lists of new and vanished categories are cut to 50 values; `n_new` and
  `n_vanished` are always the full counts. A free-text column that slipped past
  the identifier heuristic can have one new category per row, and a report
  that is as large as the data is not a report.
- Category values that are not JSON types (a `Decimal`, a tuple) are written
  with `str`; timestamps use ISO 8601.
- Each entry of `table_findings` names the column it is about in `column`
  (`null` for the duplicate-row check), so a schema change can be matched
  across reports without parsing its message. Added after 0.1.0, within
  schema version 1; reports written by 0.1.0 lack the field.
- `multivariate` holds the classifier test (AUC, p-value, split sizes,
  columns, and `importance` as a list of `{column, auc_drop}`, largest first,
  since a list keeps the order and an object need not), or `null` when it was
  not requested or not run. Added after 0.2.0, within schema version 1.
- `grading` is `"weighted"` when the comparison was graded by weight, else
  `"worst"`, and each column carries its `weight` (`null` without weights),
  so a stored weighted report reads back with the same status. Added after
  0.7.0, within schema version 1; reports without the key read as worst-of.
- `bins` holds a compared column's bin counts when the report is written with
  `bins=True` (`--bin-counts`), else `null`. Added after 0.5.0, within schema
  version 1. A numeric column stores its interior `edges` (the last bin is
  open, `(e_k, inf)`, so storing its edge would be redundant) and a
  categorical one its `labels`, each with the `reference` and `current`
  counts. That is exactly what PSI, the chi-square test and the HTML chart
  are computed from, so a stored report can be re-drawn and its numbers
  checked without the snapshots; `report.bins_from_dict` reads an entry back
  into a `BinnedCounts`, and the tests recompute PSI and chi-square from it
  bit for bit.

  The counts are opt-in and uncapped. Opt-in, because a categorical column
  with thousands of values adds thousands of entries to a report that is
  otherwise a few kilobytes per column; uncapped, because a truncated count
  vector would not reproduce the statistics, which is the point of storing
  it. KS needs the raw values and cannot be recomputed from the bins; it is
  stored as before. An edge is an observed reference value, so it is
  infinite only when the reference holds infinities; JSON has no literal for
  them and such edges are written as the strings `"inf"` / `"-inf"`, which
  `float()` reads back (`null` would lose the sign). Category labels go
  through the same conversion as the category lists, so a timestamp category
  comes back as its ISO string, not a `Timestamp`.

### Reading a report back

`report.comparison_from_dict` rebuilds a `Comparison` from a report, and
`--from-report` renders it in any format. Rebuilding the result objects
rather than writing renderers that read the JSON directly keeps one
renderer per format: a page drawn from a stored report cannot drift from one
drawn from the snapshots, and the tests check that the text, Markdown, HTML
and JSON of a report read back with its bin counts are identical to the
original's.

The JSON was written for diffing, not for this, so a few things are rebuilt
or lost:

- *Derived counts.* The range check's row counts are not stored; they are
  the non-missing counts, `n - missing`, which the column entry has.
  `schema.common` is not stored either and becomes the compared columns
  (the renderers do not use it).
- *Truncated category lists.* Only the first 50 new and vanished categories
  are stored. `CardinalityChange` got `n_new` / `n_vanished`, which are the
  list lengths for a fresh comparison and the stored full counts for one
  read back, and the renderers' "and N more" uses them; with the list
  length a report read back with 970 new categories would claim 30 more
  instead of 950.
- *JSON types.* Non-JSON categories come back as their string form, and an
  infinite range bound, written as `null`, as `nan` (a bin edge keeps its
  sign, see above). Values that were `nan` and became `null` come back as
  `nan`, except p-values, where `null` already means "not a test".
- *Not stored at all.* KS needs the raw values and the HTML charts need the
  bins, so a report without `--bin-counts` re-draws without charts.

`--from-report` rejects the options that only shape a comparison
(`--config`, the column options, `--alpha`, `--multivariate`,
`--by-period`) instead of ignoring them: a user who passes `--alpha 0.05`
with a stored report expects the grades to change, and they cannot without
the snapshots. Re-grading a stored report with other thresholds is possible
for PSI and chi-square from the bin counts, but not for KS, so it is left
out rather than offered for some checks only.

A report by period is read back by `report.periods_from_dict`: every period's
comparison goes through `comparison_from_dict`, with the same losses. The
period itself is rebuilt from its `start` and the report's `freq`
(`pd.Period(start, freq)`), not parsed from the label: the start is an ISO
timestamp, written and parsed the same way for every alias, while the label
is pandas' display form (`2026-11-02/2026-11-08`, `2026Q4`), which is kept
for the report and not relied on. The label is then checked against the
rebuilt period, so a report whose frequency was edited, or that a pandas
release would label differently, is rejected instead of being drawn under
labels that no longer match the bounds. The per-column summary of the
report (`columns`: onset, periods flagged) is derived from the periods and
is not read. The tests check that text, Markdown, HTML and JSON are
identical after the round trip with each of the three baselines, and that
gaps, short periods and rows without a timestamp come back as they were.

`--previous` stays a single-comparison option: it is rejected with a stored
report by period, as with `--by-period`, because the diff of
`history.diff_reports` is defined between two comparisons and a period-wise
diff would need to pair periods first (section 12, "Limitations").

### Text and Markdown

All renderers list the columns worst status first and keep the input order within a
status (a stable sort), so the top of the output is what needs attention and
two reports of the same table line up. The text form shows only problems by
default: on a 200-column table the useful output is the five lines that are
not `ok`. The Markdown table has fixed PSI, KS and missing-rate columns and
puts only the other flagged messages (new categories, out-of-range values,
constant column) in the notes; the full list of flagged findings follows per
column.

A weighted comparison adds a Weight column to the Markdown and HTML tables,
holding each column's share of the total weight rather than the raw weight,
since only the share enters the grading; a positive share below 0.1% is
shown as `<0.1%`, not rounded to zero. The text form lists the
`weighted_drift` finding even when it is `ok`: it is what decided the
status, and without it a report reading `status: OK` above a column graded
`drift` would look like a bug.

### HTML

`render.to_html` is the report a person reads after a gate fails. It is one
file with inline CSS and no JavaScript or external resources: CI systems
store it as an artifact and serve it with a strict content-security policy,
mail clients strip scripts, and a page that fetches a charting library from a
CDN breaks offline and leaks that a report was opened. Without scripts,
interaction is limited to `<details>` sections (flagged columns open, `ok`
columns collapsed) and SVG `<title>` tooltips, which is enough for a static
report.

Each compared column gets paired horizontal bars of the reference and current
share of rows per bin. The bins are the ones PSI and the chi-square test were
computed on (`ColumnReport.bins`), so the chart shows exactly what was
measured; `compare` keeps them instead of letting each metric bin the column
again. For numeric columns these are reference-quantile bins, so the reference
bars are close to flat and a shift reads as current bars that lean to one end.
Horizontal bars because category labels are long and bins are ordered top to
bottom. Bars are scaled to the largest share shown, with no logarithmic axis:
the question is "which bins moved", and a log axis would exaggerate tiny bins
that PSI's smoothing already handles.

The outer bins of a numeric chart are open-ended, so the chart shows that
values moved past the reference's extremes but not how far. Each numeric
column therefore also gets a line with the minimum and maximum of both
snapshots: an income column whose current minimum is 12 against a reference
minimum of 12,000 explains itself.

A categorical chart shows at most 15 bins, the categories with the largest
share in either snapshot, in the binning order (reference frequency, then new
categories); the rest are summarised as one line with their combined shares.
Picking by the larger of the two shares keeps a new category that took 5% of
rows on the chart even though its reference share is 0. The exact counts of
every bin are in a collapsed table under the chart, so nothing depends on
reading bar lengths or on colour. Status colours always sit behind the status
word, and the reference/current colours are a blue/orange pair that stays
distinguishable under common colour-vision deficiencies.

### Exit status

| Status | Meaning |
| --- | --- |
| 0 | overall status below `--fail-on` |
| 1 | overall status at or above `--fail-on` |
| 2 | bad arguments, unreadable or unparsable input, invalid config |

With `--fail-on-new`, "overall status" in the table reads "worst status of the
new and worsened findings" (next section).

The default `--fail-on drift` stops a pipeline on findings at the drift level
and lets warnings through. Bad input gets its own code so a CI job can tell
"the data moved" from "the job is misconfigured". The same convention is used
by `backtest-audit`. When the report is written to a file the overall status
is also printed on stderr, so a CI log shows the outcome without opening the
artifact.

### Reading CSV

Parquet stores column types; CSV does not, and pandas infers them from each
file on its own. Two problems follow:

- **Integers with blanks.** An integer column is read as `int64`, unless the
  file has an empty cell in it, in which case the whole column is `float64`.
  If only the current file has a missing value, the schema diff would report
  `int64 -> float64` next to the missing-value finding that already describes
  the change. `readers.align_inferred_dtypes` casts the `int64` side to
  `float64` when the other side holds only whole numbers, and only when both
  inputs are text files. A float column with fractional values against an
  integer one is still reported.
- **Timestamps.** A timestamp column in a CSV is a string column, and since
  nearly every value is distinct it is skipped as identifier-like rather than
  as a datetime column. The result is the same (only the missing and constant
  checks run), but the reason in the report is wrong, so `--dates` parses named
  columns. Automatic date detection was not added: guessing formats per column
  is slow on wide files and silently wrong for strings such as `"2024-1"`
  product codes.

### Configuration file

`--config` takes JSON with global `thresholds`, per-column entries (`kind`,
`ignore`, `weight` and any threshold field) under `columns`, `keys`, `dates`,
`multivariate` and `default_weight`. JSON
rather than TOML or YAML: `tomllib` is only in the standard library from Python
3.11, the package supports 3.10, and a YAML parser would be a dependency for
one file. Unknown keys at any level are errors, for the same reason as unknown
column names in `compare`.

Command-line column options are merged into the file (`--ignore`, `--dates`,
`--categorical`, `--numeric`), so a one-off exclusion does not mean copying the
config. `--keys` and `--alpha` replace the file's value instead: a key is a set
of columns that identifies a row together, and a union of two such sets is a
different key.

Column weights come from a `weight` field in a column entry or from
`--weights FILE`, a JSON object of column name to weight; the file's weights
win for the columns it names. A separate file rather than only the config,
because weights are usually produced by the training job (feature
importances dumped next to the model) while the config is written by hand;
the training job can then rewrite its file without touching the thresholds.
Any weight, a `default_weight` in the file or `--default-weight` switches to
weighted grading, so `--default-weight 1` alone grades on the share of
drifted columns.

### Comparing with the previous run (`history.py`)

A pipeline that compares every batch with the same reference reports a known,
accepted problem (a column that was removed upstream months ago) on every run.
If the gate fails on the overall status, it either fails forever or gets
`--fail-on never`, and then a new problem goes unnoticed. `diff_reports`
compares the current JSON report with the previous run's and labels every
finding that is not `ok` in either: `new` (absent or `ok` before), `worse`
(`warn` to `drift`), `unchanged`, `better` and `resolved`.
`regression_status()` is the worst current status among new and worsened
findings, i.e. what a gate should fail on if each problem should stop the
pipeline once.

Choices:

- **Input is the stored JSON, not two `Comparison` objects.** The previous
  snapshot is usually gone by the next run; its report is the artifact a CI
  job keeps. This is what the stable JSON layout (above) is for, and why the
  diff checks `schema_version` and refuses reports of another version
  instead of guessing.
- **Identity is (column, check).** Within a column every check runs at most
  once. Table-level findings use the column they are about (schema changes)
  or no column (duplicates). The finding's value and message are not part of
  the identity: a PSI that moves from 0.30 to 0.45 is the same problem,
  still at `drift`, and is reported `unchanged`. A comparison that wants to
  track the size of a known problem can read both reports' values.
- **Absent counts as `ok`.** A finding is absent when its column did not
  exist, was not comparable (a check needs data in both snapshots) or was
  skipped. Treating that as `ok` means a column whose checks stop running
  shows up as `resolved` rather than vanishing from the diff, and a new
  column's problems show up as `new`.
- **0.1.0 reports.** Their schema findings do not name the column, so the
  diff identifies them by message. Matching them by parsing the message
  would work for today's wording and break silently when it changes; a
  report pair that mixes versions shows such a finding as resolved plus new
  once, which is visible and harmless.

Alternatives considered: keying findings by message (changes whenever the
value does), and storing a separate state file of acknowledged findings.
The latter would let a user silence one finding explicitly, but adds a
second artifact to keep consistent with the report; the previous report
already says what was known.

On the command line, `--previous FILE` adds the diff to the text, Markdown and
HTML reports and `--fail-on-new` gates on `regression_status()`:

- **The diff comes first.** It goes right after the status line: when a gate
  fails, the question is what is new. Only new, worse, better and resolved
  findings are listed; unchanged ones are counted, since the rest of the
  report lists them anyway.
- **The JSON output does not include the diff.** It stays the comparison
  alone, so today's report is tomorrow's `--previous` with no special case,
  and the diff of any two stored reports can be recomputed with
  `diff_reports`.
- **Read before write.** The previous report is read before the comparison
  runs. A bad file fails fast with exit status 2, and `--previous radar.json
  -o radar.json` keeps one rolling report per pipeline.
- **A missing file is a first run, not an error.** Otherwise every pipeline
  would need a bootstrap step for its first run. A note goes to stderr, the
  report has no diff section, and `--fail-on-new` falls back to the overall
  status, which is the regression status against an empty report. A typo in
  the path can therefore only make the gate stricter, never let a problem
  through. A file that exists but is not a report of this schema version is
  an error.
- **Weighted reports gate on table findings.** When the current report was
  graded by weight, `regression_status()` takes the worst new or worsened
  *table* finding, the same rule as the report's own status (section 9). A
  zero-weight column that starts to drift is listed as new but does not fail
  `--fail-on-new`; enough weight drifting makes `weighted_drift` new or
  worse, and that does.
- **`--fail-on-new` modifies `--fail-on`** rather than being a second
  threshold, so the levels (`warn`, `drift`, `never`) mean the same thing in
  both modes. It requires `--previous`: without it, there is nothing for the
  option to refer to, and silently gating on the overall status would hide
  a broken pipeline definition.

### Bundled example

`examples/` holds two generated extracts of a loan-applications table rather
than a public dataset: tests and CI cannot download data, and with a generator
every change in the current extract is known, so the end-to-end test can
assert the status of every column, not only that the command runs. The
committed CSVs are checked against the generator in the test suite, so they
cannot drift from the code that documents them.

The changes are ones that reach production pipelines: a unit change from one
source, an enrichment call that times out, a new form option, retried
writes. Their sizes were chosen so that each check fires, and building the
example showed where that stops: a unit error in 10% of `annual_income` gives
PSI 0.07 and KS 0.11, below both warn levels, and at 5% the drift metrics do
not see it. The example uses 22% (PSI 0.27, KS 0.22). This is what the range
check (section 8) was added for; it grades the example's 22% of incomes below
October's lowest as drift, and would grade 5% the same way.

## 12. Comparing by period (`periods.py`)

`compare` answers whether a current table differs from the reference. A table
that spans several days or months (a backfill, a month of appended batches)
raises a second question: since when? `compare_periods` slices the current
table by a timestamp column into calendar periods and runs `compare` on each
slice against the whole reference, or, with `against="previous"`, against
the period before it, or, with `against="season"`, against the period one
season earlier.

### Slicing

Periods are pandas `Period`s of a given alias (`D`, `W`, `M`, `Q`, ...), so
they follow the calendar: a month is a month, a week runs Monday to Sunday.
Fixed-width windows from the first timestamp were the alternative; they are
easier to define for "every 36 hours" but produce labels nobody uses
("2026-11-03 07:12 to 2026-11-04 19:12") and shift whenever the first row
changes. Time-zone-aware timestamps are sliced by their local calendar, which
is what "the 1st of December" means to the people who own the data; slicing
UTC instants would move evening rows in New York to the next day.

Every period between the first and the last timestamp is listed, not only the
ones that have rows. A day with no data in a daily pipeline is itself a
finding, and leaving it out of the grid would make the days on each side look
adjacent. Listing every period needs a bound: a single timestamp decades off
(a 1970 default for an unknown date) turns a month of daily data into tens of
thousands of empty periods. Above 1,000 periods the function
raises and names the range, which points at the bad timestamp; a longer period
alias is the other way out.

Rows without a timestamp belong to no period. They are counted in
`missing_time` and shown in the report rather than dropped silently; a share
of rows losing their timestamp is usually its own upstream problem, and the
single-snapshot `compare` would report it on the time column's missing rate.

### Short periods

Periods with fewer than `min_rows` rows (default 100) are listed with their
row count but not compared. The constant-column check is not gated by a test
(section 9) and misfires on a few rows: a column with two common values
"becomes constant" in a slice of three rows, which is graded `drift`. The
gated checks are safe on small slices but have little power there, so a short
period mostly adds a cell that says nothing. 100 rows is about where the
expected PSI of an unchanged column with ten bins, against a 5,000-row
reference, drops below the warn level: `9 * (1/100 + 1/5000) = 0.092`
(section 9).

### Onset

`onset(column)` is the first period from which the column is flagged in every
compared period up to the latest one, passing over periods that were not
compared. It is defined from the latest period backwards because the question
it answers is operational: the problem that is there now, how long has it been
there? A column that was flagged on two days last week and is fine today has
no onset; its flagged periods are still in the grid and in
`PeriodComparison.flagged()`. The first flagged period would be the
alternative definition, but one chance flag early in a long series would then
date every later problem to it.

### False alarms over many periods

Each period is a full comparison graded at `alpha`, so the chance that *some*
period is flagged grows with the number of periods. How fast depends on the
period size, because a check fires only when the effect size reaches its
threshold *and* its test is significant (section 9).
`benchmarks/period_false_alarms.py` draws every period from the reference's
distribution (six columns, a 5,000-row reference, 200 runs per row), so every
flag is a false alarm:

| Periods | Rows per period | `alpha` | Runs with a flagged period | Periods flagged |
| ---: | ---: | --- | ---: | ---: |
| 1 | 200 | 0.01 | 6.0% | 6.0% |
| 7 | 200 | 0.01 | 29.0% | 4.7% |
| 7 | 200 | 0.01 / 7 | 4.0% | 0.6% |
| 30 | 200 | 0.01 | 79.5% | 5.5% |
| 30 | 200 | 0.01 / 30 | 5.0% | 0.2% |
| 1, 7, 30 | 2,000 | 0.01 | 0.0% | 0.0% |

At 2,000 rows per period, noise does not reach the effect thresholds (PSI
0.1, KS 0.125, a 1% out-of-range share), so the tests never get to decide and
the number of periods does not matter. At 200 rows the thresholds are within
reach of noise, the tests are what holds the line, and about 5% of periods
are flagged: each period runs 23 gated checks (missing rate, PSI, KS or new
categories and out-of-range share per column, plus duplicates), each at
`alpha = 0.01`. Over 30 such periods, four runs in five have a flagged day. Dividing
`alpha` by the number of periods (Bonferroni) brings that back to 4-5%.

`compare_periods` does not divide `alpha` itself. A period's grade then means
the same as a standalone comparison of that slice, which is what a reader of
the period table expects, and it does not change when the window is extended
by a day. When the worst period gates a pipeline (`--by-period` with
`--fail-on`) and periods are small, lower `--alpha` by the number of periods,
or use a longer period. `onset` is less exposed than the worst status: only a
chance flag in the latest period produces one, and it is then dated to that
period (or a few before, if they were flagged by chance too).

### Against the previous period

`compare_periods(..., against="previous")` compares each compared period
with the last compared period before it, and the first one with the
reference. The question changes from "how far is this period from the
reference?" to "did this period break from the one before it?". A trend
(prices rising a little every week, a user base slowly ageing) moves later
periods away from any fixed reference until every one of them is flagged,
although nothing happened suddenly. Compared period to period, a drift of a
tenth of a standard deviation a day over twelve days of 400 rows is not
flagged, while the fixed reference flags the later days as `drift`
(`tests/test_periods.py`); a jump is flagged in the period where it happens,
and the periods after it are `ok` once the data settles at the new level.

The baseline is the previous *compared* period. A gap or a period below
`min_rows` is passed over, so a short period never becomes the baseline of
the next one, and every comparison has at least `min_rows` rows on both
sides. The first period is compared with the reference rather than left out:
it then reads like the fixed-reference report for that period, and a table
whose very first batch is already broken is still flagged.

Two consequences follow from the definition and are documented rather than
worked around. The baseline is whatever the previous period was, including a
broken one: after a step, the first period back at the old level is flagged
again, because it differs from the step. And `onset` keeps its definition
(the run of flagged periods ending at the latest one), which here dates a run
of consecutive changes, not a state: a column that jumped once and stayed
there has no onset once the following period is `ok`. Its flagged period is
in the grid and in `flagged()`.

Each comparison now has two small samples instead of one small sample and a
large reference, so noise reaches the effect thresholds more often. The
expected PSI of an unchanged column with ten bins is
`9 * (1/200 + 1/200) = 0.09` for two periods of 200 rows, against `0.047`
with a 5,000-row reference, close to the warn level of 0.1. The tests still
hold their level, but they decide more often, and a period that is unusual by
chance is also the baseline of the next comparison. The benchmark of the
previous subsection, run with `against="previous"`:

| Periods | Rows per period | `alpha` | Runs with a flagged period | Periods flagged |
| ---: | ---: | --- | ---: | ---: |
| 1 | 200 | 0.01 | 6.0% | 6.0% |
| 7 | 200 | 0.01 | 40.5% | 7.4% |
| 7 | 200 | 0.01 / 7 | 8.5% | 1.4% |
| 30 | 200 | 0.01 | 94.5% | 8.8% |
| 30 | 200 | 0.01 / 30 | 5.0% | 0.2% |
| 1, 7, 30 | 2,000 | 0.01 | 0.0% | 0.0% |

With one period both modes are the same comparison. With small periods, the
share of flagged periods is about 1.6 times that against the reference (7.4%
against 4.7% at seven periods, 8.8% against 5.5% at thirty), and dividing
`alpha` by the number of periods brings the chance of a flagged run to 5-9%
instead of 4-5%. At 2,000 rows per period noise stays below the thresholds in
both modes. The advice of the previous subsection applies with more force:
when the worst period gates a pipeline, use periods of a few thousand rows or
lower `--alpha`.

### Against the same period a season earlier

Neither mode handles data with a pattern inside the period sequence: a shop
whose weekend orders are larger and come more often from the app, sliced by
day. Against the reference (a mix of weekdays and weekends) every weekend is
flagged; against the previous period every Saturday is flagged (it differs
from Friday) and every Monday (it differs from Sunday).
`compare_periods(..., against="season", season=7)` compares each day with the
same weekday a week earlier, the comparison a person would make by hand.

The baseline is the latest compared period at the same position in the
season, `i mod season` along the full list of periods, gaps included. When the
day a week earlier was a gap or below `min_rows`, the same weekday two weeks
earlier is used, and so on; when there is none (the first season, or a
weekday that was never compared), the reference. Falling back to the
reference immediately after a gap was the alternative. It is simpler but
replaces a like-for-like comparison with one that is known to misfire on
patterned data for exactly the periods that follow an outage. The previous
mode is the same rule with a season of one period, and the code runs both
through one loop.

`benchmarks/period_weekly_pattern.py` draws a reference of two weeks and a
current table of four weeks, 400 rows a day, with weekend order values half a
standard deviation higher (on the log scale) and the app share doubled from
25% to 50%; nothing else changes. Share of days flagged, 50 runs:

| Against | All days | Weekdays | Weekends | Weeks 2-4 |
| --- | ---: | ---: | ---: | ---: |
| reference | 29.9% | 2.3% | 99.0% | 29.6% |
| previous | 26.6% | 16.9% | 50.7% | 30.0% |
| season (7) | 9.1% | 2.1% | 26.5% | 1.8% |

The first week against the season is the reference comparison (its weekends
are flagged), after which the rate falls to that of noise. With a lasting
step of half a standard deviation on every day from the Wednesday of the
third week:

| Against | Step day flagged | Next 6 days | Days 23-27 |
| --- | ---: | ---: | ---: |
| reference | 88.0% | 97.0% | 98.4% |
| previous | 100.0% | 34.7% | 21.2% |
| season (7) | 100.0% | 100.0% | 2.8% |

Against the season a lasting change is flagged for one full season, the
step day and the six days compared with pre-step days, and then disappears
once both sides of every comparison are past the step. `onset` follows: it is
defined only while the run of flagged days reaches the latest period. The
previous mode flags the step day and then whichever days differ from the day
before for other reasons (the Saturdays and Mondays); the reference mode
flags everything after the step, weekends included.

Without a pattern the seasonal comparison has the false-alarm rate of the
previous mode, because each comparison is again two small samples:
`benchmarks/period_false_alarms.py` with thirty daily periods of 200 rows
flags 8.2% of periods at `alpha = 0.01` (8.8% for the previous mode, 5.5%
against the reference), with a flagged period in 88.5% of runs, and 0.2% of
periods (4.5% of runs) at `alpha / 30`; at 2,000 rows no period is flagged.

The season is a number of periods, not a calendar offset. That is exact for
days in a week and months in a year, and close for weeks in a year (a year
has 52 or 53 ISO weeks, so `season=52` drifts by a week every few years).
Calendar offsets (`"1Y"`) were considered, but they need a rule for periods
with no counterpart (29 February) and would make the phase of a period
depend on the calendar rather than on its position in the list, which is
what the report shows.

### Reports by period

The text report draws one character per period (`.` ok, `w` warn, `D` drift,
a space for a period not compared), one row per flagged column, so a month of
daily periods fits a terminal line and an onset reads as where the row turns.
The HTML report (`periods_to_html`) draws the same grid as a table of small
cells carrying the same letters; the letter, not the colour, says the status,
and `ok` cells are neutral grey so the eye goes to the flagged ones. The
period labels are set vertically so 30 daily columns fit the page width, and
the column names stay in a sticky first column when a longer grid scrolls.

Only flagged columns get a row; the ones that were `ok` in every period are
listed by name under the column table. A grid of thirty unchanged columns
would push the flagged ones down without saying more than that list. Table
findings (schema, duplicates, multivariate) get their own `(table)` row, but
only when one of them was flagged in some period: on clean data it would be a
row of grey cells.

Each cell links to its period's section, which lists that period's flagged
findings, one line per column. Without scripts, a cell cannot open a
collapsed `<details>` element, so the sections are plain and short: an `ok`
period is a single heading line, and the section the link lands on is
highlighted with `:target`. The bins, charts and every finding of every
period are in the JSON report; drawing them for each of 30 periods would make
a page of hundreds of charts, and the single-period HTML report of the period
in question (`compare` on that slice) is the place for them.

### Limitations

- Against the reference, data with a seasonal pattern (weekend traffic,
  month-end batches) is flagged on the periods that differ from the
  reference's mix. Against the previous period, a weekly pattern sliced by
  day is still flagged where the days differ (Friday against Saturday); use
  `against="season"` or slice by week.
- Against the season, the first season is compared with the reference and is
  flagged like it, and a pattern that is not periodic in whole periods
  (month-end batches sliced by day, Easter) is not lined up.
- Against the previous period, a slow change is not flagged, however far it
  goes in total; run the comparison against the reference as well to see
  that.
- The periods are graded independently. A small change that persists across
  many periods is not pooled into stronger evidence; comparing the whole
  window with `compare` does that.
- A reference without the time column is fine (it is left out of every check),
  but the reference is not sliced: it is one snapshot.
- A report by period cannot be compared with the previous run's
  (`--previous`): that diff would first have to pair the periods of two runs
  whose windows overlap only in part.

## 13. Large tables

The roadmap left open whether very large tables need sampling with a
confidence interval or a compiled binning pass. Profiling `compare` first
(`benchmarks/large_tables.py`: an event-like table with three float columns,
a count, two low-cardinality strings, a boolean, a string identifier and a
timestamp) showed that neither binning nor the metrics were the problem. The
time went into hashing the same data again and again:

- every column was hashed by `value_counts` for the constant check, which on
  a column of distinct floats builds a hash table as large as the column
  (0.64 s per 2 million rows, against 0.03 s to sort it);
- a categorical column was hashed up to four times per snapshot (constant
  check, identifier detection, cardinality, bins), about 2 s per pass for a
  string identifier at 2 million rows;
- `DataFrame.duplicated` hashed every column of both snapshots again, about
  half of the total;
- `scipy.stats.ks_2samp` sorted unsorted input with a stable sort.

`compare` now hashes a categorical column once per snapshot and passes the
value counts on (`*_from_counts`), sorts a numeric column once and passes
the sorted copy to the bins, the KS test and the range check (all three are
invariant to row order), takes a numeric column's distinct count and most
frequent value from a sort, and skips the row hash of the duplicate check
when a column is already known to be unique. Every check returns what it did
before except the tie-break for the top value of a numeric column (section 8).

Measured on the benchmark table, one run per size on a 2-core container,
reference and current of `N` rows each:

| rows      | before | after  | speed-up |
|-----------|-------:|-------:|---------:|
| 1 million | 4.9 s  | 1.6 s  | 3.1x     |
| 2 million | 13.1 s | 4.1 s  | 3.2x     |
| 5 million | 39.3 s | 11.0 s | 3.6x     |

At 10 million rows `compare` takes 28 s with a peak resident memory of
4.8 GB, most of it the two tables themselves. Of what remains (profiled at
2 million rows), about a third is the one hash of the string identifier,
needed for its distinct count even though the column is then skipped, a
quarter the KS tests and a tenth the binning itself. A compiled binning pass would therefore save little, and sampling
would change results for a speed-up the current code mostly already has;
neither is planned. A table without any unique column still pays for the
duplicate hash.

A later profile on a faster container (2.6 s at 2 million rows) found two
more passes over numeric columns that gave nothing new:

- `ks_2samp` sorted its already sorted input and ranked the pooled sample
  (0.44 s for the four KS tests); above 10,000 rows the statistic now comes
  from one merge of the two sorted runs (section 5), 0.25 s;
- the constant check sorted each numeric column in its own dtype, and the
  drift checks then sorted a float64 copy. Converting sorted integers to
  float64 keeps them sorted, so `compare` sorts once and converts
  (`quality.sorted_values`); the constant check keeps the original dtype for
  its top value, and reports are byte-for-byte the same.

Same container, two runs per size, the faster run shown:

| rows      | 0.8.0  | KS merge | one sort | speed-up |
|-----------|-------:|---------:|---------:|---------:|
| 1 million | 1.08 s | 0.96 s   | 0.78 s   | 1.4x     |
| 2 million | 2.61 s | 2.36 s   | 1.97 s   | 1.3x     |
| 5 million | 7.43 s | 6.66 s   | 5.80 s   | 1.3x     |

The two hashes of the string identifier (reference and current) are now
43% of the time. Detecting the identifier from a sample and not hashing it
whole was considered and dropped: the full distinct count is what the
constant check reports and what lets the duplicate check skip the row hash
(section 8), and the row hash costs more than the column hash it would
save. Hashing an `object` column through Arrow strings would cut its hash
from 0.40 s to 0.26 s including the conversion, but makes low-cardinality
columns twice as slow and needs `pyarrow`; with pandas 3 and `pyarrow`
installed, the CSV reader already returns Arrow-backed strings, which hash in
0.20 s. The benchmark keeps `object` strings, the pandas 2 default.

### Ignored columns are not read

A column in `ignore` is dropped by `compare` before any check, but the
command-line tool used to read it first, parse it and keep it in memory;
`compare` then copied it again while renaming and dropping columns. Free
text (a log message, a JSON payload, a comment) is the column most often
ignored and usually the largest. Since 0.9.0 the CLI leaves ignored columns
unread: `read_snapshot(skip=...)` passes the other columns to
`pd.read_parquet(columns=...)` or, by position, to `pd.read_csv(usecols=...)`
(positions, because pandas renames a repeated header to `a`, `a.1` and
skipping `a` must keep `a.1`).

The catch was validation. `compare` checks every name in `ignore`, `keys`,
`overrides`, `kinds` and `weights` against the loaded frames, so that a typo
in a config raises instead of silently disabling a check. With the ignored
columns not loaded, a correct `ignore` would have looked like a typo, and a
key or weight on an ignored column would have been reported as unknown
rather than as the conflict it is. The CLI therefore reads both file headers
(`snapshot_columns`: the CSV header row or the Parquet schema, without
rows) and passes them as `compare(header=...)`; names are checked against
the headers, and a header column missing from both frames must be ignored.
The second rule keeps the option from being a way to drop columns without a
trace. Reports are identical to those of a full read (tested on the CLI's
JSON output). The `--by-period` column is read even when it is ignored,
since the periods are cut from it. Without ignored columns the CLI reads
the files as before and never opens the headers separately.

Measured with `benchmarks/ignored_columns.py`: reference and current of
1 million rows each with the benchmark table's columns plus a 160-character
message that is ignored, each comparison in a fresh process, two runs, the
shorter time and the lower peak shown (the runs differed by at most 0.1 s
and 20 MB):

| format  | files  | time, read / unread | peak memory, read / unread |
|---------|-------:|--------------------:|---------------------------:|
| CSV     | 524 MB | 3.6 s / 3.5 s       | 1.12 GB / 0.79 GB          |
| Parquet | 159 MB | 1.6 s / 1.1 s       | 1.30 GB / 0.74 GB          |

Parquet stores columns apart, so an unread column costs nothing. The CSV
parser still has to tokenise every field to find the next one, so the time
barely changes at 1 million rows; the saving is the converted column and its
copies. One run at 2 million rows gave 9.6 s / 6.7 s and 2.0 / 1.4 GB for
CSV and 3.8 s / 2.6 s and 1.9 / 1.4 GB for Parquet.

Reading Parquet one column at a time, so that only one column of each
snapshot is in memory, is the next step and a larger one: the duplicate
check hashes whole rows, and the row hash would have to be built up column
by column.

## 14. Known limitations

- The column checks are univariate. A change in the joint distribution with
  stable marginals (two columns that used to be correlated and no longer are)
  is only found by the opt-in multivariate check (section 10), whose power
  depends on the sample size and on what 100 shallow trees can represent.
- PSI and JS distance depend on the bins; values computed with different
  `n_bins` are not comparable.
- Infinite values in a numeric column fall into the outer bins for PSI, JS and
  chi-square, but are ordinary (extreme) values for KS.
- By default grading takes the worst finding, so one unimportant column can
  fail a whole comparison; use `overrides` or `ignore` for columns that are
  expected to move, or `weights` (section 9). Weighted grading has fixed
  levels: a set of drifted columns just below `weighted_drift` only warns.
- The identifier heuristics miss IDs with repeated values (a customer ID in an
  orders table) and shuffled integer keys with many gaps; both need `ignore`.
  A table sorted by an all-distinct integer feature has that feature taken for
  a key; set its kind with `kinds`.
- Drift metrics measure how much of the distribution moved, not where to.
  The range check covers values that leave the reference range; a unit error
  that keeps values inside it (a share of rows multiplied by 2) is only seen
  once it moves enough mass for PSI or KS.
- The range check uses the reference minimum and maximum, so a single extreme
  value in the reference masks everything up to it, unless `range_trim` is
  set for that column (section 8); the trim has to be chosen by hand.
- The CLI reads both snapshots into memory, all columns except the ignored
  ones (section 13). Tables that do not fit need to be sampled before the
  comparison.

## References

- Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5-32.
- Cochran, W. G. (1954). Some methods for strengthening the common chi-square
  tests. *Biometrics*, 10(4), 417-451.
- Endres, D. M., & Schindelin, J. E. (2003). A new metric for probability
  distributions. *IEEE Transactions on Information Theory*, 49(7), 1858-1860.
- Friedman, J. H. (2003). On multivariate goodness-of-fit and two-sample
  testing. *Proceedings of PHYSTAT2003*, SLAC, Stanford.
- Gumbel, E. J., & von Schelling, H. (1950). The distribution of the number
  of exceedances. *Annals of Mathematical Statistics*, 21(2), 247-262.
- Hanley, J. A., & McNeil, B. J. (1982). The meaning and use of the area
  under a receiver operating characteristic (ROC) curve. *Radiology*, 143(1),
  29-36.
- Hodges, J. L. (1958). The significance probability of the Smirnov
  two-sample test. *Arkiv for Matematik*, 3(5), 469-486.
- Lin, J. (1991). Divergence measures based on the Shannon entropy. *IEEE
  Transactions on Information Theory*, 37(1), 145-151.
- Lopez-Paz, D., & Oquab, M. (2017). Revisiting classifier two-sample tests.
  *International Conference on Learning Representations (ICLR)*.
- Mann, H. B., & Whitney, D. R. (1947). On a test of whether one of two random
  variables is stochastically larger than the other. *Annals of Mathematical
  Statistics*, 18(1), 50-60.
- Simard, R., & L'Ecuyer, P. (2011). Computing the two-sided
  Kolmogorov-Smirnov distribution. *Journal of Statistical Software*, 39(11),
  1-18.
- Siddiqi, N. (2006). *Credit Risk Scorecards: Developing and Implementing
  Intelligent Credit Scoring*. Wiley.
- Wilks, S. S. (1941). Determination of sample sizes for setting tolerance
  limits. *Annals of Mathematical Statistics*, 12(1), 91-96.
- Yurdakul, B. (2018). *Statistical properties of population stability index*.
  Dissertation, Western Michigan University.
