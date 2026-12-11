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

## 9. Known limitations

- All metrics are univariate. A change in the joint distribution with stable
  marginals (two columns that used to be correlated and no longer are) is not
  detected. A domain-classifier check is listed under Ideas in the roadmap.
- PSI and JS distance depend on the bins; values computed with different
  `n_bins` are not comparable.
- Infinite values in a numeric column fall into the outer bins for PSI, JS and
  chi-square, but are ordinary (extreme) values for KS.

## References

- Cochran, W. G. (1954). Some methods for strengthening the common chi-square
  tests. *Biometrics*, 10(4), 417-451.
- Endres, D. M., & Schindelin, J. E. (2003). A new metric for probability
  distributions. *IEEE Transactions on Information Theory*, 49(7), 1858-1860.
- Lin, J. (1991). Divergence measures based on the Shannon entropy. *IEEE
  Transactions on Information Theory*, 37(1), 145-151.
- Siddiqi, N. (2006). *Credit Risk Scorecards: Developing and Implementing
  Intelligent Credit Scoring*. Wiley.
- Yurdakul, B. (2018). *Statistical properties of population stability index*.
  Dissertation, Western Michigan University.
