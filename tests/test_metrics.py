import warnings

import numpy as np
import pytest
from scipy import stats

from ds_radar.metrics import (
    chi_square_from_counts,
    chi_square_test,
    js_distance,
    js_distance_from_counts,
    ks_statistic_sorted,
    ks_test,
    pool_sparse_bins,
    psi,
    psi_from_counts,
)


def test_psi_hand_computed() -> None:
    # reference 50/50, current 25/75
    expected = (0.25 - 0.5) * np.log(0.25 / 0.5) + (0.75 - 0.5) * np.log(0.75 / 0.5)
    assert psi_from_counts([50, 50], [25, 75], eps=1e-12) == pytest.approx(expected, rel=1e-9)


def test_psi_identical_is_zero_and_scale_free() -> None:
    assert psi_from_counts([10, 20, 30], [10, 20, 30]) == pytest.approx(0.0, abs=1e-15)
    assert psi_from_counts([10, 20, 30], [100, 200, 300]) == pytest.approx(0.0, abs=1e-15)


def test_psi_is_symmetric() -> None:
    e, a = [5, 40, 10, 0], [20, 20, 1, 9]
    assert psi_from_counts(e, a) == pytest.approx(psi_from_counts(a, e))


def test_psi_empty_reference_bin_is_finite_and_large() -> None:
    value = psi_from_counts([50, 50, 0], [45, 45, 10])
    assert np.isfinite(value)
    assert value > 0.25


@pytest.mark.parametrize(
    ("ref", "cur", "msg"),
    [
        ([1, 2], [1, 2, 3], "length"),
        ([], [], "empty"),
        ([1, -1], [1, 1], "non-negative"),
        ([0, 0], [1, 1], "positive total"),
    ],
)
def test_psi_rejects_bad_counts(ref: list[int], cur: list[int], msg: str) -> None:
    with pytest.raises(ValueError, match=msg):
        psi_from_counts(ref, cur)


def test_psi_rejects_non_positive_eps() -> None:
    with pytest.raises(ValueError, match="eps"):
        psi_from_counts([1, 1], [1, 1], eps=0.0)


def test_psi_of_normal_mean_shift_is_close_to_jeffreys_divergence() -> None:
    # For N(0, 1) vs N(mu, 1) the continuous PSI (Jeffreys divergence) is mu**2.
    # Binning can only lose information, so the binned value is a bit below it.
    rng = np.random.default_rng(0)
    mu = 0.5
    ref = rng.normal(0.0, 1.0, 200_000)
    cur = rng.normal(mu, 1.0, 200_000)
    value = psi(ref, cur, n_bins=20).statistic
    assert 0.9 * mu**2 < value < mu**2 * 1.02


def test_psi_grows_with_the_shift() -> None:
    rng = np.random.default_rng(1)
    ref = rng.normal(size=20_000)
    values = [psi(ref, rng.normal(mu, 1.0, 20_000)).statistic for mu in (0.0, 0.2, 0.5, 1.0)]
    assert values == sorted(values)
    assert values[0] < 0.01


def test_psi_on_categorical_column() -> None:
    ref = ["a"] * 60 + ["b"] * 40
    cur = ["a"] * 40 + ["b"] * 40 + ["c"] * 20
    res = psi(ref, cur)
    assert res.metric == "psi"
    assert res.p_value is None
    assert (res.n_reference, res.n_current) == (100, 100)
    assert res.statistic > 0.25


def test_js_distance_hand_computed() -> None:
    # p = (1, 0), q = (1/2, 1/2): m = (3/4, 1/4), JSD = H(m) - (H(p) + H(q)) / 2
    h_m = -(0.75 * np.log2(0.75) + 0.25 * np.log2(0.25))
    expected = np.sqrt(h_m - 0.5)
    assert js_distance_from_counts([10, 0], [5, 5]) == pytest.approx(expected, rel=1e-12)


def test_js_distance_bounds() -> None:
    assert js_distance_from_counts([3, 7], [30, 70]) == pytest.approx(0.0, abs=1e-12)
    assert js_distance_from_counts([5, 0, 0], [0, 2, 9]) == pytest.approx(1.0)


def test_js_distance_is_symmetric_and_matches_scipy() -> None:
    from scipy.spatial.distance import jensenshannon

    rng = np.random.default_rng(2)
    for _ in range(20):
        e = rng.integers(0, 50, size=8)
        a = rng.integers(0, 50, size=8)
        e[0] += 1
        a[0] += 1
        d = js_distance_from_counts(e, a)
        assert d == pytest.approx(js_distance_from_counts(a, e), abs=1e-12)
        assert d == pytest.approx(jensenshannon(e, a, base=2), abs=1e-12)


def test_js_distance_on_columns() -> None:
    rng = np.random.default_rng(3)
    ref = rng.normal(size=10_000)
    same = js_distance(ref, rng.normal(size=10_000))
    shifted = js_distance(ref, rng.normal(1.0, 1.0, 10_000))
    assert same.metric == "js_distance"
    assert same.statistic < 0.05 < 0.2 < shifted.statistic < 1.0
    assert js_distance(["a", "b"], ["c", "d"]).statistic == pytest.approx(1.0)


def test_ks_statistic_of_normal_shift() -> None:
    # sup_x |Phi(x) - Phi(x - mu)| = 2 * Phi(mu / 2) - 1
    rng = np.random.default_rng(4)
    mu = 1.0
    res = ks_test(rng.normal(size=20_000), rng.normal(mu, 1.0, 20_000))
    assert res.metric == "ks"
    assert res.statistic == pytest.approx(2 * stats.norm.cdf(mu / 2) - 1, abs=0.02)
    assert res.p_value is not None and res.p_value < 1e-10


def test_ks_same_distribution_and_missing_values() -> None:
    rng = np.random.default_rng(5)
    ref = rng.normal(size=2_000)
    cur = np.append(rng.normal(size=2_000), [np.nan] * 50)
    res = ks_test(ref, cur)
    assert res.n_current == 2_000
    assert res.statistic < 0.05
    assert res.p_value is not None and res.p_value > 0.01


def test_ks_does_not_warn_when_the_exact_p_value_fails() -> None:
    # Equal sizes, D = 5 / 400: SciPy's exact p-value fails and it warns
    # before falling back to the asymptotic one.
    x = np.repeat([0.0, 1.0, 2.0, 3.0], 100)
    y = x.copy()
    y[:5] = 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = ks_test(x, y)
    assert res.statistic == pytest.approx(0.0125)
    assert res.p_value == pytest.approx(1.0)


def test_ks_statistic_sorted_counts_ties_once() -> None:
    # F_x(1) = 2/3 against F_y(1) = 1/3; both CDFs reach 1 at 2
    x = np.array([1.0, 1.0, 2.0])
    y = np.array([1.0, 2.0, 2.0])
    assert ks_statistic_sorted(x, y) == pytest.approx(1 / 3)
    assert ks_statistic_sorted(x, x) == 0.0
    assert ks_statistic_sorted(np.array([0.0]), np.array([1.0])) == 1.0


def _large_pairs() -> list[tuple[str, np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(12)
    return [
        ("continuous", rng.normal(size=30_000), rng.normal(0.02, 1.0, 12_345)),
        ("counts", rng.poisson(3.0, 20_000).astype(float), rng.poisson(3.1, 25_000).astype(float)),
        ("rounded", np.round(rng.gamma(2.0, 1.0, 15_000), 1), np.round(rng.gamma(2.0, 1.0, 40), 1)),
        (
            "infinite",
            np.append(rng.normal(size=11_000), np.inf),
            np.append(rng.normal(size=900), -np.inf),
        ),
        ("identical", np.arange(20_000.0), np.arange(20_000.0)),
    ]


@pytest.mark.parametrize(
    ("name", "x", "y"), _large_pairs(), ids=lambda v: v if isinstance(v, str) else ""
)
def test_ks_matches_scipy_above_the_exact_limit(name: str, x: np.ndarray, y: np.ndarray) -> None:
    expected = stats.ks_2samp(x, y)
    for a, b in [(x, y), (np.sort(x), np.sort(y)), (y, x)]:
        res = ks_test(a, b)
        assert res.statistic == pytest.approx(expected.statistic, abs=1e-12)
        assert res.p_value == pytest.approx(expected.pvalue, rel=1e-9, abs=1e-300)


def test_ks_keeps_the_exact_p_value_for_small_samples() -> None:
    rng = np.random.default_rng(13)
    x, y = rng.normal(size=10_000), rng.normal(0.05, 1.0, 300)
    expected = stats.ks_2samp(x, y, method="exact")
    res = ks_test(x, y)
    assert (res.statistic, res.p_value) == (expected.statistic, expected.pvalue)


def test_ks_rejects_categorical_and_empty() -> None:
    with pytest.raises(ValueError, match="numeric"):
        ks_test(["a", "b"], ["a"])
    with pytest.raises(ValueError, match="non-missing"):
        ks_test([1.0, 2.0], [np.nan])


def test_chi_square_matches_scipy_without_pooling() -> None:
    e, a = [120, 80, 50], [100, 100, 60]
    res = chi_square_from_counts(e, a)
    ref = stats.chi2_contingency(np.array([e, a]), correction=False)
    assert res.statistic == pytest.approx(ref.statistic)
    assert res.p_value == pytest.approx(ref.pvalue)
    assert res.effect_size == pytest.approx(np.sqrt(ref.statistic / 510))


def test_pool_sparse_bins() -> None:
    e, a = pool_sparse_bins([100, 100, 2, 1, 0], [100, 100, 1, 0, 3])
    np.testing.assert_array_equal(e, [100, 100, 3])
    np.testing.assert_array_equal(a, [100, 100, 4])
    # one sparse bin is left alone: there is nothing to merge it with
    e, a = pool_sparse_bins([100, 100, 2], [100, 100, 1])
    np.testing.assert_array_equal(e, [100, 100, 2])


def test_chi_square_cramers_v_bounds() -> None:
    same = chi_square_from_counts([30, 70], [300, 700])
    assert same.statistic == pytest.approx(0.0)
    assert same.effect_size == pytest.approx(0.0)
    disjoint = chi_square_from_counts([50, 0], [0, 50])
    assert disjoint.effect_size == pytest.approx(1.0)


def test_chi_square_degenerate_single_bin() -> None:
    res = chi_square_from_counts([3, 1], [2, 2])
    assert (res.statistic, res.p_value, res.effect_size) == (0.0, 1.0, 0.0)


def test_chi_square_on_columns() -> None:
    rng = np.random.default_rng(6)
    cats = np.array(["a", "b", "c", "d"])
    ref = rng.choice(cats, 5_000, p=[0.4, 0.3, 0.2, 0.1])
    same = chi_square_test(ref, rng.choice(cats, 5_000, p=[0.4, 0.3, 0.2, 0.1]))
    moved = chi_square_test(ref, rng.choice(cats, 5_000, p=[0.25, 0.25, 0.25, 0.25]))
    assert same.p_value is not None and same.p_value > 0.01
    assert moved.p_value is not None and moved.p_value < 1e-10
    numeric = chi_square_test(rng.normal(size=3_000), rng.normal(0.5, 1.0, 3_000))
    assert numeric.p_value is not None and numeric.p_value < 1e-10
