import numpy as np
import pytest

from ds_radar.metrics import psi, psi_from_counts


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
