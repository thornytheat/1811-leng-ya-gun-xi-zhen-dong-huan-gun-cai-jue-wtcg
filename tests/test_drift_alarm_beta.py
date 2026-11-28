import math

import pytest

from millbearing.drift_alarm.math_beta import (
    rolling_jeffreys_band,
    _regularized_incomplete_beta as betainc,
    _beta_quantile,
)


def test_incomplete_beta_matches_integer_closed_forms():
    # I_x(2,3) = 12 * (x^2/2 - 2x^3/3 + x^4/4)
    exact_23 = lambda x: (x * x / 2 - 2 * x ** 3 / 3 + x ** 4 / 4) * 12
    # B_x(2,2)=x^2/2-x^3/3，B(2,2)=1/6，故 I_x(2,2)=3x^2-2x^3
    exact_22 = lambda x: 3 * x * x - 2 * x ** 3
    for x in (0.05, 0.1, 0.3, 0.5, 0.7, 0.9, 0.95):
        assert betainc(x, 2, 3) == pytest.approx(exact_23(x), abs=1e-10)
        assert betainc(x, 2, 2) == pytest.approx(exact_22(x), abs=1e-10)


def test_incomplete_beta_boundaries_and_symmetry():
    assert betainc(0.0, 3, 5) == 0.0
    assert betainc(1.0, 3, 5) == 1.0
    assert betainc(0.42, 1, 1) == pytest.approx(0.42)
    for x in (0.2, 0.4, 0.6):
        assert betainc(x, 3, 5) == pytest.approx(1 - betainc(1 - x, 5, 3), abs=1e-12)


def test_quantile_inverts_cdf():
    for a, b in ((0.5, 0.5), (5.5, 45.5), (10.5, 0.5), (50.5, 50.5)):
        for p in (0.025, 0.5, 0.975):
            q = _beta_quantile(p, a, b)
            assert betainc(q, a, b) == pytest.approx(p, abs=1e-8)


def test_jeffreys_band_orders_and_covers_mean():
    for abnormal, total in ((0, 0), (0, 1), (1, 1), (0, 8), (8, 8), (3, 10), (27, 53), (50, 100)):
        mean, low, high = rolling_jeffreys_band(abnormal, total)
        assert 0.0 <= low <= mean <= high <= 1.0
        assert mean == pytest.approx((abnormal + 0.5) / (total + 1.0))


def test_zero_history_still_gives_finite_wide_band():
    # “没见过”不等于“不可能”：n=0 时区间仍横跨接近 [0,1]
    mean, low, high = rolling_jeffreys_band(0, 0)
    assert mean == pytest.approx(0.5)
    assert low < 0.01 and high > 0.99


def test_band_shrinks_as_samples_grow():
    narrow = rolling_jeffreys_band(25, 50)[2] - rolling_jeffreys_band(25, 50)[1]
    wide = rolling_jeffreys_band(5, 10)[2] - rolling_jeffreys_band(5, 10)[1]
    assert narrow < wide


def test_invalid_counts_and_credibility_rejected():
    with pytest.raises(ValueError):
        rolling_jeffreys_band(6, 5)
    with pytest.raises(ValueError):
        rolling_jeffreys_band(1, 5, credibility=0.0)
    with pytest.raises(ValueError):
        rolling_jeffreys_band(1, 5, credibility=1.0)
