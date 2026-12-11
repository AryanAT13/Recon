import math

import numpy as np
from conftest import make_market

from recon.evaluator.indicators import compute, signal, truth
from recon.evaluator.market import Market
from recon.strategy.language import Compare, Indicator, Not

CLOSE = np.array([[10.0], [11.0], [12.0], [11.0], [13.0]])
NAN = np.nan


def values(market: Market, name: str, window: int | None = None) -> np.ndarray:
    return compute(market, Indicator.model_validate({"ind": name, "window": window})).to_numpy()[
        :, 0
    ]


def test_price_and_ratio_indicators_match_hand_computation() -> None:
    m = make_market(CLOSE, volume=np.array([[1.0], [1.0], [2.0], [2.0], [4.0]]))
    np.testing.assert_allclose(values(m, "sma", 2), [NAN, 10.5, 11.5, 11.5, 12])
    np.testing.assert_allclose(values(m, "ema", 2), [NAN, 32 / 3, 104 / 9, 302 / 27, 1004 / 81])
    np.testing.assert_allclose(values(m, "momentum", 2), [NAN, NAN, 0.2, 0, 13 / 12 - 1])
    np.testing.assert_allclose(values(m, "highest", 2), [NAN, NAN, 11, 12, 12])
    np.testing.assert_allclose(values(m, "lowest", 2), [NAN, NAN, 10, 11, 11])
    np.testing.assert_allclose(values(m, "range_position", 3), [NAN, NAN, 1, 0, 1])
    np.testing.assert_allclose(values(m, "volume_ratio", 2), [NAN, 1, 4 / 3, 1, 4 / 3])


def test_atr_uses_gaps_through_previous_close() -> None:
    close = np.array([[10.0], [10.0], [10.0]])
    open_ = np.array([[10.0], [12.0], [10.0]])
    m = make_market(close, open_)
    np.testing.assert_allclose(values(m, "atr", 2), [NAN, 0.1, 0.1])


def test_volatility_is_annualized_std_of_log_returns() -> None:
    r = np.array([0.01, -0.02, 0.015, 0.0, -0.01])
    m = make_market(100 * np.exp(np.cumsum(np.r_[0, r]))[:, None])
    assert math.isclose(values(m, "volatility", 5)[-1], r.std(ddof=1) * math.sqrt(252))


def test_har_vol_warms_up_then_tracks_volatility_regimes() -> None:
    rng = np.random.default_rng(0)
    r = np.r_[rng.normal(0, 0.01, (800, 3)), rng.normal(0, 0.03, (800, 3))]
    m = make_market(100 * np.exp(np.cumsum(r, axis=0)))
    har = compute(m, Indicator(ind="har_vol")).to_numpy()
    assert np.isnan(har[:252]).all() and np.isfinite(har[252:]).all()
    calm, stormy = np.median(har[500:800]), np.median(har[1300:])
    assert 0.1 < calm < 0.25 and 0.35 < stormy < 0.65


def test_conditions_treat_warmup_as_unknown_and_detect_crosses() -> None:
    m = make_market(CLOSE)
    up = Compare.model_validate({"op": "gt", "left": {"ind": "momentum", "window": 1}, "right": 0})
    np.testing.assert_array_equal(truth(m, up)[:, 0], [NAN, 1, 1, 0, 1])
    negated = truth(m, Not.model_validate({"op": "not", "arg": up}))
    np.testing.assert_array_equal(negated[:, 0], [NAN, 0, 0, 1, 0])
    cross = Compare.model_validate(
        {"op": "crosses_above", "left": {"ind": "momentum", "window": 1}, "right": 0}
    )
    np.testing.assert_array_equal(signal(m, cross)[:, 0], [False, False, False, False, True])
