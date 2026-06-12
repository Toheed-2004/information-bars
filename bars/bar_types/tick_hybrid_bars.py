"""
tick_hybrid.py — Hybrid bars from Binance aggTrades tick data.

Closes when EITHER accumulated dollar-volume OR accumulated realized volatility
first reaches its respective EMA-adapted target (whichever fires first) —
identical OR logic to the minute-bar HybridBar, with both signals now computed
at tick resolution.

Tick-native signals
--------------------
Dollar-volume : Σ(price × qty)       — exact, computed tick-by-tick.
Realized vol  : Σ|log(p_i/p_{i-1})| — tick-native, captures intra-minute
                price path invisible to the minute pipeline.

Why the original minute-bucketed volatility was wrong
------------------------------------------------------
The previous tick_hybrid bucketed ticks into 1-minute windows and used the
bucket close for the volatility component.  Binance's 1-minute close IS the
last trade price of that minute, so the bucketed signal reconstructed the
identical numbers that the minute pipeline receives — making the comparison
vacuous.

Tick realized volatility sees every intra-minute move.  A quiet minute and a
volatile-but-mean-reverting minute look identical to the minute pipeline; the
tick pipeline correctly distinguishes them.

Architecture
-------------
Dollar-volume : pure tick cumsum, identical to tick_dollar.
Realized vol  : pure tick cumsum Σ|log-return|, identical to tick_volatility.
Both accumulators run simultaneously in a single tick loop.

The bar closes when:
    (cum_dv  >= target_dollar_volume  OR  cum_rv >= target_volatility)
    AND min_duration_seconds met
    (whichever signal fires first closes the bar — OR logic)
OR:
    max_duration_seconds exceeded (time-cap)

Selective EMA update (from HybridBar.update_market_params)
------------------------------------------------------------
Only the EMA whose threshold was actually triggered updates after each bar.
A time-capped bar (neither threshold reached) updates neither EMA.
This anti-feedback-spiral logic is preserved unchanged — HybridBar's
update_market_params reads "bar_size" (dollar vol) and "bar_volatility"
(realized vol) from the finalized bar dict.

Calibration
-----------
target_bars_per_day, ema_alpha, duration bounds:
    from HybridBar.analyze_market_history() fed with 1-min OHLCV.
target_dollar_volume:
    from analyze_market_history() — uses median daily Σ(close×vol) / bpd.
    This is a reasonable proxy; exact tick Σ(p×q) is very close.
target_volatility:
    REPLACED with median(daily_realized_vol) / target_bars_per_day
    using the same _compute_daily_realized_vol() as tick_volatility.

Carry state across chunk boundaries
-------------------------------------
market_params["previous_price"]   — for log-return chain
                                     (same carry pattern as tick_dollar)
open_bar_data   — partial bar (carry_rv, carry_dv, OHLCV, ts_start_ms, ...)
leftover        — unconsumed tick arrays; prepended by run.py

No partial_minute carry — no minute bucketing.

Signature
----------
calibrate(bar_processor, csv_path, gather_fn)  -> market_params
process_chunk(prices, quantities, timestamps_ms, is_buyer_maker,
              bar_processor, market_params, recent,
              open_bar_data, update_fn)
              -> (bars, market_params, open_bar_data, leftover)
"""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import gc
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional
from common import *

import numpy as np

from common.logging import get_logger
from common.constants import (
    ANALYSIS_LOOKBACK_DAYS,
    EXTREME_THRESHOLD_MULTIPLIER,
)

# BUG-FIX 4c: import actual HybridBar (not abstract BaseBar).
# HybridBar.update_market_params has selective EMA logic (only updates
# the EMA that triggered) — essential for avoiding feedback spirals.
from .hybrid_bars import HybridBar
from .tick_volatility_bars import (
    _ms_to_dt,
    _get_precision,
    _ticks_to_minute_ohlcv_for_calibration,
    _compute_daily_realized_vol,
    TICK_MIN_DURATION_SECONDS,
    TICK_MAX_DURATION_SECONDS,
    TICK_MAX_DURATION_FLOOR_SECONDS,
    _CUMSUM_WINDOW,
)

logger = get_logger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Bar finalisation
# ─────────────────────────────────────────────────────────────────────────────


def _finalize_hybrid_bar(
    ts_start_ms: int,
    ts_end_ms: int,
    open_price: float,
    high_price: float,
    low_price: float,
    close_price: float,
    volume: float,
    dollar_volume: float,  # Σ(p×q) ticks only — no carry
    buy_dv: float,
    sell_dv: float,
    tick_count: int,
    bar_size_dv: float,  # dollar vol including carry — for EMA
    realized_vol: float,  # Σ|log-return|
) -> dict:
    """
    Finalise a hybrid bar.

    bar_size      = dollar volume including carry (what HybridBar EMA reads)
    bar_volatility = realized vol (what HybridBar EMA reads for vol target)
    vwap          = dollar_volume (ticks only, no carry) / volume
    """
    start = _ms_to_dt(ts_start_ms)
    end = _ms_to_dt(ts_end_ms)
    dur_s = max(0.0, (end - start).total_seconds())
    prec = _get_precision(close_price)

    # VWAP uses tick-only dollar_volume (excludes carry) — correct
    vwap = (
        round(dollar_volume / volume, prec) if volume > 0 else round(close_price, prec)
    )

    bar_return = (
        round((close_price - open_price) / open_price, 6) if open_price > 0 else 0.0
    )
    price_range = (
        round((high_price - low_price) / open_price, 6) if open_price > 0 else 0.0
    )
    close_position = (
        round((close_price - low_price) / (high_price - low_price), 6)
        if high_price != low_price
        else 0.5
    )
    total_dv = buy_dv + sell_dv
    imbalance = round((buy_dv - sell_dv) / total_dv, 6) if total_dv > 0 else 0.0

    return {
        "datetime": end,
        "datetime_start": start,
        "datetime_end": end,
        "open": round(open_price, prec),
        "high": round(high_price, prec),
        "low": round(low_price, prec),
        "close": round(close_price, prec),
        "volume": round(volume, 6),
        "dollar_volume": round(dollar_volume, 2),  # ticks only
        "vwap": vwap,
        "bar_size": round(bar_size_dv, 2),  # dv + carry — HybridBar EMA input
        "bar_volatility": round(realized_vol, 8),  # HybridBar vol EMA input
        "duration_seconds": round(dur_s, 1),
        "duration_minutes": round(dur_s / 60.0, 4),  # _calculate_bar_quality
        "tick_count": tick_count,
        "buy_dollar_volume": round(buy_dv, 2),
        "sell_dollar_volume": round(sell_dv, 2),
        "buy_sell_imbalance": imbalance,
        "bar_return": bar_return,
        "price_range": price_range,
        "close_position": close_position,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────


def calibrate(bar_processor, csv_path: Path, gather_fn: Callable) -> dict:
    """
    Tick-native calibration for hybrid bars.

    Both thresholds computed from raw ticks:
    - target_dollar_volume = median(daily Σ(p×q)) / target_bars_per_day
    - target_volatility    = median(daily realized vol) / target_bars_per_day
    - target_bars_per_day  = f(log-return entropy, market efficiency, asset tier)
    - ema_alpha            = f(daily DV CV, regime stability, noise)
    No minute bucketing anywhere.
    """
    from common.constants import (
        ANALYSIS_LOOKBACK_DAYS, BARS_PER_DAY_MIN, BARS_PER_DAY_MAX,
        HYBRID_BASE_FREQUENCY, SLOW_BAR_FREQUENCY_MULTIPLIER,
        FREQ_ADJ_BASE, FREQ_ADJ_SENSITIVITY,
        DURATION_ESTIMATED_MULTIPLIER, ALPHA_MIN_ABSOLUTE, ALPHA_MAX_ABSOLUTE,
        EXTREME_THRESHOLD_MULTIPLIER,
    )
    # BUG-FIX B: removed DOLLAR_TIER_BASE_BARS, BAR_FREQUENCY_MULTIPLIER,
    # DOLLAR_TIER_*, and datetime — hybrid uses HYBRID_BASE_FREQUENCY/SLOW_BAR_FREQ_MULT
    from common.logging import get_logger
    logger = get_logger(__name__)

    TICK_MIN_DURATION_SECONDS       = 10
    TICK_MAX_DURATION_SECONDS       = 28_800
    TICK_MAX_DURATION_FLOOR_SECONDS = 300

    cal_p, cal_q, cal_ts_ms, _ = gather_fn(csv_path, ANALYSIS_LOOKBACK_DAYS)
    n_days = max(1, int((int(cal_ts_ms[-1]) - int(cal_ts_ms[0])) // _MS_PER_DAY) + 1)
    logger.info("  Calibrating hybrid bars from %d ticks (%d days) ...", len(cal_ts_ms), n_days)

    prices_f64 = cal_p.astype(np.float64)
    log_ret    = _tick_log_returns(prices_f64)
    if len(log_ret) < 100:
        logger.warning("  Insufficient log-returns — using defaults")
        del cal_p, cal_q, cal_ts_ms; gc.collect()
        return bar_processor._get_default_params()

    # ── daily dollar volume ───────────────────────────────────────────────────
    dv_per_tick = prices_f64 * cal_q.astype(np.float64)
    day_idx     = _tick_daily_split(cal_ts_ms)
    daily_dv, _ = _tick_daily_metric(dv_per_tick, day_idx)

    median_daily_dv = float(np.median(daily_dv))
    mad_dv          = float(np.median(np.abs(daily_dv - median_daily_dv)))
    dv_cv           = mad_dv / median_daily_dv if median_daily_dv > 0 else 0.3

    # ── information multiplier ────────────────────────────────────────────────
    ret_entropy  = _tick_entropy(log_ret)
    # BUG-FIX 15: fixed seed for reproducible calibration
    _rng_calib = np.random.default_rng(seed=42)
    rand_entropy = _tick_entropy(_rng_calib.normal(0, np.std(log_ret), len(log_ret)))
    information_ratio      = ret_entropy / rand_entropy if rand_entropy > 0 else 1.0
    information_multiplier = max(0.5, min(2.0, information_ratio))

    # ── activity / frequency multiplier ──────────────────────────────────────
    market_eff  = _tick_market_efficiency(cal_p, cal_q)
    freq_adj    = FREQ_ADJ_BASE + (market_eff * FREQ_ADJ_SENSITIVITY)

    # ── target_bars_per_day ───────────────────────────────────────────────────
    # BUG-FIX B: was using DOLLAR_TIER_BASE_BARS / BAR_FREQUENCY_MULTIPLIER=5.0
    # which produced 0.68 bpd → clamped to BARS_PER_DAY_MIN=2, making tick
    # targets 4× too large vs minute pipeline's ~8 bpd. Fix: mirror minute
    # hybrid formula: HYBRID_BASE_FREQUENCY / SLOW_BAR_FREQUENCY_MULTIPLIER=1.0
    target_bpd = max(BARS_PER_DAY_MIN,
                     min(BARS_PER_DAY_MAX,
                         HYBRID_BASE_FREQUENCY * information_multiplier * freq_adj
                         / SLOW_BAR_FREQUENCY_MULTIPLIER))

    target_dollar_volume = median_daily_dv / max(1.0, target_bpd)

    # ── tick-native daily realized volatility ─────────────────────────────────
    abs_lr_full = np.abs(np.diff(np.log(np.where(prices_f64 > 0, prices_f64, np.nan))))
    abs_lr_full = np.nan_to_num(abs_lr_full, nan=0.0)
    daily_rv, _ = _tick_daily_metric(abs_lr_full, day_idx[1:])
    median_daily_rv = float(np.median(daily_rv))
    target_volatility = median_daily_rv / max(1.0, target_bpd)

    # ── ema_alpha ─────────────────────────────────────────────────────────────
    regime_stability = _tick_regime_stability(log_ret)
    market_noise     = _tick_market_noise(log_ret)
    alpha_min, alpha_max, ema_alpha = _alpha_from_cv(dv_cv, regime_stability, market_noise)
    alpha_min = max(alpha_min, ALPHA_MIN_ABSOLUTE)
    alpha_max = min(alpha_max, ALPHA_MAX_ABSOLUTE)
    ema_alpha = max(alpha_min, min(alpha_max, ema_alpha))

    min_s, max_s = _duration_seconds_from_bpd(
        target_bpd, TICK_MIN_DURATION_SECONDS,
        TICK_MAX_DURATION_FLOOR_SECONDS, TICK_MAX_DURATION_SECONDS,
        DURATION_ESTIMATED_MULTIPLIER)

    del cal_p, cal_q, cal_ts_ms; gc.collect()

    logger.info(
        "  Hybrid calibration done — target_dv=$%.0f  tick_vol=%.6f (%.4f%%)  "
        "bars/day=%.1f  alpha=%.3f  [TICK-NATIVE]",
        target_dollar_volume, target_volatility,
        target_volatility * 100, target_bpd, ema_alpha)

    return {
        "target_dollar_volume":   target_dollar_volume,
        "target_volatility":      target_volatility,
        "ema_alpha":              ema_alpha,
        "alpha_min":              alpha_min,
        "alpha_max":              alpha_max,
        "target_bars_per_day":    target_bpd,
        "min_duration_seconds":   min_s,
        "max_duration_seconds":   max_s,
        "dv_cv":                  dv_cv,
        "median_daily_dv":        median_daily_dv,
        "regime_stability":       regime_stability,
        "market_noise":           market_noise,
        "information_ratio":      information_ratio,
        "market_efficiency":      market_eff,
        "extreme_threshold":      target_dollar_volume * EXTREME_THRESHOLD_MULTIPLIER,
        "previous_price":         None,
        "bars_completed":         0,
        "monitoring_counter":     0,
        "bars_since_optimization":0,
        "target_dollar_volume_history":  [],
        "optimization_events":    [],
    }

def process_chunk(
    prices: np.ndarray,
    quantities: np.ndarray,
    timestamps_ms: np.ndarray,
    is_buyer_maker: np.ndarray,
    bar_processor: HybridBar,
    market_params: dict,
    recent: deque,
    open_bar_data: dict,
    update_fn: Callable,
) -> tuple[list, dict, dict, dict]:
    """
    Build hybrid bars from one chunk of tick arrays.

    Both signals accumulate simultaneously in a single tick loop:
      cum_dv[i]  = Σ(p×q) from bar start through tick (pos+i)
      cum_rv[i]  = Σ|log-return| from bar start through tick (pos+i)

    Closing condition (earliest wins):
      1. DV trigger  — cum_dv >= target_dv AND min_dur met  (OR: first signal wins)
      2. Vol trigger — cum_rv >= target_vol AND min_dur met (OR: first signal wins)
      3. Timeout     — elapsed seconds >= max_duration_seconds

    Returns (bars, market_params, open_bar_data, leftover).
    """
    prices_f = prices.astype(np.float64)
    qty_f = quantities.astype(np.float64)
    dv_all = prices_f * qty_f

    n = len(prices_f)
    pos = 0
    bars: list[dict] = []

    # ── Restore cross-chunk state ─────────────────────────────────────────────
    prev_price: Optional[float] = market_params.get("previous_price")
    carry_rv: float = float(open_bar_data.get("carry_rv", 0.0))
    carry_dv_bar: float = float(open_bar_data.get("carry_dv", 0.0))
    ts_bar_start: Optional[int] = open_bar_data.get("ts_start_ms")
    bar_open: Optional[float] = open_bar_data.get("open")
    bar_high: Optional[float] = open_bar_data.get("high")
    bar_low: Optional[float] = open_bar_data.get("low")
    bar_vol: float = float(open_bar_data.get("volume", 0.0))
    bar_tick_dv: float = float(open_bar_data.get("dollar_volume", 0.0))  # ticks only
    bar_buy_dv: float = float(open_bar_data.get("buy_dollar_volume", 0.0))
    bar_sell_dv: float = float(open_bar_data.get("sell_dollar_volume", 0.0))
    bar_ticks: int = int(open_bar_data.get("tick_count", 0))

    # ── Seed previous_price ───────────────────────────────────────────────────
    if prev_price is None:
        if n == 0:
            return bars, market_params, {}, {}
        prev_price = float(prices_f[0])
        if ts_bar_start is None:
            ts_bar_start = int(timestamps_ms[0])
            bar_open = bar_high = bar_low = prev_price
        else:
            bar_high = max(bar_high, prev_price)
            bar_low = min(bar_low, prev_price)
        bar_vol += float(qty_f[0])
        bar_tick_dv += float(dv_all[0])
        if is_buyer_maker[0]:
            bar_sell_dv += float(dv_all[0])
        else:
            bar_buy_dv += float(dv_all[0])
        bar_ticks += 1
        pos = 1
        market_params["previous_price"] = prev_price

    while pos < n:
        target_dv = float(market_params["target_dollar_volume"])
        target_vol = float(market_params["target_volatility"])
        min_s = float(
            market_params.get("min_duration_seconds", TICK_MIN_DURATION_SECONDS)
        )
        max_s = float(
            market_params.get("max_duration_seconds", TICK_MAX_DURATION_SECONDS)
        )
        # extreme_threshold removed: with OR logic the normal dv trigger
        # fires at target_dv; an extreme check at 3× target_dv is unreachable.

        if ts_bar_start is None:
            ts_bar_start = int(timestamps_ms[pos])

        # ── Vectorised search ─────────────────────────────────────────────────
        window = min(_CUMSUM_WINDOW, n - pos)
        bar_end = None

        while bar_end is None and window <= (n - pos):
            p_slice = prices_f[pos : pos + window]
            ts_slice = timestamps_ms[pos : pos + window]
            q_slice = qty_f[pos : pos + window]
            dv_slice = dv_all[pos : pos + window]

            # Dollar-volume cumsum
            cum_dv = np.cumsum(dv_slice) + carry_dv_bar

            # Realized vol cumsum
            p_ext = np.where(
                np.concatenate([[prev_price], p_slice]) > 0,
                np.concatenate([[prev_price], p_slice]),
                1e-10,
            )
            log_rets = np.abs(np.diff(np.log(p_ext)))
            cum_rv = np.cumsum(log_rets) + carry_rv

            dur_s = (ts_slice - ts_bar_start) / 1_000.0

            # OR trigger: first signal to reach its threshold closes the bar
            # + min_duration must be satisfied after the threshold crossing.
            dv_met_idx  = np.where(cum_dv >= target_dv)[0]
            vol_met_idx = np.where(cum_rv >= target_vol)[0]

            # Dollar-volume trigger
            if len(dv_met_idx):
                first_dv = dv_met_idx[0]
                min_met_dv = np.where(dur_s[first_dv:] >= min_s)[0]
                if len(min_met_dv):
                    bar_end = first_dv + min_met_dv[0]

            # Volatility trigger — take the earlier of the two
            if len(vol_met_idx):
                first_vol = vol_met_idx[0]
                min_met_vol = np.where(dur_s[first_vol:] >= min_s)[0]
                if len(min_met_vol):
                    vol_bar_end = first_vol + min_met_vol[0]
                    if bar_end is None or vol_bar_end < bar_end:
                        bar_end = vol_bar_end

            # Timeout trigger — always overrides if earlier
            to_idx = np.where(dur_s >= max_s)[0]
            if len(to_idx):
                first_to = to_idx[0]
                if bar_end is None or first_to < bar_end:
                    bar_end = first_to

            if bar_end is None:
                if window == n - pos:
                    break
                window = min(window * 2, n - pos)

        if bar_end is None:
            # Accumulate remaining ticks into open_bar_data
            p_rem = prices_f[pos:]
            q_rem = qty_f[pos:]
            dv_rem = dv_all[pos:]
            ibm_rem = is_buyer_maker[pos:]

            if len(p_rem) > 0:
                p_ext_rem = np.where(
                    np.concatenate([[prev_price], p_rem]) > 0,
                    np.concatenate([[prev_price], p_rem]),
                    1e-10,
                )
                carry_rv += float(np.abs(np.diff(np.log(p_ext_rem))).sum())
                carry_dv_bar += float(dv_rem.sum())

                if bar_open is None:
                    bar_open = float(p_rem[0])
                    bar_high = float(p_rem.max())
                    bar_low = float(p_rem.min())
                else:
                    bar_high = max(bar_high, float(p_rem.max()))
                    bar_low = min(bar_low, float(p_rem.min()))

                bar_vol += float(q_rem.sum())
                bar_tick_dv += float(dv_rem.sum())
                bar_buy_dv += float(dv_rem[~ibm_rem].sum())
                bar_sell_dv += float(dv_rem[ibm_rem].sum())
                bar_ticks += len(p_rem)
                prev_price = float(p_rem[-1])

            market_params["previous_price"] = prev_price
            open_bar_data = {
                "carry_rv": carry_rv,
                "carry_dv": carry_dv_bar,
                "ts_start_ms": ts_bar_start,
                "open": bar_open,
                "high": bar_high,
                "low": bar_low,
                "volume": bar_vol,
                "dollar_volume": bar_tick_dv,
                "buy_dollar_volume": bar_buy_dv,
                "sell_dollar_volume": bar_sell_dv,
                "tick_count": bar_ticks,
            }
            return bars, market_params, open_bar_data, {}

        # ── Bar completed ─────────────────────────────────────────────────────
        end = bar_end + 1
        p_bar = prices_f[pos : pos + end]
        q_bar = qty_f[pos : pos + end]
        dv_bar = dv_all[pos : pos + end]
        ibm_bar = is_buyer_maker[pos : pos + end]
        ts_bar = timestamps_ms[pos : pos + end]

        final_open = bar_open if bar_open is not None else float(p_bar[0])
        final_high = (
            max(bar_high, float(p_bar.max()))
            if bar_high is not None
            else float(p_bar.max())
        )
        final_low = (
            min(bar_low, float(p_bar.min()))
            if bar_low is not None
            else float(p_bar.min())
        )
        final_vol = bar_vol + float(q_bar.sum())
        final_tick_dv = bar_tick_dv + float(dv_bar.sum())  # ticks only (no carry)
        final_buy = bar_buy_dv + float(dv_bar[~ibm_bar].sum())
        final_sell = bar_sell_dv + float(dv_bar[ibm_bar].sum())
        final_ticks = bar_ticks + len(p_bar)
        final_dv_with_carry = float(cum_dv[bar_end])  # includes carry_dv_bar
        final_rv = float(cum_rv[bar_end])  # includes carry_rv

        bar = _finalize_hybrid_bar(
            ts_start_ms=ts_bar_start,
            ts_end_ms=int(ts_bar[-1]),
            open_price=final_open,
            high_price=final_high,
            low_price=final_low,
            close_price=float(p_bar[-1]),
            volume=final_vol,
            dollar_volume=final_tick_dv,
            buy_dv=final_buy,
            sell_dv=final_sell,
            tick_count=final_ticks,
            bar_size_dv=final_dv_with_carry,
            realized_vol=final_rv,
        )
        bars.append(bar)
        recent.append(bar)

        market_params = update_fn(bar_processor, market_params, bar, recent)

        prev_price = float(p_bar[-1])
        market_params["previous_price"] = prev_price
        # Reset bar carry state
        carry_rv = 0.0
        carry_dv_bar = 0.0
        ts_bar_start = None
        bar_open = bar_high = bar_low = None
        bar_vol = bar_tick_dv = bar_buy_dv = bar_sell_dv = 0.0
        bar_ticks = 0

        pos += end

    # Chunk fully consumed
    market_params["previous_price"] = prev_price
    open_bar_data = {}
    return bars, market_params, open_bar_data, {}

# ── BUG-FIX 1 (companion): TickHybridBar class for registry ──────────────────
class TickHybridBar(HybridBar):
    """
    Tick-level hybrid bar processor.
    Inherits HybridBar for selective EMA update and quality-assessment.
    The tick-native calibrate() and process_chunk() compute both
    dollar-volume and realized-volatility signals at tick resolution.
    """
    pass
