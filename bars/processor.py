"""
bars/processor.py
-----------------
Bar processing engine — mirrors run.py (tick) and utils.py (minute) exactly.

Minute pipeline  →  process_minute_bars()   mirrors bitpredict utils.py
Tick pipeline    →  process_tick_bars()      mirrors bitpredict run.py

Key design points
-----------------
- Tick calibration uses the first ANALYSIS_LOOKBACK_DAYS of TICK data directly
  via _gather_calibration_data() — no minute CSV used anywhere.
- Chunk-based streaming for tick data — never loads the full CSV into memory.
- Per-type carry state (leftover ticks / open_bar_data) preserved across chunks
  exactly as run.py does it.
"""
from __future__ import annotations

import gc
import json
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.constants import (
    ANALYSIS_LOOKBACK_DAYS,
    EMA_MONITORING_INTERVAL,
    EMA_OPTIMIZATION_INTERVAL,
    MIN_BARS_FOR_QUALITY,
)
from common.logging import get_logger
from common.data_loader import (
    load_minute_csv, df_to_records,
    save_bars_csv, save_state, load_state,
)
from bars.bar_types import get_bar_class, ALL_BAR_TYPE_NAMES

logger = get_logger(__name__)

# Binance aggTrades column layout (two formats in the wild):
#   Old (≤2023, 7 cols, no header): agg_trade_id | price | quantity |
#       first_trade_id | last_trade_id | transact_time | is_buyer_maker
#   New (≥2024, 8 cols, no header): same 7 + is_best_match at index 7
# Header files (any era) expose names directly, so we use usecols by name.
# No-header files are read by position (indices 1,2,5,6) which is stable
# across both formats; the extra 8th column at index 7 is simply ignored.
_BINANCE_COLUMNS = [
    "agg_trade_id", "price", "quantity",
    "first_trade_id", "last_trade_id",
    "transact_time", "is_buyer_maker", "is_best_match",
]
CHUNK_SIZE = 1_000_000

_FAST_READ_COLS = ["price", "quantity", "transact_time", "is_buyer_maker"]
_FAST_DTYPES    = {
    "price":         np.float64,
    "quantity":      np.float64,
    "transact_time": np.int64,
    "is_buyer_maker": str,   # keep as str — True/False needs string matching
}


def _iter_csv_chunks(path: str) -> Iterator[tuple]:
    import csv as _csv
    import zipfile as _zf_mod

    # For no-header Binance files: select by column position so we're robust
    # to newer formats that add trailing columns (8 cols vs the original 7).
    # Positions: 1=price, 2=quantity, 5=transact_time, 6=is_buyer_maker
    _NH_USECOLS = [1, 2, 5, 6]
    _NH_DTYPES  = {1: np.float64, 2: np.float64, 5: np.int64, 6: str}
    _NH_RENAME  = {1: "price", 2: "quantity", 5: "transact_time", 6: "is_buyer_maker"}

    def _chunk_to_arrays(chunk, ms_divisor_ref):
        if chunk.empty:
            return None, ms_divisor_ref
        chunk = chunk[(chunk["price"] > 0) & (chunk["quantity"] > 0)]
        if chunk.empty:
            return None, ms_divisor_ref
        chunk = chunk.copy()
        chunk["is_buyer_maker"] = chunk["is_buyer_maker"].isin(
            ["True", "true", "TRUE", "1"]
        )
        if ms_divisor_ref[0] is None:
            sample = int(chunk["transact_time"].iloc[0])
            ms_divisor_ref[0] = 1_000 if sample > 9_999_999_999_999 else 1
        ts = chunk["transact_time"].to_numpy(dtype=np.int64)
        if ms_divisor_ref[0] != 1:
            ts = ts // ms_divisor_ref[0]
        return (
            chunk["price"].to_numpy(dtype=np.float64),
            chunk["quantity"].to_numpy(dtype=np.float64),
            ts,
            chunk["is_buyer_maker"].to_numpy(dtype=bool),
        ), ms_divisor_ref

    def _build_read_kwargs(has_header):
        if has_header:
            return dict(header=0, usecols=_FAST_READ_COLS, dtype=_FAST_DTYPES)
        return dict(header=None, usecols=_NH_USECOLS, dtype=_NH_DTYPES)

    def _yield_chunks(fobj_or_path, has_header):
        ms_divisor_ref = [None]
        rename = _NH_RENAME if not has_header else None
        for chunk in pd.read_csv(
            fobj_or_path,
            **_build_read_kwargs(has_header),
            chunksize=CHUNK_SIZE,
            engine="c",
            on_bad_lines="warn",
        ):
            if rename is not None:
                chunk = chunk.rename(columns=rename)
            arrays, ms_divisor_ref = _chunk_to_arrays(chunk, ms_divisor_ref)
            del chunk
            if arrays is not None:
                yield arrays

    def _yield_from_sorted_df(df_sorted):
        ms_divisor_ref = [None]
        for start in range(0, len(df_sorted), CHUNK_SIZE):
            chunk = df_sorted.iloc[start : start + CHUNK_SIZE]
            arrays, ms_divisor_ref = _chunk_to_arrays(chunk, ms_divisor_ref)
            if arrays is not None:
                yield arrays

    if path.lower().endswith(".zip"):
        with _zf_mod.ZipFile(path) as _zf:
            _fname = next((n for n in _zf.namelist() if n.endswith(".csv")), None)
            if _fname is None:
                return
            # Detect header: if first field is a digit, no header row present
            with _zf.open(_fname) as _peek:
                _first_line = _peek.readline().decode("utf-8", errors="replace")
                _parts = _first_line.strip().split(",")
                _has_header = not (_parts and _parts[0].strip().lstrip("-").isdigit())
            # Sample first 2000 rows to check timestamp monotonicity.
            # Some Binance files are interleaved merges of two date ranges sorted
            # by agg_trade_id. Non-monotonic timestamps cause bars to collapse to
            # 2 ticks each, requiring O(n^2) cumsum work that takes 30+ hours.
            _monotonic = True
            try:
                with _zf.open(_fname) as _ts_peek:
                    if _has_header:
                        _df_s = pd.read_csv(_ts_peek, header=0,
                                            usecols=["transact_time"],
                                            dtype={"transact_time": np.int64},
                                            nrows=2000, engine="c",
                                            on_bad_lines="warn")
                        _ts_arr = _df_s["transact_time"].to_numpy(dtype=np.int64)
                    else:
                        _df_s = pd.read_csv(_ts_peek, header=None,
                                            usecols=[5], dtype={5: np.int64},
                                            nrows=2000, engine="c",
                                            on_bad_lines="warn")
                        _ts_arr = _df_s.iloc[:, 0].to_numpy(dtype=np.int64)
                _monotonic = len(_ts_arr) < 2 or bool(np.all(_ts_arr[1:] >= _ts_arr[:-1]))
            except Exception:
                pass  # assume monotonic on any peek failure

            if _monotonic:
                with _zf.open(_fname) as _fobj:
                    yield from _yield_chunks(_fobj, _has_header)
            else:
                # Non-monotonic: load full file, sort by time, yield in order.
                # Overhead ~2-3 min per affected file; prevents O(n^2) hang.
                logger.warning(
                    "Non-monotonic timestamps in %s — loading full file and "
                    "sorting by transact_time (interleaved data detected)", path
                )
                with _zf.open(_fname) as _fobj:
                    _df_full = pd.read_csv(
                        _fobj,
                        **_build_read_kwargs(_has_header),
                        engine="c",
                        on_bad_lines="warn",
                    )
                if not _has_header:
                    _df_full = _df_full.rename(columns=_NH_RENAME)
                logger.info("  Sorting %d rows by transact_time ...", len(_df_full))
                _df_full.sort_values("transact_time", inplace=True, kind="stable")
                _df_full.reset_index(drop=True, inplace=True)
                logger.info("  Sort done — yielding chunks")
                yield from _yield_from_sorted_df(_df_full)
                del _df_full
    else:
        _has_header = True
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as _fh:
                _first = next(_csv.reader(_fh))
                if _first and _first[0].strip().lstrip("-").isdigit():
                    _has_header = False
        except Exception:
            pass
        yield from _yield_chunks(path, _has_header)


def _gather_calibration_data(csv_path, lookback_days):
    lookback_ms = lookback_days * 86_400 * 1_000
    cal_p, cal_q, cal_ts, cal_ibm = [], [], [], []
    cutoff_ms = None
    for prices, quantities, timestamps, ibm in _iter_csv_chunks(str(csv_path)):
        if cutoff_ms is None:
            cutoff_ms = int(timestamps[0]) + lookback_ms
        beyond = timestamps > cutoff_ms
        if beyond.any():
            within = ~beyond
            cal_p.append(prices[within].astype(np.float64))
            cal_q.append(quantities[within].astype(np.float64))
            cal_ts.append(timestamps[within])
            cal_ibm.append(ibm[within])
            del prices, quantities, timestamps, ibm; gc.collect(); break
        cal_p.append(prices.astype(np.float64))
        cal_q.append(quantities.astype(np.float64))
        cal_ts.append(timestamps); cal_ibm.append(ibm)
        del prices, quantities, timestamps, ibm; gc.collect()
    return (np.concatenate(cal_p), np.concatenate(cal_q),
            np.concatenate(cal_ts), np.concatenate(cal_ibm))


def _write_bars(bars, output_csv, write_header):
    if not bars: return False
    df = pd.DataFrame(bars)
    for col in ("datetime","datetime_start","datetime_end"):
        if col in df.columns: df[col] = df[col].astype(str)
    df.to_csv(output_csv, mode="w" if write_header else "a",
              header=write_header, index=False)
    del df; return True


def _update_and_adapt(bar_processor, market_params, bar, recent, *, tick_mode=False):
    market_params = bar_processor.update_market_params(market_params, bar)
    market_params["monitoring_counter"] = market_params.get("monitoring_counter",0)+1
    market_params["bars_since_optimization"] = market_params.get("bars_since_optimization",0)+1
    if market_params["monitoring_counter"] >= EMA_MONITORING_INTERVAL:
        market_params = bar_processor._perform_self_monitoring(market_params)
        market_params["monitoring_counter"] = 0
    # In tick mode skip aggressive optimization — EMA-only adaptation is correct
    # for tick data; the optimization strategy caused runaway target reduction.
    if not tick_mode and market_params["bars_since_optimization"] >= EMA_OPTIMIZATION_INTERVAL:
        if bar_processor._can_optimize(market_params) and len(recent)>=MIN_BARS_FOR_QUALITY:
            quality = bar_processor._calculate_bar_quality(list(recent), market_params)
            market_params = bar_processor._apply_optimization_strategy(
                market_params, quality, list(recent))
        market_params["bars_since_optimization"] = 0
    return bar_processor._enforce_parameter_bounds(market_params)


def process_tick_bars(
    bar_type: str,
    tick_csv: str | Path,
    output_dir: str | Path = "data/processed_bars",
    exchange: str = "binance",
    symbol: str = "btc",
) -> List[Dict[str, Any]]:
    """
    Generate tick-level bars from a Binance aggTrades CSV.
    Calibration uses first ANALYSIS_LOOKBACK_DAYS of TICK data — no minute CSV.
    Mirrors run.py exactly.
    """
    import importlib
    tick_csv   = Path(tick_csv)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_csv = str(output_dir / f"{exchange}_{symbol}_{bar_type}_tick_bars.csv")

    mod_map = {
        "dollar":     "bars.bar_types.tick_dollar_bars",
        "volume":     "bars.bar_types.tick_volume_bars",
        "volatility": "bars.bar_types.tick_volatility_bars",
        "range":      "bars.bar_types.tick_range_bars",
        "renko":      "bars.bar_types.tick_renko_bars",
        "hybrid":     "bars.bar_types.tick_hybrid_bars",
    }
    if bar_type not in mod_map:
        raise ValueError(f"Unknown bar type: {bar_type!r}. Available: {list(mod_map)}")

    mod           = importlib.import_module(mod_map[bar_type])
    BarClass      = get_bar_class(bar_type, source="tick")
    bar_processor = BarClass(exchange, symbol)
    recent        = deque(maxlen=MIN_BARS_FOR_QUALITY)
    total_bars    = 0
    write_header  = True
    t0            = time.time()

    logger.info("Calibrating %s tick bars from %s ...", bar_type, tick_csv.name)
    market_params = mod.calibrate(bar_processor, tick_csv, _gather_calibration_data)

    leftover: dict      = {}
    open_bar_data: dict = {}

    logger.info("Processing %s ...", tick_csv.name)
    for chunk_idx, (prices, quantities, timestamps_ms, is_buyer_maker) in \
            enumerate(_iter_csv_chunks(str(tick_csv))):

        if bar_type == "dollar":
            if leftover:
                prices         = np.concatenate([leftover["prices"],         prices])
                quantities     = np.concatenate([leftover["quantities"],     quantities])
                timestamps_ms  = np.concatenate([leftover["timestamps_ms"],  timestamps_ms])
                is_buyer_maker = np.concatenate([leftover["is_buyer_maker"], is_buyer_maker])
                leftover = {}
            bars, market_params, leftover = mod.process_chunk(
                prices, quantities, timestamps_ms, is_buyer_maker,
                bar_processor, market_params, recent, _update_and_adapt)

        elif bar_type == "volume":
            if leftover:
                prices        = np.concatenate([leftover["prices"],        prices])
                quantities    = np.concatenate([leftover["quantities"],    quantities])
                timestamps_ms = np.concatenate([leftover["timestamps_ms"], timestamps_ms])
                leftover = {}
            bars, market_params, leftover = mod.process_chunk(
                prices, quantities, timestamps_ms,
                bar_processor, market_params, recent, _update_and_adapt)

        elif bar_type == "renko":
            if leftover:
                prices         = np.concatenate([leftover["prices"],         prices])
                quantities     = np.concatenate([leftover["quantities"],     quantities])
                timestamps_ms  = np.concatenate([leftover["timestamps_ms"],  timestamps_ms])
                is_buyer_maker = np.concatenate([leftover["is_buyer_maker"], is_buyer_maker])
                leftover = {}
            bars, market_params, leftover = mod.process_chunk(
                prices, quantities, timestamps_ms, is_buyer_maker,
                bar_processor, market_params, recent, _update_and_adapt)

        else:  # volatility / range / hybrid
            # BUG-FIX 9: The 4th return value (leftover) is always {} for
            # volatility/range/hybrid — exhausted ticks are absorbed into
            # open_bar_data carry rather than returned as raw arrays.
            # We name it explicitly instead of using _ to make this contract
            # visible and catch any future implementation that changes it.
            bars, market_params, open_bar_data, _leftover = mod.process_chunk(
                prices, quantities, timestamps_ms, is_buyer_maker,
                bar_processor, market_params, recent,
                open_bar_data, _update_and_adapt)
            if _leftover:  # should always be empty — log if not
                logger.warning("Unexpected leftover from %s process_chunk: %d ticks",
                               bar_type, len(next(iter(_leftover.values()), [])))

        del prices, quantities, timestamps_ms, is_buyer_maker; gc.collect()

        if bars:
            if _write_bars(bars, output_csv, write_header):
                write_header = False
            total_bars += len(bars)
        del bars

        if (chunk_idx + 1) % 10 == 0:
            logger.info("  chunk %d — %d bars so far (%.1fs)",
                        chunk_idx+1, total_bars, time.time()-t0)

    logger.info("DONE: %d %s tick bars in %.1fs", total_bars, bar_type, time.time()-t0)
    return pd.read_csv(output_csv).to_dict("records") if total_bars else []


def _serialize_market_params(mp: dict) -> dict:
    result = {}
    for k, v in mp.items():
        if k in ("target_dollar_volume_history", "optimization_events"):
            result[k] = []
        elif isinstance(v, (np.integer,)):
            result[k] = int(v)
        elif isinstance(v, (np.floating,)):
            result[k] = float(v)
        elif isinstance(v, (int, float, str, bool)):
            result[k] = v
    return result


def process_tick_bars_multi(
    bar_type: str,
    tick_dir: str | Path,
    output_dir: str | Path = "data/processed_bars",
    exchange: str = "binance",
    symbol: str = "btc",
    file_pattern: str = "*.zip",
    no_resume: bool = False,
) -> int:
    """
    Generate tick-level bars from multiple monthly zip files.

    Files are sorted lexicographically (Binance names are YYYY-MM, so this
    is chronological).  EMA state, leftover tick carry, and open_bar_data
    are propagated across file boundaries so bar calibration is continuous.

    Each zip must contain exactly one CSV (Binance aggTrades format, no header).
    Calibration happens once from the first ANALYSIS_LOOKBACK_DAYS of the
    first file.  All subsequent files use the carried EMA state.

    Parameters
    ----------
    bar_type     : dollar / volume / volatility / range / renko / hybrid
    tick_dir     : Directory containing monthly .zip files
    output_dir   : Output directory for the bar CSV
    exchange     : Exchange label used in output filename
    symbol       : Symbol label used in output filename
    file_pattern : Glob pattern for zip files (default *.zip)
    no_resume    : If True, ignore any saved state and restart from scratch

    Returns
    -------
    int  Total number of bars written.
    """
    import importlib
    import zipfile

    tick_dir   = Path(tick_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_csv = str(output_dir / f"{exchange}_{symbol}_{bar_type}_tick_bars.csv")
    state_path = output_dir / f"{exchange}_{symbol}_{bar_type}_tick_resume.json"

    mod_map = {
        "dollar":     "bars.bar_types.tick_dollar_bars",
        "volume":     "bars.bar_types.tick_volume_bars",
        "volatility": "bars.bar_types.tick_volatility_bars",
        "range":      "bars.bar_types.tick_range_bars",
        "renko":      "bars.bar_types.tick_renko_bars",
        "hybrid":     "bars.bar_types.tick_hybrid_bars",
    }
    if bar_type not in mod_map:
        raise ValueError(f"Unknown bar type: {bar_type!r}. Available: {list(mod_map)}")

    zip_files = sorted(tick_dir.glob(file_pattern))
    if not zip_files:
        raise FileNotFoundError(
            f"No files matching {file_pattern!r} in {tick_dir}"
        )
    logger.info("Found %d zip files in %s", len(zip_files), tick_dir)

    mod           = importlib.import_module(mod_map[bar_type])
    BarClass      = get_bar_class(bar_type, source="tick")
    bar_processor = BarClass(exchange, symbol)
    recent        = deque(maxlen=MIN_BARS_FOR_QUALITY)
    t0            = time.time()

    market_params: dict = {}
    leftover: dict      = {}
    open_bar_data: dict = {}
    calibrated          = False
    total_bars          = 0
    write_header        = True
    resume_from         = 0

    # ── Resume: load saved state if present ───────────────────────────────────
    if not no_resume and state_path.exists():
        try:
            saved        = json.loads(state_path.read_text())
            resume_from  = saved.get("next_file_idx", 0)
            total_bars   = saved.get("total_bars", 0)
            write_header = saved.get("write_header", True)
            saved_mp     = saved.get("market_params", {})
            if saved_mp and resume_from > 0:
                market_params = saved_mp
                calibrated    = True
                logger.info(
                    "[RESUME] %s: picking up at file %d/%d (%d bars already written)",
                    bar_type, resume_from + 1, len(zip_files), total_bars,
                )
        except Exception as exc:
            logger.warning("Could not load resume state (%s) — starting fresh", exc)
            resume_from = 0; total_bars = 0; write_header = True

    # Tick-mode update: EMA adaptation only, NO aggressive optimization strategy
    def _tick_update(bp, mp, bar, rec):
        return _update_and_adapt(bp, mp, bar, rec, tick_mode=True)

    for file_idx, zip_path in enumerate(zip_files):
        if file_idx < resume_from:
            logger.info("[%d/%d] SKIPPING %s (already done)",
                        file_idx + 1, len(zip_files), zip_path.name)
            continue

        logger.info("[%d/%d] %s", file_idx + 1, len(zip_files), zip_path.name)
        file_bars     = 0
        ticks_in_file = 0
        t_file        = time.time()

        # Validate zip contains a CSV, then pass path directly — pd.read_csv
        # decompresses zips on-the-fly, avoiding a 2+ GB temp-file extraction.
        with zipfile.ZipFile(zip_path) as zf:
            csv_names = [n for n in zf.namelist() if n.endswith(".csv")]
            if not csv_names:
                logger.warning("  No CSV inside %s — skipping", zip_path.name)
                continue
        csv_path = str(zip_path)

        if not calibrated:
            logger.info("  Calibrating %s bars ...", bar_type)
            market_params = mod.calibrate(
                bar_processor, csv_path, _gather_calibration_data
            )
            calibrated = True
            logger.info(
                "  Calibration done — target_key=%.0f  bars/day=%.1f  alpha=%.3f",
                market_params.get("target_dollar_volume",
                    market_params.get("target_volume",
                    market_params.get("target_volatility",
                    market_params.get("target_range",
                    market_params.get("target_brick_size", 0))))),
                market_params.get("target_bars_per_day", 0),
                market_params.get("ema_alpha", 0),
            )

        for chunk_idx, (prices, quantities, timestamps_ms, is_buyer_maker) in \
                enumerate(_iter_csv_chunks(csv_path)):

            ticks_in_file += len(prices)
            if chunk_idx > 0 and chunk_idx % 5 == 0:
                elapsed = time.time() - t_file
                rate = ticks_in_file / max(elapsed, 1)
                logger.info(
                    "    chunk %d — %.0fM ticks, %d bars so far  (%.0fK ticks/s)",
                    chunk_idx + 1, ticks_in_file / 1e6, file_bars, rate / 1e3,
                )

            if bar_type == "dollar":
                if leftover:
                    prices         = np.concatenate([leftover["prices"],         prices])
                    quantities     = np.concatenate([leftover["quantities"],     quantities])
                    timestamps_ms  = np.concatenate([leftover["timestamps_ms"],  timestamps_ms])
                    is_buyer_maker = np.concatenate([leftover["is_buyer_maker"], is_buyer_maker])
                    leftover = {}
                bars, market_params, leftover = mod.process_chunk(
                    prices, quantities, timestamps_ms, is_buyer_maker,
                    bar_processor, market_params, recent, _tick_update)

            elif bar_type == "volume":
                if leftover:
                    prices        = np.concatenate([leftover["prices"],        prices])
                    quantities    = np.concatenate([leftover["quantities"],    quantities])
                    timestamps_ms = np.concatenate([leftover["timestamps_ms"], timestamps_ms])
                    leftover = {}
                bars, market_params, leftover = mod.process_chunk(
                    prices, quantities, timestamps_ms,
                    bar_processor, market_params, recent, _tick_update)

            elif bar_type == "renko":
                if leftover:
                    prices         = np.concatenate([leftover["prices"],         prices])
                    quantities     = np.concatenate([leftover["quantities"],     quantities])
                    timestamps_ms  = np.concatenate([leftover["timestamps_ms"],  timestamps_ms])
                    is_buyer_maker = np.concatenate([leftover["is_buyer_maker"], is_buyer_maker])
                    leftover = {}
                bars, market_params, leftover = mod.process_chunk(
                    prices, quantities, timestamps_ms, is_buyer_maker,
                    bar_processor, market_params, recent, _tick_update)

            else:  # volatility / range / hybrid
                bars, market_params, open_bar_data, _leftover = mod.process_chunk(
                    prices, quantities, timestamps_ms, is_buyer_maker,
                    bar_processor, market_params, recent,
                    open_bar_data, _tick_update)
                if _leftover:
                    logger.warning(
                        "Unexpected leftover from %s process_chunk: %d ticks",
                        bar_type, len(next(iter(_leftover.values()), [])),
                    )

            del prices, quantities, timestamps_ms, is_buyer_maker

            if bars:
                if _write_bars(bars, output_csv, write_header):
                    write_header = False
                file_bars  += len(bars)
                total_bars += len(bars)
            del bars

        logger.info(
            "  [%d/%d] %s -> %d bars  (cumulative %d, %.1fs total, %.1fs this file)",
            file_idx + 1, len(zip_files), zip_path.name,
            file_bars, total_bars, time.time() - t0, time.time() - t_file,
        )

        # Save resume checkpoint after each completed file
        try:
            state_path.write_text(json.dumps({
                "next_file_idx": file_idx + 1,
                "total_bars":    total_bars,
                "write_header":  write_header,
                "market_params": _serialize_market_params(market_params),
            }, indent=2))
        except Exception as exc:
            logger.warning("Could not save resume state: %s", exc)

        gc.collect()

    logger.info(
        "DONE: %d %s tick bars from %d files in %.1fs",
        total_bars, bar_type, len(zip_files), time.time() - t0,
    )
    if state_path.exists():
        state_path.unlink(missing_ok=True)
    return total_bars


def process_minute_bars(
    bar_type: str,
    minute_csv: str | Path,
    output_dir: str | Path = "data/processed_bars",
    exchange: str = "binance",
    symbol: str = "btc",
    resume: bool = True,
) -> List[Dict[str, Any]]:
    """
    Generate minute-level bars from a 1-minute OHLCV CSV.
    Mirrors bitpredict utils.py process_bar_data() exactly.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem       = f"{exchange}_{symbol}_{bar_type}_minute"
    bars_path  = output_dir / f"{stem}_bars.csv"
    state_path = output_dir / f"{stem}_state.json"

    state: Optional[Dict] = load_state(state_path) if resume else None
    start_date = None
    if state and state.get("last_processed_datetime"):
        import dateutil.parser
        start_date = dateutil.parser.parse(state["last_processed_datetime"])
        logger.info("Resuming %s from %s", stem, start_date)

    df = load_minute_csv(minute_csv, start_date=start_date)
    if df.empty:
        logger.info("No new minute data for %s.", stem); return []

    BarClass  = get_bar_class(bar_type, source="minute")
    processor = BarClass(exchange, symbol)

    if state and state.get("ema_state"):
        market_params: Dict = dict(state["ema_state"])
        logger.info("Restored EMA state from %s", state_path.name)
    else:
        lookback_rows = ANALYSIS_LOOKBACK_DAYS * 1_440
        calib_records = df_to_records(df.iloc[:lookback_rows])
        market_params = processor.analyze_market_history(calib_records)
        logger.info("Calibration complete on %d rows.", len(calib_records))

    if hasattr(processor,"previous_close") and market_params.get("previous_close"):
        processor.previous_close = float(market_params["previous_close"])
    if hasattr(processor,"renko_reference") and market_params.get("renko_reference"):
        processor.renko_reference = float(market_params["renko_reference"])

    current_bar_data: Dict = {}
    if state and state.get("current_bar_data"):
        current_bar_data = state["current_bar_data"]

    all_bars: List[Dict] = []
    recent   = deque(maxlen=MIN_BARS_FOR_QUALITY)
    last_dt  = start_date

    # BUG-FIX 16: Determine how many rows were used for calibration so we can skip
    # them in the production loop. Without this skip, calibration data is processed
    # twice — once for parameter estimation and once as production bars — introducing
    # look-ahead bias (the EMA target was estimated from the very data it then uses).
    # On resume (state loaded) no calibration was done this run, so skip_rows = 0.
    if state and state.get("ema_state"):
        calibration_skip_rows = 0  # resumed — no calibration done this run
    else:
        calibration_skip_rows = ANALYSIS_LOOKBACK_DAYS * 1_440
    rows_processed = 0

    for row in df.itertuples(index=False):
        rows_processed += 1
        if rows_processed <= calibration_skip_rows:
            # Skip rows that were used only for calibration.
            # Still update previous_close / renko_reference state so
            # the first production bar starts with correct context.
            if hasattr(processor, "previous_close"):
                processor.previous_close = float(row.close)
            last_dt = row.datetime
            continue
        md = {"datetime":row.datetime,"open":float(row.open),"high":float(row.high),
              "low":float(row.low),"close":float(row.close),"volume":float(row.volume)}
        if any(v<=0 for v in (md["open"],md["high"],md["low"],md["close"])):
            last_dt = md["datetime"]; continue

        current_bar_data = processor.accumulate_bar_data(current_bar_data, md)

        if processor.should_create_bar(md, current_bar_data, market_params):
            bar = processor.finalize_bar(current_bar_data, market_params)
            all_bars.append(bar); recent.append(bar)
            market_params = _update_and_adapt(processor, market_params, bar, recent)
            if hasattr(processor,"previous_close"):
                market_params["previous_close"] = processor.previous_close
            if hasattr(processor,"renko_reference"):
                market_params["renko_reference"] = processor.renko_reference
            current_bar_data = {}
        last_dt = md["datetime"]

    if all_bars:
        save_bars_csv(all_bars, bars_path)
        logger.info("Created %d bars -> %s", len(all_bars), bars_path.name)
    else:
        logger.info("No new bars for %s.", stem)

    save_state({"last_processed_datetime":str(last_dt),
                "current_bar_data":current_bar_data,
                "ema_state":market_params}, state_path)
    return all_bars
