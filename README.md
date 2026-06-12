# Information Bars: A Comparative ML Study

A quantitative finance research framework comparing **information-driven bars** (dollar, volume, volatility, hybrid, range, renko) against **calendar-time bars** (1h, 4h, 6h, 8h, 12h) for directional price forecasting on BTC/USDT.

## Research Objective

Do information bars improve ML-based directional forecasting relative to calendar bars? This repository provides a reproducible pipeline to measure the difference across four classifiers and two feature modes, with methodologically rigorous out-of-sample evaluation.

## Methodology

### Bar Construction

Six information bar types, each constructed from both sources:

| Bar Type | Closure Criterion | Source |
|----------|-------------------|--------|
| Dollar | Accumulated dollar volume ≥ EMA target | 1-min OHLCV or tick |
| Volume | Accumulated quantity ≥ EMA target | 1-min OHLCV or tick |
| Volatility | Accumulated close-to-close % vol ≥ EMA target | 1-min OHLCV or tick |
| Range | Accumulated (H−L)/C ≥ EMA target | 1-min OHLCV only |
| Renko | Brick displacement ≥ EMA target | 1-min OHLCV only |
| Hybrid | Dollar OR volatility threshold (first hit) | 1-min OHLCV or tick |

All bar types use an adaptive EMA target that self-calibrates on the first 14 days of data and continuously re-adapts via a bidirectional EMA update rule.

### Labeling

**Binary forward-return labels** with a 3-calendar-day holding period:

```
label = +1  if  log(close[t + 3 days] / close[t]) >= 0
label = -1  otherwise
```

This fixed calendar horizon is bar-type-agnostic, enabling fair cross-bar comparison. See `mlfinlab/labeling/binary_labeling.py`.

### Feature Engineering

**Unified mode** (primary table): 28 stationary OHLCV-derived features identical for every bar type.
- Technical: RSI(14), normalised MACD, Bollinger bandwidth/pct_b, NATR, VWAP deviation, z-score, fractionally differenced log-close
- Microstructure: HL spread, body ratio, shadows, log-volume, lagged returns (lag 1–5), rolling volatility (5/10/20), Corwin-Schultz spread, autocorrelation

**Native mode** (ablation): unified base + bar-type-specific columns (duration, imbalance, fractionally differenced bar size).

Fractional differencing order *d* is selected per dataset via the minimum *d* that achieves ADF stationarity at 1% (FFD, de Prado 2018 Ch.5).

### Validation

Walk-forward cross-validation (5 splits, expanding window) with purging and embargo prevents look-ahead bias:
- **Purge**: removes training events whose holding period overlaps the test window
- **Embargo**: removes the `embargo_pct × n_test` events immediately before each test fold

Combinatorial Purged Cross-Validation (CPCV, N=6, k=2) generates C(6,2)=15 path combinations for the Deflated Sharpe Ratio.

### Classifiers

Random Forest (500 trees), Gradient Boosting (300 trees), SVM (RBF with StandardScaler), XGBoost — all with `random_state=42` for reproducibility.

### Backtest

Annualisation uses actual bar spacing (`365.25 × 24 × 3600 / avg_bar_seconds`) — correct for 24/7 BTC. Binance fee: 0.04% per side. Metrics: Sharpe, Sortino, Calmar, Max Drawdown, Win Rate, Profit Factor, Total Return.

## Data

| Dataset | Format | Path |
|---------|--------|------|
| Tick (aggTrades) | Monthly zip CSVs | `D:\Tick_data\` |
| 1-minute OHLCV | Single CSV | `D:\time_data\binance_btc_1minute_ohlcv_bars_2020-2025.csv` |

Binance BTCUSDT, January 2020 – December 2025. Tick format: `agg_trade_id, price, quantity, first_trade_id, last_trade_id, transact_time, is_buyer_maker` (no header row in raw files — handled automatically).

## Repository Structure

```
Information_Bars-main/
├── bars/
│   ├── bar_types/
│   │   ├── base.py               Adaptive EMA base class
│   │   ├── dollar_bars.py        Dollar bars (minute)
│   │   ├── tick_dollar_bars.py   Dollar bars (tick)
│   │   ├── volume_bars.py        Volume bars (minute)
│   │   ├── tick_volume_bars.py   Volume bars (tick)
│   │   ├── volatility_bars.py    Volatility bars (minute)
│   │   ├── tick_volatility_bars.py
│   │   ├── range_bars.py         Range bars (minute)
│   │   ├── tick_range_bars.py    Range bars (tick)
│   │   ├── renko_bars.py         Renko bars (minute)
│   │   ├── tick_renko_bars.py    Renko bars (tick)
│   │   ├── hybrid_bars.py        Hybrid bars (minute)
│   │   └── tick_hybrid_bars.py   Hybrid bars (tick)
│   ├── processor.py              Chunked streaming pipeline (minute + tick)
│   └── compare.py                Bar-type comparison utilities
├── mlfinlab/
│   ├── labeling/
│   │   ├── binary_labeling.py    Binary forward-return labels (NEW)
│   │   └── triple_barrier.py     Original triple-barrier (kept for reference)
│   ├── features/
│   │   ├── technical.py          RSI, MACD, Bollinger, ATR, VWAP, z-score
│   │   ├── microstructural.py    Corwin-Schultz, Amihud, Kyle, Roll, bar features
│   │   ├── fractional_diff.py    FFD, find_min_d
│   │   └── sample_weights.py     Sparse concurrency weights, time-decay
│   ├── models/
│   │   ├── learner.py            RF, GB, SVM, XGB + WF/CPCV training
│   │   └── cv.py                 WalkForwardCV, CPCV, compute_deflated_sharpe
│   ├── signals/
│   │   └── generator.py          Confidence-threshold signal + fractional Kelly
│   ├── backtest/
│   │   └── engine.py             Trade simulation, Sharpe/Sortino/MDD/DSR
│   ├── reporting/
│   │   └── report.py             CSV/Markdown/LaTeX comparison tables
│   └── main.py                   Full pipeline orchestrator (6 stages)
├── common/
│   ├── constants.py              All magic numbers centralised
│   ├── logging.py                Named logger factory
│   └── data_loader.py            CSV I/O utilities
├── data/
│   └── processed_bars/           Output bar CSVs (generated)
├── config/                       YAML configuration files
├── requirements.txt
├── AUDIT_REPORT.md               Full audit findings and fixes
└── README.md
```

## Quick Start

### 1. Install

```bash
pip install -r requirements.txt
```

### 2. Generate Bars

```python
from bars.processor import process_minute_bars, process_tick_bars

# Minute bars (fast, approximate dollar volume)
process_minute_bars(
    bar_type   = "dollar",
    minute_csv = r"D:\time_data\binance_btc_1minute_ohlcv_bars_2020-2025.csv",
    output_dir = "data/processed_bars",
)

# Tick bars (exact, slower — streams 130M rows in ~1-minute chunks)
process_tick_bars(
    bar_type   = "dollar",
    tick_csv   = r"D:\Tick_data\BTCUSDT-aggTrades-2020-01.csv",
    output_dir = "data/processed_bars",
)
```

### 3. Run the ML Pipeline

```bash
# Primary comparison (unified features, all bar types)
python mlfinlab/main.py

# Ablation study (native features)
python mlfinlab/main.py --feature-mode native

# Single bar type
python mlfinlab/main.py --bar-type dollar

# Skip CPCV for faster iteration
python mlfinlab/main.py --no-cpcv

# Dry run (no file output)
python mlfinlab/main.py --no-save --synthetic
```

### 4. Output

Results are written to `mlfinlab/outputs/`:
- `cross_bar_summary__{timestamp}.csv` — main comparison table
- `cross_bar_summary__{timestamp}.md` — Markdown version
- `cross_bar_summary__{timestamp}.tex` — LaTeX table (ready for paper)
- `cross_bar_detail__{timestamp}.csv` — per-classifier breakdown

## Configuration

Key parameters in `mlfinlab/main.py CFG` dict:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `num_days` | 3.0 | Forward holding period (calendar days) |
| `min_ret` | 0.0 | Min absolute return to keep event (0 = keep all) |
| `cv_n_splits` | 5 | Walk-forward folds |
| `embargo_pct` | 0.01 | Embargo fraction of test window |
| `confidence_threshold` | 0.55 | Min model confidence to trade |
| `kelly_fraction` | 0.25 | Quarter Kelly bet sizing |
| `trading_fee_pct` | 0.0004 | 0.04% per side (Binance maker) |

## Reproducibility

- All random seeds: `random_state=42`
- Deterministic bar calibration: `np.random.default_rng(seed=42)`
- FFD: deterministic for given d_range/step/threshold
- Data: Binance public aggTrade data (archival, permanent)

## References

- de Prado, M. L. (2018). *Advances in Financial Machine Learning*. Wiley. Ch. 2–5, 7, 10, 12.
- Bailey, D. H., Borwein, J., Lopez de Prado, M., & Zhu, Q. J. (2015). The Probability of Backtest Overfitting. *Journal of Computational Finance*, 20(4).
- Corwin, S. A., & Schultz, P. (2012). A Simple Way to Estimate Bid-Ask Spreads from Daily High and Low Prices. *Journal of Finance*, 67(2), 719–760.
- Kelly, J. L. (1956). A new interpretation of information rate. *Bell System Technical Journal*, 35(4), 917–926.
