"""Confidence-threshold sweep for the trading backtest.

Re-runs ONLY the signal-generation + backtest stages from SAVED predictions
(no retraining), across a range of confidence thresholds. Demonstrates that
the catastrophic returns of the naive (0.55) backtest are a transaction-cost /
overtrading artefact: raising the threshold collapses trade count and recovers
returns. Uses the exact pipeline functions so results match the main run.

Usage:
    python -m mlfinlab.threshold_sweep <dataset_stem> <run_id> [thresholds...]
e.g.
    python -m mlfinlab.threshold_sweep binance_btc_dollar_tick_bars 20260615_105727
"""
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mlfinlab.signals.generator import generate_signals
from mlfinlab.backtest.engine import run as backtest_run

OUT = ROOT / "mlfinlab" / "outputs"
BARS = ROOT / "data" / "processed_bars"
CLASSIFIERS = ["random_forest", "gradient_boost", "svm", "xgboost"]


def _load_bars(stem: str) -> pd.DataFrame:
    # stem e.g. binance_btc_dollar_tick_bars  -> data/processed_bars/<stem>.csv
    df = pd.read_csv(BARS / f"{stem}.csv")
    df["datetime"] = pd.to_datetime(df["datetime"], utc=True, format="mixed")
    return df.set_index("datetime").sort_index()


def _meta(stem: str) -> dict:
    src = "tick" if "tick" in stem else "minute"
    bt = stem.replace("binance_btc_", "").replace(f"_{src}_bars", "").replace("_bars", "")
    return {"bar_type": bt, "source": src, "bar_class": "information"}


def sweep(stem: str, run_id: str, thresholds):
    bars = _load_bars(stem)
    ml = pd.read_csv(OUT / f"{stem}__labeling_unified__{run_id}.csv", index_col=0)
    ml.index = pd.to_datetime(ml.index, utc=True, format="mixed")
    if "t1" in ml.columns:
        ml["t1"] = pd.to_datetime(ml["t1"], utc=True, errors="coerce", format="mixed")
    meta = _meta(stem)

    print(f"\n{'='*92}\n{stem}   run {run_id}   bars={len(bars)}\n{'='*92}")
    print(f"{'clf':<15}{'thresh':>7}{'n_trades':>10}{'tot_ret%':>11}{'sharpe':>9}{'maxDD%':>9}")
    for clf in CLASSIFIERS:
        pred_path = OUT / f"{stem}__{clf}__predictions__{run_id}.csv"
        if not pred_path.exists():
            continue
        preds = pd.read_csv(pred_path, index_col=0)
        preds.index = pd.to_datetime(preds.index, utc=True, format="mixed")
        for th in thresholds:
            sigs = generate_signals(preds, confidence_threshold=th,
                                    kelly_fraction=0.25, max_bet_size=0.20)
            m = backtest_run(signals=sigs, bars=bars, ml_frame=ml, meta=meta,
                             fee_pct=0.0004, initial_cap=10_000.0)
            print(f"{clf:<15}{th:>7.2f}{m.get('n_trades',0):>10}"
                  f"{m.get('total_return',float('nan'))*100:>11.2f}"
                  f"{m.get('sharpe_ratio',float('nan')):>9.2f}"
                  f"{m.get('max_drawdown',float('nan'))*100:>9.2f}")


if __name__ == "__main__":
    stem = sys.argv[1]
    run_id = sys.argv[2]
    ths = [float(x) for x in sys.argv[3:]] or [0.55, 0.60, 0.65, 0.70, 0.75]
    sweep(stem, run_id, ths)
