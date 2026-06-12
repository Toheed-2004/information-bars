"""Matched-frequency comparison for ALL 6 bar types.

For each bar type: coarsen the tick bars (aggregate k consecutive bars,
phase-averaged) so the tick series has ~the minute pipeline's bar count,
then compare minute vs matched-tick vs the prescribed calendar baseline
on the de Prado criteria. Isolates frequency; uses the real bars as built.
"""
import pandas as pd, numpy as np
from scipy.stats import kurtosis, skew, jarque_bera
from statsmodels.stats.diagnostic import acorr_ljungbox

PB = "data/processed_bars"
CAL = {"dollar": "1h", "hybrid": "1h", "volume": "4h",
       "volatility": "6h", "range": "8h", "renko": "8h"}

def rets(path):
    c = pd.read_csv(path)["close"].astype(float).values
    r = np.diff(np.log(c))
    return r[np.isfinite(r)]

def vr(r, q):
    rq = np.convolve(r, np.ones(q), mode="valid")
    return np.var(rq, ddof=1) / (q * np.var(r, ddof=1))

def metrics(r):
    return dict(
        kurt=kurtosis(r), ac1=np.corrcoef(r[:-1], r[1:])[0, 1],
        jb=jarque_bera(r)[0],
        lb=acorr_ljungbox(r, lags=[10], return_df=True)["lb_pvalue"].values[0],
        vr4=abs(vr(r, 4) - 1), vr8=abs(vr(r, 8) - 1),
    )

def phaseavg(r_all, k):
    per = []
    for phase in range(k):
        rr = r_all[phase:]
        nblk = len(rr) // k
        if nblk < 200:
            continue
        per.append(metrics(rr[:nblk * k].reshape(nblk, k).sum(axis=1)))
    return {kk: float(np.mean([p[kk] for p in per])) for kk in per[0]}

KEYS = ["kurt", "ac1", "jb", "lb", "vr4", "vr8"]
LOWER = {"kurt": 1, "ac1": 1, "jb": 1, "lb": 0, "vr4": 1, "vr8": 1}

summary = []
for bt, cal_tf in CAL.items():
    rm = rets(f"{PB}/binance_btc_{bt}_minute_bars.csv")
    rt = rets(f"{PB}/binance_btc_{bt}_tick_bars.csv")
    rc = rets(f"{PB}/binance_btc_{cal_tf}.csv")
    k = max(1, round(len(rt) / len(rm)))
    rows = {
        "minute": metrics(rm),
        f"tick_matched(1:{k})": phaseavg(rt, k) if k > 1 else metrics(rt),
        f"calendar_{cal_tf}": metrics(rc),
    }
    df = pd.DataFrame(rows).T
    tick_label = [i for i in df.index if i.startswith("tick")][0]
    wins = 0
    winners = {}
    for col in KEYS:
        vals = df[col].abs() if col in ("kurt", "ac1") else df[col]
        w = vals.idxmin() if LOWER[col] else vals.idxmax()
        winners[col] = ("TICK" if w == tick_label else
                        "min" if w == "minute" else "cal")
        if w == tick_label:
            wins += 1
    print("=" * 100)
    print(f"{bt.upper()}  (tick {len(rt)} bars coarsened 1:{k} -> ~{len(rt)//k}; "
          f"minute {len(rm)}; calendar {cal_tf} {len(rc)})")
    pd.set_option("display.width", 200, "display.float_format", lambda x: f"{x:.4f}")
    print(df[KEYS].to_string())
    print(f"  winners: {winners}   -->  matched tick wins {wins}/6")
    summary.append((bt, k, wins, winners))

print("\n" + "=" * 100)
print("SUMMARY — matched-frequency tick wins per bar type (out of 6 criteria):")
for bt, k, wins, winners in summary:
    detail = " ".join(f"{c}:{w}" for c, w in winners.items())
    print(f"  {bt:11s} (1:{k:2d})  {wins}/6   {detail}")
