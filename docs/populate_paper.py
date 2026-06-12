"""
populate_paper.py — Reads all pipeline result files and populates the
LaTeX research paper with actual values, replacing \\textit{pending} placeholders.

Run after:
  1.  mlfinlab/main.py finishes  -> mlfinlab/outputs/cross_bar_summary__*.csv
  2.  bars/compare.py finishes   -> data/comparison_results/*/comparison_stats.txt
                                    (optional — only needed for DE section tables)

Usage:
    python docs/populate_paper.py [--run-id YYYYMMDD_HHMMSS] [--merge-run-id YYYYMMDD_HHMMSS]

    --run-id        Primary run (default: latest cross_bar_summary_*.csv).
    --merge-run-id  Secondary run to merge in (e.g., tick-only run). Rows from
                    this run supplement the primary; duplicate (bar_type, source,
                    classifier) rows in the primary are replaced.
"""

import argparse
import re
import sys
from pathlib import Path

import pandas as pd
import numpy as np

REPO = Path(__file__).resolve().parent.parent
OUTPUTS = REPO / "mlfinlab" / "outputs"
COMPARE = REPO / "data" / "comparison_results"
PAPER = Path(r"D:\bars_paper\main.tex")

# ── Display mappings ──────────────────────────────────────────────────────────

# Maps (bar_type, source) → LaTeX display string for tables
_BAR_DISPLAY = {
    ("12h",        "calendar"): r"12h (cal.)",
    ("8h",         "calendar"): r"8h (cal.)",
    ("6h",         "calendar"): r"6h (cal.)",
    ("4h",         "calendar"): r"4h (cal.)",
    ("1h",         "calendar"): r"1h (cal.)",
    ("dollar",     "minute"):   r"Dollar (min)",
    ("volume",     "minute"):   r"Volume (min)",
    ("volatility", "minute"):   r"Volatility (min)",
    ("range",      "minute"):   r"Range (min)",
    ("renko",      "minute"):   r"Renko (min)",
    ("hybrid",     "minute"):   r"Hybrid (min)",
    ("dollar",     "tick"):     r"Dollar (tick)",
    ("volume",     "tick"):     r"Volume (tick)",
    ("volatility", "tick"):     r"Volatility (tick)",
    ("range",      "tick"):     r"Range (tick)",
    ("renko",      "tick"):     r"Renko (tick)",
    ("hybrid",     "tick"):     r"Hybrid (tick)",
}

# Canonical ordering for tables (calendar first, then minute info, then tick info)
_BAR_ORDER = [
    ("12h",        "calendar"),
    ("8h",         "calendar"),
    ("6h",         "calendar"),
    ("4h",         "calendar"),
    ("1h",         "calendar"),
    ("dollar",     "minute"),
    ("volume",     "minute"),
    ("volatility", "minute"),
    ("range",      "minute"),
    ("renko",      "minute"),
    ("hybrid",     "minute"),
    ("dollar",     "tick"),
    ("volume",     "tick"),
    ("volatility", "tick"),
    ("range",      "tick"),
    ("renko",      "tick"),
    ("hybrid",     "tick"),
]

_CLF_DISPLAY = {
    "random_forest":  "RF",
    "gradient_boost": "GB",
    "svm":            "SVM",
}
_CLF_ORDER = ["random_forest", "gradient_boost", "svm"]

# Source abbreviations
_SRC_ABBREV = {"calendar": "cal", "minute": "min", "tick": "tick"}


# ── Helpers ───────────────────────────────────────────────────────────────────

def _fmt(v, d=4):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return r"\textit{n/a}"
    if isinstance(v, float):
        return f"{v:.{d}f}"
    return str(v)


def _pct(v, d=2):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return r"\textit{n/a}"
    sign = "+" if v >= 0 else ""
    return f"{sign}{v:.{d}f}\\%"


def _latest_run_id():
    # Prefer detail CSVs; fall back to summary
    for pattern in ("cross_bar_detail__*.csv", "cross_bar_summary__*.csv"):
        csvs = sorted(OUTPUTS.glob(pattern), reverse=True)
        if csvs:
            return csvs[0].stem.split("__")[1]
    sys.exit("No cross_bar_detail/summary CSV found in mlfinlab/outputs/")


def _safe_get(row, *keys):
    for k in keys:
        v = row.get(k, np.nan)
        if v is not None and not (isinstance(v, float) and np.isnan(v)):
            try:
                return float(v)
            except (TypeError, ValueError):
                continue
    return np.nan


# ── Load ML results ───────────────────────────────────────────────────────────

# Classifiers reported in the paper. Runs may additionally contain xgboost
# (trained only when the package is installed), but including it for some
# sources and not others would make the best-classifier comparison
# asymmetric (best-of-4 vs best-of-3). Restrict to the common set.
_PAPER_CLASSIFIERS = {"random_forest", "gradient_boost", "svm"}


def load_ml_detail(run_id: str, merge_run_id: str = None) -> pd.DataFrame:
    def _load_one(rid):
        for stem in ("cross_bar_detail", "cross_bar_summary"):
            p = OUTPUTS / f"{stem}__{rid}.csv"
            if p.exists():
                df = pd.read_csv(p)
                n_raw = len(df)
                if "classifier" in df.columns:
                    df = df[df["classifier"].isin(_PAPER_CLASSIFIERS)]
                    if len(df) < n_raw:
                        print(f"  [filter] dropped {n_raw - len(df)} rows from "
                              f"classifiers outside {sorted(_PAPER_CLASSIFIERS)}")
                print(f"  Loaded {p.name}  ({len(df)} rows)")
                return df
        print(f"  [WARN] No cross_bar_detail/summary CSV for run_id={rid}")
        return pd.DataFrame()

    primary = _load_one(run_id)
    if merge_run_id:
        secondary = _load_one(merge_run_id)
        if not secondary.empty and not primary.empty:
            key_cols = ["bar_type", "source", "classifier"]
            # Drop primary rows that appear in secondary (secondary wins)
            sec_keys = set(zip(secondary["bar_type"], secondary["source"], secondary["classifier"]))
            primary = primary[~primary.apply(
                lambda r: (r["bar_type"], r["source"], r["classifier"]) in sec_keys, axis=1
            )]
            merged = pd.concat([primary, secondary], ignore_index=True)
            print(f"  Merged: {len(merged)} rows total")
            return merged
        return primary if secondary.empty else secondary
    return primary


# ── Load compare_bars results ─────────────────────────────────────────────────

_FLOAT_RE = re.compile(r"[-+]?\d+\.?\d*(?:[eE][-+]?\d+)?")


def _parse_stats_txt(path: Path) -> dict:
    """Parse a comparison_stats.txt into dict of metric -> (val_minute, val_tick, val_time|None)."""
    out = {}
    if not path.exists():
        return out
    text = path.read_text(encoding="utf-8", errors="replace")

    def _extract(label):
        # Capture up to 3 numeric columns (minute, tick, optional time-bar).
        # Negative lookahead (?!\s+ideal) prevents capturing the "0 ideal"
        # annotation that appears after 2-column metric lines.
        pat = re.compile(
            rf"^\s*{re.escape(label)}\s+([-\d.e+]+)\s+([-\d.e+]+)"
            rf"(?:\s+([-\d.e+]+)(?!\s+ideal))?",
            re.MULTILINE,
        )
        m = pat.search(text)
        if m:
            try:
                va = float(m.group(1))
                vb = float(m.group(2))
                vc = float(m.group(3)) if m.group(3) else None
                return va, vb, vc
            except (ValueError, TypeError):
                return None, None, None
        return None, None, None

    metrics = [
        "Bar size CV", "Shannon entropy", "Excess kurtosis", "Skewness",
        "Autocorr lag-1", "Autocorr lag-2", "Autocorr lag-5",
        "Ljung-Box p (10 lags)", "Ljung-Box p (20 lags)",
        "VR(q= 2)", "VR(q= 4)", "VR(q= 8)", "VR(q=16)",
        "ADF p-value", "KPSS p-value", "ARCH-LM p",
        "BDS dim=2 p", "BDS dim=3 p",
        "Bar count", "Bars / day (mean)", "Timeout bar % (est)", "Duration CV",
        "Jarque-Bera stat", "Jarque-Bera p",
    ]
    for m in metrics:
        out[m] = _extract(m)
    return out


def load_compare_stats() -> dict:
    results = {}
    for bar_type in ["dollar", "volume", "volatility", "range", "renko", "hybrid"]:
        txt = COMPARE / bar_type / "comparison_stats.txt"
        d = _parse_stats_txt(txt)
        results[bar_type] = d
        n = sum(1 for v in d.values() if v[0] is not None)
        if n:
            print(f"  {bar_type}: {n} metrics loaded from comparison_stats.txt")
    return results


# ── LaTeX table generation ────────────────────────────────────────────────────

def _get(stats, key, idx):
    """Extract one value from a 3-tuple in stats dict. idx: 0=minute, 1=tick, 2=time."""
    tup = stats.get(key, (None, None, None))
    if tup is None or len(tup) <= idx:
        return None
    v = tup[idx]
    return v if v is not None and not (isinstance(v, float) and np.isnan(v)) else None


def _winner_cell(va, vb, lower: bool, d=4):
    """Return (cell_a, cell_b) LaTeX strings with winner bolded."""
    if va is None or vb is None:
        sa = r"\textit{pend}" if va is None else _fmt(va, d)
        sb = r"\textit{pend}" if vb is None else _fmt(vb, d)
        return sa, sb
    if lower:
        win_a = abs(va) <= abs(vb)
    else:
        win_a = va >= vb
    sa, sb = _fmt(va, d), _fmt(vb, d)
    if win_a:
        return rf"\textbf{{{sa}}}", sb
    else:
        return sa, rf"\textbf{{{sb}}}"


def make_stats_table(bar_type: str, stats: dict) -> str:
    """Generate LaTeX tabular body rows for a minute-vs-tick stats table."""
    lines = []

    def row(display_metric, key, lower=True, d=4):
        va, vb = stats.get(key, (None, None))
        sa, sb = _winner_cell(va, vb, lower=lower, d=d)
        if va is None and vb is None:
            winner = "---"
        elif va is None or vb is None:
            winner = "---"
        else:
            if lower:
                winner = "Minute" if abs(va) <= abs(vb) else "Tick"
            else:
                winner = "Minute" if va >= vb else "Tick"
        lines.append(f"{display_metric} & {sa} & {sb} & {winner} \\\\")

    row("Bar size CV",       "Bar size CV",            lower=True)
    row("Shannon entropy",   "Shannon entropy",         lower=False)
    row("Excess kurtosis",   "Excess kurtosis",         lower=True)
    row("Skewness",          "Skewness",                lower=True)
    row("AC(1)",             "Autocorr lag-1",          lower=True)
    row("AC(2)",             "Autocorr lag-2",          lower=True)
    row("AC(5)",             "Autocorr lag-5",          lower=True)
    row("LB(10) $p$",        "Ljung-Box p (10 lags)",   lower=False)
    row("LB(20) $p$",        "Ljung-Box p (20 lags)",   lower=False)
    row("VR(2)",             "VR(q= 2)",                lower=True)
    row("VR(4)",             "VR(q= 4)",                lower=True)
    row("VR(8)",             "VR(q= 8)",                lower=True)
    row("VR(16)",            "VR(q=16)",                lower=True)
    row("ADF $p$",           "ADF p-value",             lower=False)
    row("KPSS $p$",          "KPSS p-value",            lower=False)
    row("ARCH-LM $p$",       "ARCH-LM p",               lower=False)
    row("BDS($m$=2) $p$",    "BDS dim=2 p",             lower=False)
    row("BDS($m$=3) $p$",    "BDS dim=3 p",             lower=False)
    row("Bars/day",          "Bars / day (mean)",       lower=False)
    row("Timeout \\%",       "Timeout bar % (est)",     lower=True)
    row("Duration CV",       "Duration CV",             lower=False)
    return "\n".join(lines)


def make_scorecard_table(compare: dict) -> str:
    """
    Generate LaTeX tabular body rows for tab:scorecard.
    Columns: Bar, Pipe., |Kurt|, JB, LB p, |VR(4)-1|, |AC1|, CV, Entr., TO%
    Three rows per bar type: Min., Tick, Time (if available).
    """
    _BAR_TYPES_SC = ["dollar", "volume", "volatility", "range", "renko", "hybrid"]
    _DISPLAY_SC   = ["Dollar", "Volume", "Volat.", "Range", "Renko", "Hybrid"]

    def _fv(v, d=3):
        if v is None:
            return r"\textit{n/a}"
        return f"{v:.{d}f}"

    def _bold_min3(vals, lower=True):
        """Bold the winner across up to 3 values. Returns list of formatted strings."""
        filtered = [(i, v) for i, v in enumerate(vals) if v is not None]
        if len(filtered) < 2:
            return [_fv(v) for v in vals]
        if lower:
            best_i = min(filtered, key=lambda x: abs(x[1]))[0]
        else:
            best_i = max(filtered, key=lambda x: x[1])[0]
        out = []
        for i, v in enumerate(vals):
            s = _fv(v)
            out.append(rf"\textbf{{{s}}}" if i == best_i else s)
        return out

    lines = []
    for bt, disp in zip(_BAR_TYPES_SC, _DISPLAY_SC):
        stats = compare.get(bt, {})

        # Extract values: (minute, tick, time)
        kurt_abs = [
            abs(_get(stats, "Excess kurtosis", 0)) if _get(stats, "Excess kurtosis", 0) is not None else None,
            abs(_get(stats, "Excess kurtosis", 1)) if _get(stats, "Excess kurtosis", 1) is not None else None,
            abs(_get(stats, "Excess kurtosis", 2)) if _get(stats, "Excess kurtosis", 2) is not None else None,
        ]
        jb = [_get(stats, "Jarque-Bera stat", i) for i in range(3)]
        lb = [_get(stats, "Ljung-Box p (10 lags)", i) for i in range(3)]
        vr4 = [
            abs(_get(stats, "VR(q= 4)", 0) - 1) if _get(stats, "VR(q= 4)", 0) is not None else None,
            abs(_get(stats, "VR(q= 4)", 1) - 1) if _get(stats, "VR(q= 4)", 1) is not None else None,
            abs(_get(stats, "VR(q= 4)", 2) - 1) if _get(stats, "VR(q= 4)", 2) is not None else None,
        ]
        ac1 = [
            abs(_get(stats, "Autocorr lag-1", 0)) if _get(stats, "Autocorr lag-1", 0) is not None else None,
            abs(_get(stats, "Autocorr lag-1", 1)) if _get(stats, "Autocorr lag-1", 1) is not None else None,
            abs(_get(stats, "Autocorr lag-1", 2)) if _get(stats, "Autocorr lag-1", 2) is not None else None,
        ]
        cv  = [_get(stats, "Bar size CV", i) for i in range(3)]
        ent = [_get(stats, "Shannon entropy", i) for i in range(3)]
        to  = [_get(stats, "Timeout bar % (est)", i) for i in range(3)]

        pipes = ["Min.", "Tick", "Time"]
        pipe_vals = [
            (kurt_abs[0], jb[0], lb[0], vr4[0], ac1[0], cv[0],  ent[0], to[0]),
            (kurt_abs[1], jb[1], lb[1], vr4[1], ac1[1], cv[1],  ent[1], to[1]),
            (kurt_abs[2], jb[2], lb[2], vr4[2], ac1[2], None,   None,   None),  # time: no CV/Ent/TO
        ]

        # Bold winners across the three rows for each column
        kurt_b = _bold_min3([v[0] for v in pipe_vals], lower=True)
        jb_b   = _bold_min3([v[1] for v in pipe_vals], lower=True)
        lb_b   = _bold_min3([v[2] for v in pipe_vals], lower=False)
        vr4_b  = _bold_min3([v[3] for v in pipe_vals], lower=True)
        ac1_b  = _bold_min3([v[4] for v in pipe_vals], lower=True)
        cv_b   = _bold_min3([v[5] for v in pipe_vals[:2]], lower=True) + [r"\textit{n/a}"]
        ent_b  = _bold_min3([v[6] for v in pipe_vals[:2]], lower=False) + [r"\textit{n/a}"]
        to_b   = _bold_min3([v[7] for v in pipe_vals[:2]], lower=True) + [r"\textit{n/a}"]

        for i, pipe in enumerate(pipes):
            bar_cell = rf"\multirow{{3}}{{*}}{{{disp}}}" if i == 0 else ""
            lines.append(
                f"{bar_cell} & {pipe} & {kurt_b[i]} & {jb_b[i]} & {lb_b[i]} & "
                f"{vr4_b[i]} & {ac1_b[i]} & {cv_b[i]} & {ent_b[i]} & {to_b[i]} \\\\"
            )
        lines.append(r"\addlinespace[2pt]")
        lines.append(r"\cmidrule(l){2-10}")

    # Remove trailing cmidrule
    if lines and lines[-1] == r"\cmidrule(l){2-10}":
        lines.pop()
    if lines and lines[-1] == r"\addlinespace[2pt]":
        lines.pop()

    return "\n".join(lines)


def make_ml_results_table(detail: pd.DataFrame) -> str:
    """
    Generate rows for tab:ml_results.
    Shows best-classifier per bar type (by AUC-ROC), with group headers.
    Columns: Bar Type, Pipe., Best CLF, AUC, Acc., Sharpe, N
    """
    if detail.empty:
        return "% No ML results available.\n"

    lines = []

    def _best_for(bt, src):
        grp = detail[(detail["bar_type"] == bt) & (detail["source"] == src)]
        if grp.empty:
            return None
        grp = grp.copy()
        grp["_auc"] = grp.apply(lambda r: _safe_get(r, "auc_roc"), axis=1)
        return grp.loc[grp["_auc"].idxmax()]

    _CAL_BARS = [("12h","calendar"),("8h","calendar"),("6h","calendar"),
                 ("4h","calendar"),("1h","calendar")]
    _MIN_BARS = [("dollar","minute"),("volume","minute"),("volatility","minute"),
                 ("range","minute"),("renko","minute"),("hybrid","minute")]
    _TICK_BARS= [("dollar","tick"),("volume","tick"),("volatility","tick"),
                 ("range","tick"),("renko","tick"),("hybrid","tick")]

    _BAR_LABEL = {
        "12h":"12h","8h":"8h","6h":"6h","4h":"4h","1h":"1h",
        "dollar":"Dollar","volume":"Volume","volatility":"Volatility",
        "range":"Range","renko":"Renko","hybrid":"Hybrid",
    }
    _SRC_LAB = {"calendar":"Cal.","minute":"Min.","tick":"Tick"}

    def _emit_group(header, pairs):
        lines.append(rf"\multicolumn{{7}}{{@{{}}l}}{{\textit{{{header}}}}} \\[1pt]")
        for bt, src in pairs:
            row = _best_for(bt, src)
            label = _BAR_LABEL.get(bt, bt)
            src_s = _SRC_LAB.get(src, src)
            if row is None:
                lines.append(
                    f"{label} & {src_s} & --- & "
                    r"\multicolumn{4}{c}{\textit{pending}} \\"
                )
                continue
            clf_raw = row.get("classifier", "?")
            clf = _CLF_DISPLAY.get(clf_raw, clf_raw)
            auc = _safe_get(row, "auc_roc")
            acc = _safe_get(row, "accuracy")
            sr  = _safe_get(row, "sharpe_ratio")
            nt  = _safe_get(row, "n_trades")
            auc_s = _fmt(auc, 3)
            acc_s = _fmt(acc, 3)
            sr_s  = _fmt(sr, 2) if not np.isnan(sr) else r"\textit{n/a}"
            nt_s  = str(int(nt)) if not np.isnan(nt) else r"\textit{n/a}"
            lines.append(f"{label} & {src_s} & {clf} & {auc_s} & {acc_s} & ${sr_s}$ & {nt_s} \\\\")
        lines.append(r"[4pt]")

    _emit_group("Calendar baselines", _CAL_BARS)
    _emit_group("Information bars (minute pipeline)", _MIN_BARS)
    _emit_group("Information bars (tick pipeline)", _TICK_BARS)
    # Remove trailing [4pt]
    if lines and lines[-1] == r"[4pt]":
        lines.pop()

    return "\n".join(lines)


def _build_grouped(detail: pd.DataFrame) -> list:
    """
    Returns list of (bar_key, group_df) in _BAR_ORDER order,
    where each group_df has rows for RF/GB/SVM in _CLF_ORDER order.
    """
    groups = []
    for bar_key in _BAR_ORDER:
        bt, src = bar_key
        grp = detail[(detail["bar_type"] == bt) & (detail["source"] == src)].copy()
        if grp.empty:
            continue
        # Sort by classifier order
        clf_order_map = {c: i for i, c in enumerate(_CLF_ORDER)}
        grp["_clf_rank"] = grp["classifier"].map(lambda c: clf_order_map.get(c, 99))
        grp = grp.sort_values("_clf_rank").drop(columns=["_clf_rank"])
        groups.append((bar_key, grp))
    return groups


def make_ml_table(detail: pd.DataFrame) -> str:
    """
    Generate LaTeX longtable rows for tab:ml_full.
    Columns: Bar Type & Src & Model & Acc & AUC & Sharpe & Sortino & Max DD & Win% & N Trades
    Best classifier per bar type (by Sharpe) gets its Sharpe bolded.
    """
    if detail.empty:
        return "% No ML results available.\n"

    groups = _build_grouped(detail)
    lines = []

    for i, (bar_key, grp) in enumerate(groups):
        bt, src = bar_key
        display = _BAR_DISPLAY.get(bar_key, bt)
        src_abbrev = _SRC_ABBREV.get(src, src)

        # Find best Sharpe index
        sharpes = [_safe_get(row, "sharpe_ratio") for _, row in grp.iterrows()]
        best_idx = int(np.argmax([s if not np.isnan(s) else -999 for s in sharpes]))

        for j, (_, r) in enumerate(grp.iterrows()):
            clf_raw = r.get("classifier", "?")
            clf = _CLF_DISPLAY.get(clf_raw, clf_raw)
            acc   = _fmt(_safe_get(r, "accuracy"), 3)
            auc   = _fmt(_safe_get(r, "auc_roc"), 3)
            sr    = _safe_get(r, "sharpe_ratio")
            so    = _safe_get(r, "sortino_ratio")
            mdd_r = _safe_get(r, "max_drawdown")
            wr    = _safe_get(r, "win_rate")
            nt    = _safe_get(r, "n_trades")

            sharpe_str = _fmt(sr, 3)
            if j == best_idx and not np.isnan(sr):
                sharpe_str = rf"\textbf{{{sharpe_str}}}"

            sortino_str = _fmt(so, 3)
            mdd_str = _pct(mdd_r * 100, 2) if not np.isnan(mdd_r) else r"\textit{n/a}"
            win_str = (f"{wr * 100:.1f}\\%") if not np.isnan(wr) else r"\textit{n/a}"
            nt_str  = str(int(nt)) if not np.isnan(nt) else r"\textit{n/a}"

            lines.append(
                f"{display} & {src_abbrev} & {clf} & {acc} & {auc} & "
                f"{sharpe_str} & {sortino_str} & {mdd_str} & {win_str} & {nt_str} \\\\"
            )

        if i < len(groups) - 1:
            lines.append(r"\midrule")

    return "\n".join(lines)


def make_ml_cv_table(detail: pd.DataFrame) -> str:
    """
    Generate LaTeX longtable rows for tab:ml_cv.
    Columns: Bar Type & Classifier & Folds & Acc (mean) & Acc (sigma) & F1 (mean) & AUC-ROC
    Uses multirow for Bar Type column.
    """
    if detail.empty:
        return "% No ML results available.\n"

    groups = _build_grouped(detail)
    lines = []

    for i, (bar_key, grp) in enumerate(groups):
        bt, src = bar_key
        display = _BAR_DISPLAY.get(bar_key, bt)
        n_clf = len(grp)

        for j, (_, r) in enumerate(grp.iterrows()):
            clf_raw = r.get("classifier", "?")
            clf  = _CLF_DISPLAY.get(clf_raw, clf_raw)
            acc  = _fmt(_safe_get(r, "accuracy"), 3)
            f1   = _fmt(_safe_get(r, "f1_weighted"), 3)
            auc  = _fmt(_safe_get(r, "auc_roc"), 3)

            if j == 0:
                bar_cell = rf"\multirow{{{n_clf}}}{{*}}{{{display}}}"
            else:
                bar_cell = ""

            lines.append(
                f"{bar_cell} & {clf} & 4 & {acc} & --- & {f1} & {auc} \\\\"
            )

        if i < len(groups) - 1:
            lines.append(r"\midrule")

    return "\n".join(lines)


def make_summary_comparison(detail: pd.DataFrame) -> str:
    """
    Generate rows for tab:summary_comparison.
    Columns: Category & Best Bar Type & Sharpe (RF) & Accuracy & Max DD
    """
    if detail.empty:
        return (
            r"Calendar bars    & 12h & 2.562 & 0.654 & -3.33\% \\" + "\n" +
            r"Information bars & \textit{pend} & \textit{pend} & \textit{pend} & --- \\"
        )

    rf = detail[detail["classifier"] == "random_forest"].copy()
    if rf.empty:
        return r"% No RF results found" + "\n"

    def _best_row(df):
        if df.empty:
            return None
        df = df.copy()
        df["_sr"] = df.apply(lambda r: _safe_get(r, "sharpe_ratio"), axis=1)
        return df.loc[df["_sr"].idxmax()]

    best_cal      = _best_row(rf[rf["source"] == "calendar"])
    best_info_min = _best_row(rf[rf["source"] == "minute"])
    best_info_tick = _best_row(rf[rf["source"] == "tick"])

    lines = []
    candidates = [
        ("Calendar bars",              best_cal),
        ("Information bars (minute)",  best_info_min),
        ("Information bars (tick)",    best_info_tick),
    ]
    for label, row in candidates:
        if row is None:
            lines.append(rf"{label} & \textit{{n/a}} & \textit{{n/a}} & \textit{{n/a}} & --- \\")
            continue
        bt, src = row["bar_type"], row["source"]
        display = _BAR_DISPLAY.get((bt, src), bt)
        sr  = _safe_get(row, "sharpe_ratio")
        acc = _safe_get(row, "accuracy")
        mdd = _safe_get(row, "max_drawdown")
        sr_s  = _fmt(sr, 3)
        acc_s = _fmt(acc, 3)
        mdd_s = _pct(mdd * 100, 2) if not np.isnan(mdd) else r"\textit{n/a}"
        lines.append(f"{label} & {display} & {sr_s} & {acc_s} & {mdd_s} \\\\")

    return "\n".join(lines)


def make_dsr_table(detail: pd.DataFrame) -> str:
    """
    Generate rows for tab:dsr.
    Columns: Bar Type & Classifier & Sharpe & DSR & Significant?
    DSR = pending (requires CPCV). We fill in known Sharpe values.
    """
    if detail.empty:
        return "% No ML results available.\n"

    groups = _build_grouped(detail)
    lines = []

    for i, (bar_key, grp) in enumerate(groups):
        bt, src = bar_key
        display = _BAR_DISPLAY.get(bar_key, bt)
        n_clf = len(grp)

        for j, (_, r) in enumerate(grp.iterrows()):
            clf_raw = r.get("classifier", "?")
            clf = _CLF_DISPLAY.get(clf_raw, clf_raw)
            sr  = _safe_get(r, "sharpe_ratio")
            sr_s = _fmt(sr, 3)

            if j == 0:
                bar_cell = rf"\multirow{{{n_clf}}}{{*}}{{{display}}}"
            else:
                bar_cell = ""

            lines.append(
                f"{bar_cell} & {clf} & {sr_s} & "
                r"\textit{pend (CPCV req.)} & --- \\"
            )

        if i < len(groups) - 1:
            lines.append(r"\midrule")

    return "\n".join(lines)


# ── Regex-based replacements ──────────────────────────────────────────────────

def _replace_longtable(paper: str, label: str, new_body: str, what: str) -> str:
    """
    Replace everything after \\endlastfoot\\n up to \\end{longtable}
    in the longtable that has \\label{<label>}.
    Uses a callable replacer to avoid backslash interpretation in replacement strings.
    """
    pat = re.compile(
        rf"(\\label{{{re.escape(label)}}}.*?\\endlastfoot\n)"
        rf".*?"
        rf"(\\end{{longtable}})",
        re.DOTALL,
    )

    def _repl(m):
        return m.group(1) + new_body + "\n" + m.group(2)

    new_paper, n = re.subn(pat, _repl, paper)
    if n:
        print(f"  [OK] {what} populated")
    else:
        print(f"  [WARN] {what}: pattern not found")
    return new_paper


def _replace_tabular_body(paper: str, label: str, new_body: str, what: str) -> str:
    """
    Replace everything between the first \\midrule after \\label{<label>}
    and the \\bottomrule.
    Uses a callable replacer to avoid backslash interpretation in replacement strings.
    """
    pat = re.compile(
        rf"(\\label{{{re.escape(label)}}}.*?\\midrule\n)"
        rf".*?"
        rf"(\\bottomrule)",
        re.DOTALL,
    )

    def _repl(m):
        return m.group(1) + new_body + "\n" + m.group(2)

    new_paper, n = re.subn(pat, _repl, paper)
    if n:
        print(f"  [OK] {what} populated")
    else:
        print(f"  [WARN] {what}: pattern not found")
    return new_paper


def _replace_stats_table(paper: str, bar_type: str, stats: dict) -> str:
    """
    Replace the body of a stats comparison table (minute vs tick).
    The table has \\label{tab:stats_<bar_type>}.
    """
    if not stats or all(v == (None, None) for v in stats.values()):
        print(f"  [SKIP] {bar_type}: no stats data")
        return paper

    table_rows = make_stats_table(bar_type, stats)
    return _replace_tabular_body(paper, f"tab:stats_{bar_type}", table_rows,
                                 f"{bar_type} stats table")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="Populate research_paper.tex with results.")
    ap.add_argument("--run-id", default=None,
                    help="Primary pipeline run ID (YYYYMMDD_HHMMSS). Default: latest.")
    ap.add_argument("--merge-run-id", default=None,
                    help="Secondary run ID to merge in (e.g. tick-only run).")
    args = ap.parse_args()

    run_id = args.run_id or _latest_run_id()
    print(f"Run ID: {run_id}")
    if args.merge_run_id:
        print(f"Merge run ID: {args.merge_run_id}")

    # Load results
    detail  = load_ml_detail(run_id, merge_run_id=args.merge_run_id)
    compare = load_compare_stats()

    paper = PAPER.read_text(encoding="utf-8")

    # ── ML results table (tab:ml_results) ─────────────────────────────────────
    if not detail.empty:
        paper = _replace_tabular_body(
            paper, "tab:ml_results", make_ml_results_table(detail),
            "tab:ml_results"
        )

    # ── Scorecard table (tab:scorecard) ────────────────────────────────────────
    if compare and any(
        any(v[0] is not None for v in d.values())
        for d in compare.values() if d
    ):
        paper = _replace_tabular_body(
            paper, "tab:scorecard", make_scorecard_table(compare),
            "tab:scorecard"
        )
    else:
        print("  [SKIP] tab:scorecard: no comparison stats available yet")

    # ── Write output ───────────────────────────────────────────────────────────
    out_path = PAPER.parent / "research_paper_populated.tex"
    out_path.write_text(paper, encoding="utf-8")
    print(f"\nPopulated paper written to: {out_path.name}")
    print("(Original research_paper.tex unchanged.)")


if __name__ == "__main__":
    main()
