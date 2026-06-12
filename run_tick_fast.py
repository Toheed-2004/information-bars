"""
run_tick_fast.py
----------------
Launch all 6 tick bar types as INDEPENDENT parallel processes.
Each bar type runs in its own Python process — no GIL contention,
full CPU/IO parallelism.

Usage
-----
    # First run (fresh start, all 6 types in parallel)
    python run_tick_fast.py

    # Force restart from scratch (ignore resume state)
    python run_tick_fast.py --no-resume

    # Run specific bar types only
    python run_tick_fast.py --types dollar volume

Output
------
  data/processed_bars/binance_btc_{type}_tick_bars.csv   — bar data
  data/tick_log_{type}.txt                               — per-process log
  data/processed_bars/binance_btc_{type}_tick_resume.json — resume checkpoint
    (auto-deleted on successful completion)
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

REPO      = Path(__file__).parent
PYTHON    = sys.executable
TICK_DIR  = r"D:\Tick_data"
OUT_DIR   = str(REPO / "data" / "processed_bars")
LOG_DIR   = REPO / "data"
MAIN      = str(REPO / "bars" / "main.py")

ALL_TYPES = ["dollar", "volume", "volatility", "range", "renko", "hybrid"]


def main():
    parser = argparse.ArgumentParser(description="Launch all tick bar types in parallel")
    parser.add_argument("--types", nargs="+", default=ALL_TYPES,
                        choices=ALL_TYPES, metavar="TYPE",
                        help="Bar type(s) to run. Default: all 6.")
    parser.add_argument("--no-resume", action="store_true",
                        help="Ignore saved resume state and restart from scratch.")
    args = parser.parse_args()

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    Path(OUT_DIR).mkdir(parents=True, exist_ok=True)

    procs   = {}
    log_fhs = {}

    for bt in args.types:
        log_path = LOG_DIR / f"tick_log_{bt}.txt"
        log_fh   = open(log_path, "w", buffering=1, encoding="utf-8")
        cmd      = [
            PYTHON, "-u", MAIN,
            "--source",    "tick",
            "--types",     bt,
            "--tick-dir",  TICK_DIR,
            "--output-dir", OUT_DIR,
            "--log-level", "INFO",
        ]
        if args.no_resume:
            cmd.append("--no-resume")

        p = subprocess.Popen(
            cmd,
            cwd=str(REPO),
            stdout=log_fh,
            stderr=subprocess.STDOUT,
        )
        procs[bt]   = p
        log_fhs[bt] = log_fh
        print(f"[{bt:12s}] started  PID {p.pid:6d}  →  {log_path.name}")

    print(f"\n{'='*60}")
    print(f"All {len(args.types)} processes launched. Monitor logs with:")
    for bt in args.types:
        print(f"  Get-Content data\\tick_log_{bt}.txt -Tail 10 -Wait")
    print(f"{'='*60}\n")

    # ── Wait loop: print status every 60 seconds ────────────────────────────
    t0 = time.time()
    try:
        while True:
            done    = [bt for bt in args.types if procs[bt].poll() is not None]
            running = [bt for bt in args.types if bt not in done]
            elapsed = time.time() - t0
            h, m    = divmod(int(elapsed), 3600)
            m, s    = divmod(m, 60)
            print(f"[{h:02d}:{m:02d}:{s:02d}]  running={running}  done={done}", flush=True)
            if not running:
                break
            time.sleep(60)
    except KeyboardInterrupt:
        print("\nInterrupted — killing remaining processes...")
        for bt, p in procs.items():
            if p.poll() is None:
                p.kill()
                print(f"  killed {bt} (PID {p.pid})")

    print("\n" + "="*60)
    print("RESULTS:")
    all_ok = True
    for bt in args.types:
        rc  = procs[bt].poll()
        log_fhs[bt].close()
        bar_csv = Path(OUT_DIR) / f"binance_btc_{bt}_tick_bars.csv"
        rows    = "N/A"
        if bar_csv.exists():
            try:
                import pandas as pd
                rows = f"{len(pd.read_csv(bar_csv)):,}"
            except Exception:
                rows = f"exists ({bar_csv.stat().st_size // 1024:,} KB)"
        status = "OK" if rc == 0 else f"FAILED (exit {rc})"
        print(f"  {bt:12s}: {status:20s}  bars CSV rows = {rows}")
        if rc != 0:
            all_ok = False
    print("="*60)
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
