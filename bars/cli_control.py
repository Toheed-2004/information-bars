"""
bars/cli_control.py
-------------------
CLI argument definitions for the information bar pipeline.
"""
import argparse
from bars.bar_types import ALL_BAR_TYPE_NAMES


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python bars/main.py",
        description=(
            "Generate information bars from minute OHLCV or raw tick data."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples
--------
  # All minute bar types (if --types omitted, all six are processed)
  python bars/main.py --source minute \
      --minute-csv data/raw_data/1minute_ohlcv.csv

  # All tick bar types — no minute CSV needed
  python bars/main.py --source tick \
      --tick-csv data/raw_data/merged_tickdata.csv

  # Specific bar types
  python bars/main.py --source minute --types dollar volatility \
      --minute-csv data/raw_data/1minute_ohlcv.csv

  # Custom output directory
  python bars/main.py --source tick --types dollar \
      --tick-csv data/raw_data/merged_tickdata.csv \
      --output-dir data/processed_bars/run_01
""",
    )

    parser.add_argument(
        "--source", choices=["minute", "tick"], default="minute",
        help="Data resolution. 'minute' = 1-min OHLCV CSV. 'tick' = aggTrades CSV. (default: minute)",
    )
    parser.add_argument(
        "--types", nargs="+", default=None, metavar="TYPE",
        help=(
            f"Bar type(s) to generate. Choices: {', '.join(ALL_BAR_TYPE_NAMES)}, all. "
            "If omitted, all six types are generated."
        ),
    )
    parser.add_argument(
        "--minute-csv", default=None, metavar="PATH",
        help="Path to 1-minute OHLCV CSV. Required for --source minute.",
    )
    parser.add_argument(
        "--tick-csv", default=None, metavar="PATH",
        help=(
            "Path to a single aggTrades CSV (Binance format, no header). "
            "Use for --source tick when you have one merged file."
        ),
    )
    parser.add_argument(
        "--tick-dir", default=None, metavar="DIR",
        help=(
            "Directory of monthly aggTrade zip files (e.g. D:\\Tick_data). "
            "Use instead of --tick-csv to process 72 monthly files with EMA "
            "state carried across file boundaries. Files matched via "
            "--tick-pattern (default *.zip), sorted lexicographically."
        ),
    )
    parser.add_argument(
        "--tick-pattern", default="*.zip", metavar="GLOB",
        help="Glob pattern for tick zip files when --tick-dir is used. (default: *.zip)",
    )
    parser.add_argument(
        "--output-dir", default="data/processed_bars", metavar="DIR",
        help="Output directory for bar CSVs and state files. (default: data/processed_bars)",
    )
    parser.add_argument(
        "--exchange", default="binance",
        help="Exchange label for output file names. (default: binance)",
    )
    parser.add_argument(
        "--symbol", default="btc",
        help="Symbol label for output file names. (default: btc)",
    )
    parser.add_argument(
        "--no-resume", action="store_true", default=False,
        help="Ignore saved state and start from scratch. (default: resume if state exists)",
    )
    parser.add_argument(
        "--log-level", default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity. (default: INFO)",
    )
    return parser


def build_compare_parser() -> argparse.ArgumentParser:
    """Argument parser for bars/compare.py."""
    parser = argparse.ArgumentParser(
        prog="python bars/compare.py",
        description="Compare minute-level vs tick-level information bars.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples
--------
  python bars/compare.py --types dollar volatility
  python bars/compare.py --time-bars --bars-dir data/processed_bars
""",
    )
    parser.add_argument(
        "--types", nargs="+", default=["all"], metavar="TYPE",
        help=(
            f"Bar type(s) to compare. Choices: {', '.join(ALL_BAR_TYPE_NAMES)}, all. "
            "(default: all)"
        ),
    )
    parser.add_argument(
        "--bars-dir", default="data/processed_bars", metavar="DIR",
        help="Directory containing processed bar CSVs. (default: data/processed_bars)",
    )
    parser.add_argument(
        "--output-dir", default="data/comparison_results", metavar="DIR",
        help="Output directory for figures and tables. (default: data/comparison_results)",
    )
    parser.add_argument(
        "--minute-csv", default=None, metavar="PATH",
        help="Raw 1-minute OHLCV CSV (used only in the basic-stats fallback).",
    )
    parser.add_argument(
        "--tick-csv", default=None, metavar="PATH",
        help="Raw aggTrades CSV (used only in the basic-stats fallback).",
    )
    parser.add_argument(
        "--time-bars", action="store_true", default=False,
        help="Also compare against closest-matching calendar time bars.",
    )
    parser.add_argument(
        "--exchange", default="binance",
        help="Exchange label used in bar file names. (default: binance)",
    )
    parser.add_argument(
        "--symbol", default="btc",
        help="Symbol label used in bar file names. (default: btc)",
    )
    parser.add_argument(
        "--log-level", default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity. (default: INFO)",
    )
    return parser
