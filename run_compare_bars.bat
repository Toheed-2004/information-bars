@echo off
REM run_compare_bars.bat — Run compare_bars.py for all 6 bar types
REM  Run after tick bar generation is complete.
REM  Outputs go to data/comparison_results/{dollar,volume,...}/
REM  Requires: minute bars in data/processed_bars/ AND tick bars same dir.

set PYTHON=C:\Users\Itcomplex\anaconda3\python.exe
set BARS_DIR=data\processed_bars
set OUT_DIR=data\comparison_results

echo.
echo ===============================================================
echo  compare_bars — Minute vs Tick analysis (all 6 types)
echo ===============================================================
echo.

%PYTHON% bars\compare.py ^
    --bars-dir %BARS_DIR% ^
    --output-dir %OUT_DIR% ^
    --types dollar volume volatility range renko hybrid ^
    --exchange binance ^
    --symbol btc

if %ERRORLEVEL% neq 0 (
    echo.
    echo ERROR: compare.py exited with code %ERRORLEVEL%
    pause
    exit /b %ERRORLEVEL%
)

echo.
echo Done. Results in %OUT_DIR%\
echo.
echo Next step: populate the research paper with results
echo   %PYTHON% docs\populate_paper.py
echo.
pause
