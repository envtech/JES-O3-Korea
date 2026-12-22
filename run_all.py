"""
Run every table and figure script in order.

Usage: python run_all.py              all scripts
       python run_all.py TABLE5 FIG07 only scripts whose names start with these codes
"""
import os
import subprocess
import sys
import time
from pathlib import Path

PY = Path(__file__).resolve().parent / "PY"
SCRIPTS = ["TABLE2_TRENDS.py", "TABLE3_CORRELATIONS.py", "TABLE4_NO2_GROUPS.py",
           "TABLE5_TREND_PARTITION.py", "TABLE6_MEDIATION.py",
           "TABLE7_FIXED_STATIONS.py", "TABLE_S4_NO2_CLASSIFICATIONS.py",
           "TABLE_S9_UV_PREDICTION.py", "TABLE_S10_REGIMES.py",
           "FIG01_STUDY_AREA.py", "FIG02_PROVINCE_TRENDS.py", "FIG02_O3_TRENDS.py",
           "FIG03_RELATIVE_CHANGE.py", "FIG04_O3_STL.py", "FIG05_ANOMALY_SCATTER.py",
           "FIG06_O3_OX_TRENDS.py", "FIG07_NO2_GROUPS.py", "FIG08_MEDIATION.py",
           "FIG09_XGBOOST_SHAP.py"]
# These scripts are skipped when the station files are absent
NEED_STATIONS = {"TABLE7_FIXED_STATIONS.py", "TABLE_S4_NO2_CLASSIFICATIONS.py"}
STATIONS = PY.parent / "DATA" / "AIRKOREA_STATION_MONTHLY"


def main():
    wanted = tuple(sys.argv[1:])
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONIOENCODING="utf-8")
    failed = []
    for script in SCRIPTS:
        if wanted and not script.startswith(wanted):
            continue
        print(f"\n=== {script}", flush=True)
        if script in NEED_STATIONS and not any(STATIONS.glob("*_station_month.csv")):
            print("--- skipped (no station files in DATA/AIRKOREA_STATION_MONTHLY)")
            continue
        start = time.time()
        code = subprocess.run([sys.executable, str(PY / script)], env=env).returncode
        print(f"--- {'ok' if code == 0 else 'FAILED'} ({time.time() - start:.0f} s)", flush=True)
        if code:
            failed.append(script)
    print("\nFailed: " + ", ".join(failed) if failed else "\nAll scripts finished.")
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
