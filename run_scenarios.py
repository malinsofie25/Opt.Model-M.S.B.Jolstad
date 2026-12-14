"""
Run the full pipeline (modules 01-09) for every scenario and save the results
of each scenario in its own folder:

    results/scenarios/<scenario>/{system, optimization, figures, ...}

Put this file in the same folder as config.py and the modules, and run

    python run_scenarios.py                 (all scenarios)
    python run_scenarios.py diesel regional (only the named scenarios)

For each scenario the script temporarily changes a few lines in config.py,
runs the modules one after the other, copies the results, and restores
config.py afterwards (also if a run fails or is stopped with Ctrl+C).
A copy of the original config.py is kept as config_backup_<time>.py.

When all scenarios are done, run   python compare_scenarios.py   for the figures.
"""

import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
CONFIG = CODE_DIR / "config.py"

# -----------------------------------------------------------------------------
# Scenarios: each one sets these config values. Anything not listed keeps the
# reference value below.
# -----------------------------------------------------------------------------
REFERENCE = {
    "USE_DIESEL_HEATER": "False",
    "DEPOT_BASELOAD_KW": "500.0",
    "SIMULATION_SELECTED_CATEGORIES": "None",
}
NO_REGIONAL = '{"city_bus", "express", "other"}'   # all route categories except "regional"

SCENARIOS = {
    "reference":    {},
    "baseload_300": {"DEPOT_BASELOAD_KW": "300.0"},
    "diesel":       {"USE_DIESEL_HEATER": "True"},
    "regional":     {"SIMULATION_SELECTED_CATEGORIES": NO_REGIONAL},
    "regional_300": {"SIMULATION_SELECTED_CATEGORIES": NO_REGIONAL, "DEPOT_BASELOAD_KW": "300.0"},
    # "diesel_regional": {"USE_DIESEL_HEATER": "True", "SIMULATION_SELECTED_CATEGORIES": NO_REGIONAL},
}

# -----------------------------------------------------------------------------
# Modules to run for every scenario (in this order)
# -----------------------------------------------------------------------------
STEPS = [
    # ["01_preprocessing.py"],   # skipped: uses the existing preprocessing results (GTFS data not available locally)
    ["02_trip_energy.py"],
    ["03_fleet_scheduling.py"],
    ["04_smart_charging.py"],
    ["05_system_kpis.py"],
    ["06_connection_graph.py"],
    ["07_min_fleet.py"],
    ["08_charging_lp.py"],
    ["09_evsp_milp.py", "energy"],
    ["09_evsp_milp.py", "limit", "5.0", "--kernel"],
]
# Extra runs only for some scenarios (each takes up to OPT_TIME_LIMIT_S)
EXTRA_STEPS = {
    "reference": [
        ["09_evsp_milp.py", "fleet", "--kernel"],                    # minimum fleet without grid limit
        # Kai's question: lowest grid capacity with 1, 5, 10 and 20 extra buses.
        # Adjust the numbers to the fleet found above (150 last time) before you switch it on.
        # ["09_evsp_milp.py", "grid", "151,155,160,170", "--kernel"],
    ],
    "baseload_300": [
        ["09_evsp_milp.py", "fleet", "--kernel"],                    # no 5 MW solution: minimum fleet without grid limit
    ],
}


def set_config(text: str, values: dict) -> str:
    """Replace 'NAME = value' at the start of a line, keeping the comment after it."""
    for name, value in values.items():
        pattern = rf"^({name}\s*=\s*)([^#\n]*?)(\s*#.*)?$"
        text, n = re.subn(pattern, lambda m: m.group(1) + value + (m.group(3) or ""), text, count=1, flags=re.M)
        if n == 0:
            raise KeyError(f"{name} was not found in config.py")
    return text


def run_step(cmd, log):
    full = [sys.executable, *cmd]
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    log.write(f"\n>>> {' '.join(cmd)}\n")
    t0 = time.time()
    proc = subprocess.Popen(full, cwd=CODE_DIR, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace")
    for line in proc.stdout:
        print(line, end="", flush=True)
        log.write(line)
    proc.wait()
    msg = f"<<< {cmd[0]} finished in {(time.time() - t0) / 60:.1f} min (exit code {proc.returncode})"
    print(msg, flush=True)
    log.write(msg + "\n")
    return proc.returncode == 0


def main():
    names = sys.argv[1:] or list(SCENARIOS)
    unknown = [n for n in names if n not in SCENARIOS]
    if unknown:
        sys.exit(f"Unknown scenario(s): {unknown}. Choose from {list(SCENARIOS)}")

    original = CONFIG.read_text(encoding="utf-8")
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    shutil.copy(CONFIG, CODE_DIR / f"config_backup_{stamp}.py")

    sys.path.insert(0, str(CODE_DIR))
    import config                                            # only to find the results folders
    results_dir = Path(config.RESULTS_DIR)
    opt_dir = Path(config.RESULTS_OPT_DIR)
    out_root = results_dir / "scenarios"
    out_root.mkdir(parents=True, exist_ok=True)

    summary = []
    try:
        for name in names:
            print(f"\n{'#' * 80}\n# SCENARIO: {name}\n{'#' * 80}", flush=True)
            values = {**REFERENCE, **SCENARIOS[name]}
            CONFIG.write_text(set_config(original, values), encoding="utf-8")

            # start every scenario with an empty optimization log
            log_csv = opt_dir / "09_results.csv"
            if log_csv.exists():
                log_csv.rename(opt_dir / f"09_results_before_{name}_{stamp}.csv")

            t0, ok = time.time(), True
            with open(out_root / f"{name}_run.log", "w", encoding="utf-8") as log:
                log.write(f"Scenario {name}: {values}\n")
                for cmd in STEPS + EXTRA_STEPS.get(name, []):
                    if not run_step(cmd, log):
                        ok = False
                        print(f"!!! {cmd[0]} failed - the rest of scenario '{name}' is skipped.", flush=True)
                        break

            target = out_root / name                       # existing files are overwritten, nothing is deleted
            target.mkdir(parents=True, exist_ok=True)      # (deleting folders fails on OneDrive)
            for sub in results_dir.iterdir():
                if sub.is_dir() and sub.name != "scenarios":
                    shutil.copytree(sub, target / sub.name, dirs_exist_ok=True)
            minutes = (time.time() - t0) / 60
            summary.append((name, "OK" if ok else "FAILED", minutes))
            print(f"\n# {name}: {'OK' if ok else 'FAILED'} after {minutes:.0f} min, results in {target}", flush=True)
    finally:
        CONFIG.write_text(original, encoding="utf-8")          # always restore config.py
        print("\nconfig.py restored to its original content.")

    print("\nSUMMARY")
    for name, status, minutes in summary:
        print(f"  {name:15s} {status:7s} {minutes:6.0f} min")
    print(f"\nResults: {out_root}\nNext step: python compare_scenarios.py")


if __name__ == "__main__":
    main()