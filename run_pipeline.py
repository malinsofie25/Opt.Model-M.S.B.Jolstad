"""
Pipeline of the Tromso battery-electric bus simulation.

Modules and data flow (all parameters in config.py)
  01_preprocessing.py             GTFS feed and NVDB road network -> cleaned feed, reference day,
                                  shapes with elevation and gradient     (only if RUN_PREPROCESSING)
  02_trip_energy.py               -> energy demand per revenue trip
  03_fleet_scheduling.py          -> vehicle schedule, charging events, state of charge,
                                     uncontrolled depot load
  04_smart_charging.py            -> depot load with smart charging (V1G)
  05_system_kpis.py               -> system key performance indicators
  10_visuals_figures_analysis.py  -> figures, maps, route tables  (only if RUN_VISUALS_FIGURES_ANALYSIS)

  energy_model.py contains the vehicle energy model used by modules 02 and 03.
  Each module can also be run on its own once its input files exist.

Directory layout
  code/               this file, config.py, energy_model.py, modules
  data_resources/     GTFS_data/rb_tro-aggregated-gtfs/, geo_data/vegnett/
  results/            cleaned_gtfs/, system/, figures/, run_config.json

Required packages: pandas, numpy, geopandas, shapely, matplotlib, folium, branca.

Every run writes results/run_config.json with all parameters of config.py.
The pipeline stops at the first module that fails.
"""

import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import config

CODE_DIR = Path(__file__).resolve().parent


def save_run_config() -> None:
    """Write all configuration parameters of this run to results/run_config.json."""
    def serializable(value):
        if isinstance(value, set):
            return sorted(value)
        if isinstance(value, dict):
            return {k: serializable(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [serializable(v) for v in value]
        if isinstance(value, (str, int, float, bool)) or value is None:
            return value
        return str(value)

    parameters = {name: serializable(value) for name, value in vars(config).items()
                  if name.isupper() and not name.startswith("_")}
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.RESULTS_DIR / "run_config.json", "w", encoding="utf-8") as f:
        json.dump({"created": datetime.now().isoformat(timespec="seconds"), "parameters": parameters},
                  f, indent=2, ensure_ascii=False)


def run_pipeline() -> None:
    """Run the modules sequentially in the current Python environment."""
    modules = (["01_preprocessing.py"] if config.RUN_PREPROCESSING else []) + [
        "02_trip_energy.py",
        "03_fleet_scheduling.py",
        "04_smart_charging.py",
        "05_system_kpis.py",
    ] + (["10_visuals_figures_analysis.py"] if config.RUN_VISUALS_FIGURES_ANALYSIS else [])

    save_run_config()
    t_total = time.time()
    for i, module in enumerate(modules, 1):
        print(f"\n[{i}/{len(modules)}] {module}")
        t_start = time.time()
        result = subprocess.run([sys.executable, str(CODE_DIR / module)], cwd=CODE_DIR)
        if result.returncode != 0:
            print(f"\nPipeline stopped: {module} failed (exit code {result.returncode}).")
            sys.exit(result.returncode)
        print(f"[{i}/{len(modules)}] {module} finished in {time.time() - t_start:.1f} s")

    print(f"\nPipeline finished in {(time.time() - t_total) / 60:.2f} min.")


if __name__ == "__main__":
    run_pipeline()
