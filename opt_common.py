"""
Shared helpers for the optimization modules 06-09.

The optimization reuses the trip energies of module 02 and the deadhead
model of module 03 unchanged, so that every difference to the heuristic
benchmark comes from the planning decisions, not from the energy model.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

import config
from energy_model import EnergyModel

CODE_DIR = Path(__file__).resolve().parent
DAY_S = 86400
E_MAX_KWH = config.BATTERY_CAPACITY_KWH * config.MAX_SOC_LIMIT
E_MIN_KWH = config.BATTERY_CAPACITY_KWH * config.MIN_SOC_LIMIT


def load_module(filename: str):
    """Import a pipeline module whose file name starts with a digit (e.g. 03_fleet_scheduling.py)."""
    spec = importlib.util.spec_from_file_location(filename.replace(".py", ""), CODE_DIR / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def standing_aux_kw(model: EnergyModel) -> float:
    """Battery-side auxiliary power [kW] of a bus standing at a terminal (as in module 03)."""
    base_wh, bat_wh, _, btms_wh = model.calculate_hvac_power_components(3600, is_deadhead=False)
    return (base_wh + bat_wh + btms_wh) / 1000.0


def load_trips() -> pd.DataFrame:
    """
    Return the trips of the reference day in the scope of module 03, sorted by
    departure, with an integer index 0..n-1, start/end stop coordinates and
    the battery energy of the trip (module 02).
    """
    fs = load_module("03_fleet_scheduling.py")
    fleet_input, stops, short_names = fs.load_fleet_input()
    trips = fs.restrict_network(fleet_input, short_names).reset_index(drop=True)
    lat = stops["stop_lat"].to_dict()
    lon = stops["stop_lon"].to_dict()
    trips["start_lat"] = trips["start_stop_id"].map(lat)
    trips["start_lon"] = trips["start_stop_id"].map(lon)
    trips["end_lat"] = trips["end_stop_id"].map(lat)
    trips["end_lon"] = trips["end_stop_id"].map(lon)
    category = {}
    for cat, routes in config.ROUTE_CATEGORIES.items():
        for r in routes:
            category[r] = cat
    trips["route_short_name"] = trips["route_id"].astype(str).map(short_names)
    trips["category"] = trips["route_short_name"].map(category).fillna("other")
    trips["trip_index"] = np.arange(len(trips))
    return trips


def deadhead_tables(trips: pd.DataFrame, model: EnergyModel):
    """
    Deadhead time [s] and battery energy [kWh] between all trip end stops and
    all trip start stops, and to/from the depot, using the deadhead model of
    module 03 (great-circle distance x circuity factor, constant speed).

    Returns a dict with
      t_ij, e_ij   arrays (n x n): from the end of trip i to the start of trip j
      t_id, e_id   arrays (n):     from the end of trip i to the depot
      t_dj, e_dj   arrays (n):     from the depot to the start of trip j
      km_ij, km_id, km_dj          deadhead distances [km]
    """
    fs = load_module("03_fleet_scheduling.py")
    depot = (config.DEPOT_LAT, config.DEPOT_LON)

    ends = trips[["end_stop_id", "end_lat", "end_lon"]].drop_duplicates("end_stop_id")
    starts = trips[["start_stop_id", "start_lat", "start_lon"]].drop_duplicates("start_stop_id")
    end_pos = {s: k for k, s in enumerate(ends["end_stop_id"])}
    start_pos = {s: k for k, s in enumerate(starts["start_stop_id"])}

    def metrics(a, b):
        d, t, e, _ = fs.get_deadhead_metrics(a[0], a[1], b[0], b[1], model)
        return d / 1000.0, t, e

    # Stop-to-stop tables (end stops x start stops), computed once per stop pair
    n_e, n_s = len(ends), len(starts)
    km_ss, t_ss, e_ss = np.zeros((n_e, n_s)), np.zeros((n_e, n_s)), np.zeros((n_e, n_s))
    end_xy = list(zip(ends["end_lat"], ends["end_lon"]))
    start_xy = list(zip(starts["start_lat"], starts["start_lon"]))
    for a, pa in enumerate(end_xy):
        for b, pb in enumerate(start_xy):
            km_ss[a, b], t_ss[a, b], e_ss[a, b] = metrics(pa, pb)
    km_ed, t_ed, e_ed = map(np.array, zip(*[metrics(p, depot) for p in end_xy]))
    km_ds, t_ds, e_ds = map(np.array, zip(*[metrics(depot, p) for p in start_xy]))

    ei = trips["end_stop_id"].map(end_pos).to_numpy()
    sj = trips["start_stop_id"].map(start_pos).to_numpy()
    return {
        "t_ij": t_ss[np.ix_(ei, sj)], "e_ij": e_ss[np.ix_(ei, sj)], "km_ij": km_ss[np.ix_(ei, sj)],
        "t_id": t_ed[ei], "e_id": e_ed[ei], "km_id": km_ed[ei],
        "t_dj": t_ds[sj], "e_dj": e_ds[sj], "km_dj": km_ds[sj],
    }


def interval_overlaps(start_s: float, end_s: float, interval_s: int) -> dict:
    """
    Seconds of overlap of [start_s, end_s) with each interval of the closed
    24 h cycle (index = interval number modulo the day). Used to spread a
    charging window over the grid time steps.
    """
    out = {}
    if end_s <= start_s:
        return out
    n_int = DAY_S // interval_s
    k0, k1 = int(np.floor(start_s / interval_s)), int(np.ceil(end_s / interval_s))
    for k in range(k0, k1):
        lo, hi = max(start_s, k * interval_s), min(end_s, (k + 1) * interval_s)
        if hi > lo:
            out[k % n_int] = out.get(k % n_int, 0.0) + (hi - lo)
    return out


def update_figures() -> None:
    """Redraw the optimization figures (module 11) if OPT_UPDATE_FIGURES is set; never stops a run."""
    if not getattr(config, "OPT_UPDATE_FIGURES", True):
        return
    try:
        load_module("11_optimization_figures.py").main()
    except Exception as err:  # a figure problem must not cost the results of a long solve
        print(f"Figures not updated ({err}). Run 11_optimization_figures.py separately.")
