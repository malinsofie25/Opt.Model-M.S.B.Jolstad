"""
Module 06: trip-connection graph for the optimization.

Every scheduled trip of the reference day is a node. A directed arc (i, j)
is created only if one bus can serve trip j after trip i within the
timetable. Four arc types are used:

  direct    the bus stands at the end stop of trip i and deadheads directly
            to the start of trip j (terminal layover). Allowed if the standing
            time is at most OPT_MAX_TERMINAL_WAIT_S.
  depot     the bus deadheads to the depot, may charge, and deadheads to the
            start of trip j. Allowed if at least OPT_MIN_DEPOT_WINDOW_S remain
            at the depot and the gap is at most OPT_MAX_DEPOT_GAP_S; per trip
            the OPT_MAX_DEPOT_ARCS_PER_TRIP earliest successors are kept.
  pullout   the bus leaves the depot fully charged and deadheads to trip j
            (start of a vehicle duty). win_end_s = time it leaves the depot.
  pullin    the bus returns to the depot after trip i (end of a duty) and
            joins the depot pool of module 09. win_start_s = arrival time.

For every arc the deadhead time, distance and battery energy, the standing
energy at the terminal and, for depot arcs, the charging window are
precomputed with the deadhead model of module 03. Timing logic therefore
stays outside the optimizer.

The module also lists trips that cannot be served by any battery bus, even
when it leaves the depot fully charged and returns directly afterwards
(standalone check). Such trips make the battery-constrained problem
infeasible and are reported, not removed.

Inputs
  config.RESULTS_SYSTEM_DIR  02_trips_energy.csv (via module 03 loaders)
Outputs
  config.RESULTS_OPT_DIR     06_trips.csv       trips with times, stops and energy
                             06_arcs.csv        candidate connections with precomputed values
                             06_deadheads.npz   deadhead tables (used by module 07)
                             06_standalone_infeasible.csv
"""

import numpy as np
import pandas as pd

import config
from energy_model import EnergyModel
from opt_common import E_MAX_KWH, E_MIN_KWH, deadhead_tables, load_trips, standing_aux_kw, update_figures


def build_arcs(trips: pd.DataFrame, dh: dict, aux_kw: float) -> pd.DataFrame:
    """Return the candidate arcs (see module docstring) as a DataFrame."""
    start = trips["start_time_sec"].to_numpy(float)
    end = trips["end_time_sec"].to_numpy(float)
    n = len(trips)
    gap = start[None, :] - end[:, None]                       # gap[i, j] = start_j - end_i
    p_chg = config.CHARGING_POWER_KW

    rows = []
    # --- direct (terminal layover) -----------------------------------------
    wait = gap - config.MIN_LAYOVER_TIME_S - dh["t_ij"]
    ok = (wait >= 0) & (wait <= config.OPT_MAX_TERMINAL_WAIT_S)
    np.fill_diagonal(ok, False)
    ii, jj = np.nonzero(ok)
    w = wait[ii, jj]
    rows.append(pd.DataFrame({
        "kind": "direct", "i": ii, "j": jj,
        "energy_kwh": dh["e_ij"][ii, jj] + aux_kw * w / 3600.0,
        "deadhead_km": dh["km_ij"][ii, jj], "standing_s": w,
        "win_start_s": np.nan, "win_end_s": np.nan, "max_charge_kwh": 0.0,
    }))

    # --- depot return with optional charging ----------------------------------
    win_start = end[:, None] + dh["t_id"][:, None]
    win_end = start[None, :] - dh["t_dj"][None, :]
    window = win_end - win_start - config.MIN_LAYOVER_TIME_S
    ok = (window >= config.OPT_MIN_DEPOT_WINDOW_S) & (gap <= config.OPT_MAX_DEPOT_GAP_S)
    np.fill_diagonal(ok, False)
    keep_i, keep_j = [], []
    for i in range(n):
        js = np.nonzero(ok[i])[0]
        if js.size:
            js = js[np.argsort(start[js], kind="stable")][: config.OPT_MAX_DEPOT_ARCS_PER_TRIP]
            keep_i.extend([i] * len(js))
            keep_j.extend(js.tolist())
    ii, jj = np.array(keep_i, int), np.array(keep_j, int)
    win = window[ii, jj]
    rows.append(pd.DataFrame({
        "kind": "depot", "i": ii, "j": jj,
        "energy_kwh": dh["e_id"][ii] + dh["e_dj"][jj],
        "deadhead_km": dh["km_id"][ii] + dh["km_dj"][jj], "standing_s": 0.0,
        "win_start_s": win_start[ii, 0], "win_end_s": win_start[ii, 0] + win,
        "max_charge_kwh": p_chg * win / 3600.0,
    }))

    # --- pull-out (source -> j) and pull-in (i -> sink) ------------------------
    idx = np.arange(n)
    rows.append(pd.DataFrame({
        "kind": "pullout", "i": -1, "j": idx, "energy_kwh": dh["e_dj"], "deadhead_km": dh["km_dj"],
        "standing_s": 0.0, "win_start_s": np.nan,
        "win_end_s": start - dh["t_dj"] - config.MIN_LAYOVER_TIME_S, "max_charge_kwh": 0.0}))
    rows.append(pd.DataFrame({
        "kind": "pullin", "i": idx, "j": -1, "energy_kwh": dh["e_id"], "deadhead_km": dh["km_id"],
        "standing_s": 0.0, "win_start_s": end + dh["t_id"], "win_end_s": np.nan, "max_charge_kwh": 0.0}))

    arcs = pd.concat(rows, ignore_index=True)
    arcs.insert(0, "arc_id", np.arange(len(arcs)))
    return arcs


def standalone_check(trips: pd.DataFrame, dh: dict) -> pd.DataFrame:
    """
    Trips that a fully charged bus cannot serve directly from and back to the
    depot without falling below SoC_min. 'shortfall_kwh' is the missing energy.
    """
    need = dh["e_dj"] + trips["total_energy_kwh"].to_numpy() + dh["e_id"]
    usable = E_MAX_KWH - E_MIN_KWH
    out = trips.loc[need > usable, ["trip_index", "trip_id", "route_short_name", "category",
                                     "start_time_sec", "total_energy_kwh"]].copy()
    out["round_trip_energy_kwh"] = need[need > usable]
    out["shortfall_kwh"] = out["round_trip_energy_kwh"] - usable
    return out


def main() -> None:
    print(f"\n{'=' * 80}\nMODULE 06: TRIP-CONNECTION GRAPH\n{'=' * 80}")
    config.RESULTS_OPT_DIR.mkdir(parents=True, exist_ok=True)
    model = EnergyModel()
    trips = load_trips()
    dh = deadhead_tables(trips, model)
    aux_kw = standing_aux_kw(model)
    arcs = build_arcs(trips, dh, aux_kw)
    infeasible = standalone_check(trips, dh)

    trips.to_csv(config.RESULTS_OPT_DIR / "06_trips.csv", index=False)
    arcs.to_csv(config.RESULTS_OPT_DIR / "06_arcs.csv", index=False)
    infeasible.to_csv(config.RESULTS_OPT_DIR / "06_standalone_infeasible.csv", index=False)
    np.savez_compressed(config.RESULTS_OPT_DIR / "06_deadheads.npz", **dh)

    print(f"Trips: {len(trips):,}; standing auxiliary power {aux_kw:.1f} kW.")
    print("Arcs: " + ", ".join(f"{k} {v:,}" for k, v in arcs["kind"].value_counts().items()))
    print(f"Trips not servable by a fully charged bus from and to the depot: {len(infeasible)}"
          + (f" (largest shortfall {infeasible['shortfall_kwh'].max():.1f} kWh)" if len(infeasible) else ""))
    update_figures()


if __name__ == "__main__":
    main()
