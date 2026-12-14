"""
Module 08: minimum-peak depot charging for fixed vehicle blocks (Pyomo LP).

For a given set of charging tasks (arrival at the depot, deadline, energy
from the grid) the module finds the charging schedule with the lowest
depot peak load. It replaces the earliest-deadline-first heuristic with
bisection of module 04 by an exact linear program:

  min  P_peak
  s.t. sum_t p[k,t] * dt              = E_grid[k]          every task k
       0 <= p[k,t] <= P_chg,grid * f[k,t]                  f = share of interval t inside the window
       P_base + sum_k p[k,t]          <= P_peak            every interval t

on the closed 24 h cycle with time step LOAD_PROFILE_INTERVAL_S (5 min, as
module 04). Many schedules reach the lowest peak; a second LP keeps that peak
and picks the smoothest of them, so the profile has no arbitrary jumps. Charging can be interrupted and resumed (preemptive), as in
module 04. Because the vehicle blocks are fixed, the result is the lowest
peak these blocks allow; it is also used in module 09 to re-schedule the
charging of the optimized blocks.

Inputs   config.RESULTS_SYSTEM_DIR  03_charging_events.csv, 04_fleet_profile_smart.csv
Outputs  config.RESULTS_OPT_DIR     08_profile_heuristic_blocks.csv, 08_summary.csv
"""

import numpy as np
import pandas as pd
import pyomo.environ as pyo

import config
from opt_common import DAY_S, interval_overlaps, update_figures
from opt_solver import solve


def tasks_from_events(events: pd.DataFrame) -> pd.DataFrame:
    """Charging tasks from charging events in the format of 03_charging_events.csv."""
    return pd.DataFrame({
        "start_s": events["arrival_time_sec"].to_numpy(float),
        "deadline_s": events["next_dispatch_time_sec"].to_numpy(float),
        "energy_grid_kwh": events["energy_from_grid_kwh"].to_numpy(float),
    })


def min_peak_lp(tasks: pd.DataFrame, interval_s: int = None, grid_limit_kw: float = None):
    """
    Solve the minimum-peak charging LP. If grid_limit_kw is given, the peak is
    additionally capped at that value (the LP is then a feasibility check).

    Returns (result, peak_kw, load_kw per interval).
    """
    interval_s = interval_s or config.LOAD_PROFILE_INTERVAL_S
    n_int = DAY_S // interval_s
    p_max = config.CHARGING_POWER_GRID_KW
    tasks = tasks[tasks["energy_grid_kwh"] > config.V1G_ENERGY_TOLERANCE_KWH].reset_index(drop=True)

    share = {}
    for k, row in tasks.iterrows():
        for t, sec in interval_overlaps(row.start_s, row.deadline_s, interval_s).items():
            share[(k, t)] = min(1.0, sec / interval_s)

    m = pyo.ConcreteModel()
    m.KT = pyo.Set(initialize=list(share.keys()), dimen=2)
    m.p = pyo.Var(m.KT, bounds=lambda m, k, t: (0.0, p_max * share[(k, t)]))
    m.peak = pyo.Var(bounds=(config.DEPOT_BASELOAD_KW, grid_limit_kw))

    by_task, by_int = {}, {t: [] for t in range(n_int)}
    for (k, t) in share:
        by_task.setdefault(k, []).append(t)
        by_int[t].append(k)
    m.energy = pyo.Constraint(list(by_task), rule=lambda m, k: sum(
        m.p[k, t] for t in by_task[k]) * interval_s / 3600.0 == tasks.at[k, "energy_grid_kwh"])
    m.depot_load = pyo.Constraint(range(n_int), rule=lambda m, t: config.DEPOT_BASELOAD_KW + sum(
        m.p[k, t] for k in by_int[t]) <= m.peak)
    m.obj = pyo.Objective(expr=m.peak, sense=pyo.minimize)

    res = solve(m)
    if res.status not in ("optimal", "time_limit_feasible"):
        return res, np.nan, None
    peak_kw = float(pyo.value(m.peak))

    # Second stage: many schedules reach the lowest peak. Keep the peak and pick the one with the
    # smoothest load, so that the profile has no arbitrary jumps from one time step to the next.
    m.peak.setub(peak_kw * (1 + 1e-5) + 0.5)          # 0.5 kW slack against solver tolerances
    m.obj.deactivate()
    m.jump = pyo.Var(range(n_int), within=pyo.NonNegativeReals)
    total = lambda m, t: config.DEPOT_BASELOAD_KW + sum(m.p[k, t] for k in by_int[t])
    m.up = pyo.Constraint(range(n_int), rule=lambda m, t: m.jump[t] >= total(m, t) - total(m, (t - 1) % n_int))
    m.down = pyo.Constraint(range(n_int), rule=lambda m, t: m.jump[t] >= total(m, (t - 1) % n_int) - total(m, t))
    m.obj2 = pyo.Objective(expr=sum(m.jump[t] for t in range(n_int)), sense=pyo.minimize)
    if solve(m).status not in ("optimal", "time_limit_feasible"):   # keep the first-stage schedule
        m.obj2.deactivate()
        m.obj.activate()
        m.peak.setub(grid_limit_kw)
        solve(m)
    load = np.full(n_int, config.DEPOT_BASELOAD_KW)
    for (k, t) in share:
        load[t] += pyo.value(m.p[k, t])
    return res, peak_kw, load


def main() -> None:
    print(f"\n{'=' * 80}\nMODULE 08: MINIMUM-PEAK CHARGING FOR THE HEURISTIC BLOCKS\n{'=' * 80}")
    config.RESULTS_OPT_DIR.mkdir(parents=True, exist_ok=True)
    events = pd.read_csv(config.RESULTS_SYSTEM_DIR / "03_charging_events.csv")
    heuristic = pd.read_csv(config.RESULTS_SYSTEM_DIR / "04_fleet_profile_smart.csv")

    res, peak_kw, load = min_peak_lp(tasks_from_events(events))
    interval_h = config.LOAD_PROFILE_INTERVAL_S / 3600.0
    peak_heur = heuristic["grid_load_mw_smart"].max()
    pd.DataFrame({
        "time_stamp": heuristic["time_stamp"],
        "grid_load_mw_heuristic_v1g": heuristic["grid_load_mw_smart"],
        "grid_load_mw_lp": load / 1000.0,
    }).to_csv(config.RESULTS_OPT_DIR / "08_profile_heuristic_blocks.csv", index=False)
    summary = pd.DataFrame([
        ("Charging events", len(events), "-"),
        ("Peak, deadline heuristic (module 04)", peak_heur, "MW"),
        ("Peak, minimum-peak LP (module 08)", peak_kw / 1000.0, "MW"),
        ("Hours above grid limit, LP (smoothest schedule)", (load / 1000.0 > config.GRID_LIMIT_MW + 1e-6).sum() * interval_h, "h"),
        ("Solver", res.solver, "-"),
        ("Solve time", res.seconds, "s"),
    ], columns=["indicator", "value", "unit"])
    summary.to_csv(config.RESULTS_OPT_DIR / "08_summary.csv", index=False)
    print(summary.to_string(index=False))
    if peak_kw / 1000.0 > peak_heur + 1e-3:
        print("Warning: LP peak above heuristic peak - check task windows.")
    update_figures()


if __name__ == "__main__":
    main()