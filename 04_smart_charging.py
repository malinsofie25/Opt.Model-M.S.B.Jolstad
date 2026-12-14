"""
Module 04: smart charging (V1G) of the depot charging events.

The charging events of module 03 are rescheduled to minimise the peak depot
grid load. Each event must deliver its grid energy between the arrival of
the bus at the depot and its next depot departure, at no more than
CHARGING_POWER_GRID_KW. The time axis is the closed 24 h cycle of the
repeating reference day.

Heuristic
  For a given load ceiling the events are processed in order of their
  deadlines (earliest deadline first). Each event draws, second by second
  from its arrival, the available power below the ceiling (at most
  CHARGING_POWER_GRID_KW) until its energy is delivered. If an event cannot
  be completed before its deadline, the ceiling is infeasible. The lowest
  feasible ceiling is searched by bisection with a resolution of
  V1G_POWER_CONVERGENCE_KW. The procedure is a heuristic: it does not
  guarantee the minimum feasible ceiling.

Inputs
  config.RESULTS_SYSTEM_DIR  03_charging_events.csv, 03_fleet_profile.csv

Outputs
  config.RESULTS_SYSTEM_DIR  04_fleet_profile_smart.csv  uncontrolled and smart depot load
                                                         per LOAD_PROFILE_INTERVAL_S
"""

import numpy as np
import pandas as pd

import config

DAY_S = 86400


def build_charging_tasks(charging_events: pd.DataFrame) -> list:
    """Return the charging tasks: start [s], deadline [s] (next depot departure) and grid energy [kWh]."""
    tasks = []
    for event in charging_events.itertuples(index=False):
        if event.next_dispatch_time_sec - event.arrival_time_sec > DAY_S:
            raise ValueError(f"Charging window of {event.vehicle_id} is longer than 24 h.")
        tasks.append({"start": int(event.arrival_time_sec), "deadline": event.next_dispatch_time_sec,
                      "energy_grid_kwh": event.energy_from_grid_kwh})
    return tasks


def fill_below_ceiling(tasks: list, ceiling_kw: float):
    """
    Schedule all tasks below the load ceiling on the 24 h cycle (see module
    docstring).

    Returns the depot grid load [kW] at 1 s resolution over the cycle, or
    None if at least one task cannot be completed before its deadline.

    The per-second energy bookkeeping is evaluated sequentially
    (np.subtract.accumulate), so that the result is identical to a
    second-by-second loop.
    """
    grid_kw = np.full(DAY_S, config.DEPOT_BASELOAD_KW)
    tolerance = config.V1G_ENERGY_TOLERANCE_KWH
    max_power = config.CHARGING_POWER_GRID_KW

    for task in sorted(tasks, key=lambda x: x["deadline"]):
        start, remaining = task["start"], task["energy_grid_kwh"]
        if remaining <= tolerance:
            continue
        end = int(np.ceil(task["deadline"]))  # seconds t with start <= t < deadline
        if end <= start:
            return None
        idx = np.arange(start, end) % DAY_S

        available = ceiling_kw - grid_kw[idx]
        draw = np.where(available > 0, np.minimum(available, max_power), 0.0)
        chunk_kwh = draw / 3600.0

        # Remaining energy before and after each second
        remaining_after = np.subtract.accumulate(np.concatenate(([remaining], chunk_kwh)))
        remaining_before, remaining_after = remaining_after[:-1], remaining_after[1:]

        # Last second: either the draw exceeds the remaining energy (trimmed draw)
        # or the remaining energy falls below the tolerance
        overshoot = np.flatnonzero(chunk_kwh > remaining_before)
        finished = np.flatnonzero(remaining_after <= tolerance)
        k_overshoot = overshoot[0] if overshoot.size else np.inf
        k_finished = finished[0] if finished.size else np.inf
        k_last = min(k_overshoot, k_finished)
        if k_last == np.inf:
            return None
        k_last = int(k_last)

        grid_kw[idx[:k_last]] += draw[:k_last]
        grid_kw[idx[k_last]] += remaining_before[k_last] * 3600.0 if k_last == k_overshoot else draw[k_last]

    return grid_kw


def optimise_peak(tasks: list) -> np.ndarray:
    """Bisection over the load ceiling; returns the 1 s depot load of the lowest feasible ceiling found."""
    low_kw = config.DEPOT_BASELOAD_KW + config.CHARGING_POWER_GRID_KW
    high_kw = (len(tasks) * config.CHARGING_POWER_GRID_KW + config.DEPOT_BASELOAD_KW
               + config.V1G_INITIAL_CEILING_PAD_KW)
    best = None
    while high_kw - low_kw > config.V1G_POWER_CONVERGENCE_KW:
        mid_kw = (low_kw + high_kw) / 2
        result = fill_below_ceiling(tasks, mid_kw)
        if result is not None:
            best, high_kw = result, mid_kw
        else:
            low_kw = mid_kw
    if best is None:
        raise RuntimeError("No feasible load ceiling found within the search interval.")
    return best


def main() -> None:
    print(f"\n{'=' * 80}\nMODULE 04: SMART CHARGING (V1G)\n{'=' * 80}")
    config.RESULTS_SYSTEM_DIR.mkdir(parents=True, exist_ok=True)

    charging_events = pd.read_csv(config.RESULTS_SYSTEM_DIR / "03_charging_events.csv")
    profile = pd.read_csv(config.RESULTS_SYSTEM_DIR / "03_fleet_profile.csv")

    interval_s = config.LOAD_PROFILE_INTERVAL_S
    n_intervals = DAY_S // interval_s
    if len(profile) != n_intervals:
        raise ValueError("03_fleet_profile.csv does not cover the 24 h cycle; rerun module 03.")

    tasks = build_charging_tasks(charging_events)
    grid_kw = optimise_peak(tasks)
    smart_mw = grid_kw.reshape(n_intervals, interval_s).mean(axis=1) / 1000.0
    uncontrolled_mw = profile["grid_load_mw"].to_numpy()

    pd.DataFrame({
        "time_stamp": profile["time_stamp"],
        "grid_load_mw_uncontrolled": uncontrolled_mw,
        "grid_load_mw_smart": smart_mw,
        "depot_baseload_mw": config.DEPOT_BASELOAD_KW / 1000.0,
    }).to_csv(config.RESULTS_SYSTEM_DIR / "04_fleet_profile_smart.csv", index=False)

    peak_old, peak_new = uncontrolled_mw.max(), smart_mw.max()
    hours_above = (smart_mw > config.GRID_LIMIT_MW).sum() * interval_s / 3600.0
    print(f"Charging events: {len(tasks)}.")
    print(f"Depot peak load: uncontrolled {peak_old:.2f} MW, smart {peak_new:.2f} MW "
          f"(-{(peak_old - peak_new) / peak_old * 100:.1f} %), "
          f"{hours_above:.2f} h above the grid limit of {config.GRID_LIMIT_MW:.1f} MW.")


if __name__ == "__main__":
    main()
