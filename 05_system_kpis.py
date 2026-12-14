"""
Module 05: system key performance indicators.

Aggregates fleet size, distances, energy demand, charging and depot grid
load of the simulated reference day into one consistent set of indicators.

Battery energy and diesel heating energy are reported separately; diesel
heating energy is the heat delivered by the diesel heater and is only
non-zero if USE_DIESEL_HEATER is set.

Inputs
  config.RESULTS_SYSTEM_DIR  02_trips_energy.csv, 03_fleet_blocks.csv,
                             03_charging_events.csv, 04_fleet_profile_smart.csv

Outputs
  config.RESULTS_SYSTEM_DIR  05_system_kpis.csv   section, indicator, value, unit
                             05_system_kpis.txt   formatted report
"""

import pandas as pd

import config


def compute_kpis() -> list[tuple[str, str, float, str]]:
    """Return the indicators as (section, indicator, value, unit)."""
    trips = pd.read_csv(config.RESULTS_SYSTEM_DIR / "02_trips_energy.csv")
    blocks = pd.read_csv(config.RESULTS_SYSTEM_DIR / "03_fleet_blocks.csv")
    events = pd.read_csv(config.RESULTS_SYSTEM_DIR / "03_charging_events.csv")
    load = pd.read_csv(config.RESULTS_SYSTEM_DIR / "04_fleet_profile_smart.csv")
    interval_h = config.LOAD_PROFILE_INTERVAL_S / 3600.0

    trip_info = trips.set_index("trip_id")
    revenue_km = blocks["trip_id"].map(trip_info["total_distance_m"]).sum() / 1000.0
    deadhead_km = blocks["deadhead_distance_km"].sum()
    total_km = revenue_km + deadhead_km
    n_buses = blocks["vehicle_id"].nunique()

    e_trips = blocks["trip_energy_kwh"].sum()
    e_deadhead = blocks["deadhead_energy_kwh"].sum()
    e_layover = blocks["layover_heating_kwh"].sum()
    e_battery = e_trips + e_deadhead + e_layover

    d_trips = (blocks["trip_id"].map(trip_info["moving_diesel_heating_kwh"]).sum()
               + blocks["trip_id"].map(trip_info["idling_diesel_heating_kwh"]).sum())
    d_deadhead = blocks["deadhead_diesel_kwh"].sum()
    d_layover = blocks["layover_diesel_kwh"].sum()

    e_charged = events["energy_charged_kwh"].sum()
    e_grid = events["energy_from_grid_kwh"].sum()

    peak_unc = load["grid_load_mw_uncontrolled"].max()
    peak_smart = load["grid_load_mw_smart"].max()

    kpis = [
        ("Fleet", "Fleet size (greedy vehicle assignment)", n_buses, "buses"),
        ("Fleet", "Revenue trips", len(blocks), "trips"),
        ("Fleet", "Depot returns during service", int((blocks["operation_type"] == "depot_return").sum()), "returns"),
        ("Fleet", "Mean daily distance per bus", total_km / n_buses, "km"),

        ("Distance", "Revenue distance", revenue_km, "km"),
        ("Distance", "Deadhead distance", deadhead_km, "km"),
        ("Distance", "Total distance", total_km, "km"),
        ("Distance", "Deadhead share of total distance", deadhead_km / total_km * 100, "%"),

        ("Battery energy", "Revenue trips", e_trips, "kWh"),
        ("Battery energy", "Deadhead trips", e_deadhead, "kWh"),
        ("Battery energy", "Terminal layovers", e_layover, "kWh"),
        ("Battery energy", "Total", e_battery, "kWh"),
        ("Battery energy", "Specific consumption (total distance)", e_battery / total_km, "kWh/km"),
        ("Battery energy", "Specific consumption (deadhead)",
         e_deadhead / deadhead_km if deadhead_km > 0 else 0.0, "kWh/km"),
    ]
    if config.USE_DIESEL_HEATER:
        kpis += [
            ("Diesel heating", "Revenue trips", d_trips, "kWh"),
            ("Diesel heating", "Deadhead trips", d_deadhead, "kWh"),
            ("Diesel heating", "Terminal layovers", d_layover, "kWh"),
            ("Diesel heating", "Total", d_trips + d_deadhead + d_layover, "kWh"),
        ]
    kpis += [
        ("Charging", "Charging events", len(events), "events"),
        ("Charging", "Energy charged into batteries", e_charged, "kWh"),
        ("Charging", "Energy drawn from the grid", e_grid, "kWh"),
        ("Charging", f"Charging losses (eta = {config.CHARGING_EFFICIENCY:.2f})", e_grid - e_charged, "kWh"),
        ("Charging", "Battery balance (charged - consumed)", e_charged - e_battery, "kWh"),
        ("Charging", "Buses not fully recharged before next departure",
         int((events["shortfall_kwh"] > 1e-6).sum()), "buses"),
        ("Charging", "Missing overnight charging energy", events["shortfall_kwh"].sum(), "kWh"),

        ("Depot grid load", "Grid connection limit", config.GRID_LIMIT_MW, "MW"),
        ("Depot grid load", "Peak load, uncontrolled", peak_unc, "MW"),
        ("Depot grid load", "Peak load, smart charging", peak_smart, "MW"),
        ("Depot grid load", "Peak reduction by smart charging", (peak_unc - peak_smart) / peak_unc * 100, "%"),
        ("Depot grid load", "Time above limit, uncontrolled",
         (load["grid_load_mw_uncontrolled"] > config.GRID_LIMIT_MW).sum() * interval_h, "h"),
        ("Depot grid load", "Time above limit, smart charging",
         (load["grid_load_mw_smart"] > config.GRID_LIMIT_MW).sum() * interval_h, "h"),
    ]
    return kpis


def format_report(kpis: list) -> str:
    """Format the indicators as a plain-text report."""
    lines, section = [], None
    for sec, name, value, unit in kpis:
        if sec != section:
            lines.append(f"\n[{sec}]")
            section = sec
        number = f"{value:,.0f}" if unit in ("buses", "trips", "returns", "events") else f"{round(value, 2) + 0.0:,.2f}"
        lines.append(f"  {name:<45s} {number:>14s} {unit}")
    return "\n".join(lines).lstrip("\n")


def main() -> None:
    print(f"\n{'=' * 80}\nMODULE 05: SYSTEM KEY PERFORMANCE INDICATORS\n{'=' * 80}")
    config.RESULTS_SYSTEM_DIR.mkdir(parents=True, exist_ok=True)
    kpis = compute_kpis()

    pd.DataFrame(kpis, columns=["section", "indicator", "value", "unit"]) \
      .to_csv(config.RESULTS_SYSTEM_DIR / "05_system_kpis.csv", index=False)
    report = format_report(kpis)
    with open(config.RESULTS_SYSTEM_DIR / "05_system_kpis.txt", "w", encoding="utf-8") as f:
        f.write(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
