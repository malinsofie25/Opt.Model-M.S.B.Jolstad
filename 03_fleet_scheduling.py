"""
Module 03: vehicle scheduling, state of charge and uncontrolled depot charging.

The revenue trips of the reference day are assigned to buses in order of
departure (greedy heuristic). An existing bus can reach the next trip by a
terminal layover (standing at the terminal, then deadheading to the first
stop) or by a depot return (deadhead to the depot, full recharge, deadhead
to the first stop). For each trip the feasible bus with the lowest
additional energy is chosen; otherwise a new bus is deployed from the
depot. After the last trip every bus returns to the depot and is
recharged overnight until its next depot departure. The reference day
repeats: the load profile is evaluated on a closed 24 h cycle.

Deadhead trips are evaluated on the great-circle distance multiplied by
CIRCUITY_FACTOR at constant speed AVG_DEADHEAD_SPEED_M_S. Charging is
uncontrolled: every bus charges at CHARGING_POWER_KW immediately after its
arrival at the depot.

Inputs
  config.RESULTS_SYSTEM_DIR  02_trips_energy.csv
  config.RESULTS_GTFS_DIR    stop_times_refday.csv, stops_cleaned.csv, routes_cleaned.csv

Outputs
  config.RESULTS_SYSTEM_DIR  03_fleet_blocks.csv      trip assignment and energy per trip and bus
                             03_charging_events.csv   depot charging events
                             03_soc_trajectory.csv    operating states and energy per bus
                             03_fleet_profile.csv     vehicles per state and uncontrolled depot load
                                                      per LOAD_PROFILE_INTERVAL_S
                             03_soc_violations.csv    operating states below MIN_SOC_LIMIT (empty if none)
"""

import numpy as np
import pandas as pd

import config
from energy_model import EnergyModel

E_FULL_KWH = config.BATTERY_CAPACITY_KWH * config.MAX_SOC_LIMIT
E_MIN_KWH = config.BATTERY_CAPACITY_KWH * config.MIN_SOC_LIMIT
DAY_S = 86400

STATE_CODES = {
    "REVENUE TRIP": 1,
    "DEPOT DEADHEAD (OUT)": 2, "INTERLINING DEADHEAD": 2, "DEPOT DEADHEAD (IN)": 2,
    "TERMINAL LAYOVER": 3,
    "DEPOT CHARGING": 4,
    "IDLE IN DEPOT": 5,
}
PROFILE_STATE_COLUMNS = {1: "vehicles_on_line", 2: "vehicles_deadhead", 3: "vehicles_layover",
                         4: "vehicles_charging", 5: "vehicles_idle_in_depot"}


def format_clock_time(seconds: float) -> str:
    """Format a time of the 24 h cycle as HH:MM."""
    hours, minutes = divmod(int(seconds % DAY_S // 60), 60)
    return f"{hours:02d}:{minutes:02d}"


# =============================================================================
# DEADHEAD TRIPS
# =============================================================================
def haversine_distance_m(lat1, lon1, lat2, lon2):
    """Great-circle distance [m] between two coordinates."""
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2) ** 2
    return config.EARTH_RADIUS_M * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))


def get_deadhead_metrics(lat_start, lon_start, lat_end, lon_end, model: EnergyModel):
    """
    Return (distance [m], duration [s], battery energy [kWh], diesel heating
    energy [kWh]) of an empty trip between two coordinates.
    Returns zeros if a coordinate is missing.
    """
    if pd.isna(lat_start) or pd.isna(lat_end):
        return 0.0, 0.0, 0.0, 0.0
    dist_m = haversine_distance_m(lat_start, lon_start, lat_end, lon_end) * config.CIRCUITY_FACTOR
    duration_s = dist_m / config.AVG_DEADHEAD_SPEED_M_S

    speed_kmh = config.AVG_DEADHEAD_SPEED_M_S * 3.6
    traction_wh = model.calculate_segment_traction_energy(dist_m, config.DEADHEAD_GRADIENT_PCT, speed_kmh,
                                                          is_deadhead=True)
    base_wh, bat_heat_wh, dsl_heat_wh, btms_wh = model.calculate_hvac_power_components(duration_s, is_deadhead=True)
    battery_kwh = (traction_wh + base_wh + bat_heat_wh + btms_wh) / 1000.0
    return dist_m, duration_s, battery_kwh, dsl_heat_wh / 1000.0


# =============================================================================
# INPUT AND NETWORK RESTRICTION
# =============================================================================
def load_fleet_input() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Return the trips sorted by departure with their first and last stop, the stops and the route names."""
    trips_energy = pd.read_csv(config.RESULTS_SYSTEM_DIR / "02_trips_energy.csv")
    stop_times = pd.read_csv(config.RESULTS_GTFS_DIR / "stop_times_refday.csv")
    stops = pd.read_csv(config.RESULTS_GTFS_DIR / "stops_cleaned.csv").set_index("stop_id")
    routes = pd.read_csv(config.RESULTS_GTFS_DIR / "routes_cleaned.csv", dtype=str)
    route_id_to_short_name = dict(zip(routes["route_id"], routes["route_short_name"]))

    terminals = stop_times.sort_values(by=["trip_id", "stop_sequence"]).groupby("trip_id").agg(
        start_stop_id=("stop_id", "first"), end_stop_id=("stop_id", "last")).reset_index()
    fleet_input = trips_energy.merge(terminals, on="trip_id", how="left") \
                              .sort_values(by="start_time_sec").reset_index(drop=True)
    return fleet_input, stops, route_id_to_short_name


def restrict_network(fleet_input: pd.DataFrame, route_id_to_short_name: dict) -> pd.DataFrame:
    """Apply SIMULATION_SELECTED_CATEGORIES, SIMULATION_SELECTED_ROUTES and SIMULATION_EXCLUDED_ROUTES."""
    selected = set()
    if config.SIMULATION_SELECTED_CATEGORIES:
        for category in config.SIMULATION_SELECTED_CATEGORIES:
            if category not in config.ROUTE_CATEGORIES:
                raise ValueError(f"Unknown route category '{category}'. "
                                 f"Valid options: {sorted(config.ROUTE_CATEGORIES)}")
            selected.update(config.ROUTE_CATEGORIES[category])
    if config.SIMULATION_SELECTED_ROUTES:
        selected.update(config.SIMULATION_SELECTED_ROUTES)
    selected = {str(r).strip() for r in selected}
    excluded = {str(r).strip() for r in (config.SIMULATION_EXCLUDED_ROUTES or set())}
    has_selection = bool(config.SIMULATION_SELECTED_CATEGORIES or config.SIMULATION_SELECTED_ROUTES)

    def keep(route_id) -> bool:
        if pd.isna(route_id):
            return False
        r = str(route_id).strip()
        short_name = route_id_to_short_name.get(r, r).strip()
        if short_name in excluded:
            return False
        return short_name in selected if has_selection else True

    return fleet_input[fleet_input["route_id"].apply(keep)].reset_index(drop=True)


# =============================================================================
# VEHICLE SCHEDULING
# =============================================================================
def stop_coordinates(stops: pd.DataFrame, stop_id) -> tuple[float, float]:
    """Return (lat, lon) of a stop, or (nan, nan) if it is unknown."""
    if stop_id in stops.index:
        return stops.loc[stop_id, "stop_lat"], stops.loc[stop_id, "stop_lon"]
    return np.nan, np.nan


def deadhead(lat_start, lon_start, lat_end, lon_end, model: EnergyModel) -> dict:
    """Deadhead trip as a dict with distance_m, time_s, energy_kwh (battery) and diesel_kwh."""
    dist_m, time_s, energy_kwh, diesel_kwh = get_deadhead_metrics(lat_start, lon_start, lat_end, lon_end, model)
    return {"distance_m": dist_m, "time_s": time_s, "energy_kwh": energy_kwh, "diesel_kwh": diesel_kwh}


def overnight_feasible(bus: dict, trip, energy_after_trip: float, reserve: dict) -> bool:
    """
    True if the bus can return to the depot after the trip and be fully
    recharged before its next depot departure (first departure + 24 h),
    assuming it serves no further trip. Keeps the repeating day consistent.
    """
    deficit_kwh = E_FULL_KWH - (energy_after_trip - reserve["energy_kwh"])
    ready_s = trip.end_time_sec + reserve["time_s"] + max(0.0, deficit_kwh) / config.CHARGING_POWER_KW * 3600.0
    return ready_s <= bus["first_departure"] + DAY_S


def evaluate_terminal_layover(bus: dict, trip, to_start: dict, reserve: dict, aux: dict) -> dict:
    """
    Connection 'terminal layover': the bus stands at the terminal of its last
    trip and then deadheads directly to the first stop of the trip.

    Time:      available_at + deadhead time <= departure
    Energy:    E - deadhead - standing heating - trip - reserve >= E_min
    Overnight: full recharge possible before the next depot departure
    """
    standing_s = trip.start_time_sec - bus["available_at"] - to_start["time_s"]
    standing_kwh = aux["battery_kw"] * standing_s / 3600.0
    energy_after_trip = bus["energy_kwh"] - to_start["energy_kwh"] - standing_kwh - trip.total_energy_kwh
    return {
        "kind": "terminal_layover",
        "time_ok": standing_s >= 0,
        "energy_ok": energy_after_trip - reserve["energy_kwh"] >= E_MIN_KWH,
        "overnight_ok": overnight_feasible(bus, trip, energy_after_trip, reserve),
        "cost_kwh": to_start["energy_kwh"] + standing_kwh,
        "standing_s": standing_s,
        "standing_kwh": standing_kwh,
        "standing_diesel_kwh": aux["diesel_kw"] * standing_s / 3600.0,
        "legs": [to_start],
    }


def evaluate_depot_return(bus: dict, trip, to_depot: dict, from_depot: dict, reserve: dict) -> dict:
    """
    Connection 'depot return': the bus deadheads to the depot, is charged to
    MAX_SOC_LIMIT at CHARGING_POWER_KW and deadheads to the first stop of the trip.

    Time:      available_at + deadhead in + full charge + deadhead out <= departure
    Energy:    E - deadhead in >= E_min                               (reach the depot)
               E_full - deadhead out - trip - reserve >= E_min         (after charging)
    Overnight: full recharge possible before the next depot departure
    """
    energy_after_trip = E_FULL_KWH - from_depot["energy_kwh"] - trip.total_energy_kwh
    arrival_energy = bus["energy_kwh"] - to_depot["energy_kwh"]
    charge_kwh = max(0.0, E_FULL_KWH - arrival_energy)
    charge_s = charge_kwh / config.CHARGING_POWER_KW * 3600.0
    cycle_s = to_depot["time_s"] + charge_s + from_depot["time_s"]
    return {
        "kind": "depot_return",
        "time_ok": bus["available_at"] + cycle_s <= trip.start_time_sec,
        "energy_ok": arrival_energy >= E_MIN_KWH and energy_after_trip - reserve["energy_kwh"] >= E_MIN_KWH,
        "overnight_ok": overnight_feasible(bus, trip, energy_after_trip, reserve),
        "cost_kwh": to_depot["energy_kwh"] + from_depot["energy_kwh"],
        "standing_s": 0.0,
        "standing_kwh": 0.0,
        "standing_diesel_kwh": 0.0,
        "legs": [to_depot, from_depot],
        "charge_kwh": charge_kwh,
        "charge_s": charge_s,
    }


def choose_connection(layover: dict, depot: dict):
    """
    Choose the connection of one bus to a trip, or None if neither is feasible.

    If both connections are feasible, the one with the lower additional
    energy is chosen (the terminal layover in case of equal energy).
    """
    depot_ok = depot["time_ok"] and depot["energy_ok"] and depot["overnight_ok"]
    layover_ok = layover["time_ok"] and layover["energy_ok"] and layover["overnight_ok"]
    if depot_ok and (not layover_ok or depot["cost_kwh"] < layover["cost_kwh"]):
        return depot
    if layover_ok:
        return layover
    return None


def schedule_fleet(fleet_input: pd.DataFrame, stops: pd.DataFrame, model: EnergyModel):
    """
    Assign all trips to buses (greedy, in order of departure) and record
    blocks, charging events and the operating state trajectory of every bus.

    For each trip every existing bus is evaluated with the connections
    'terminal layover' and 'depot return' (see the evaluate_* functions).
    Every connection keeps an energy reserve for the deadhead from the end
    of the trip back to the depot and must allow a full recharge before the
    next depot departure of the bus (repeating day). The feasible bus with the lowest
    additional energy (deadhead plus standing heating) is chosen; if no bus
    is feasible, a new bus is deployed from the depot.

    Returns
    -------
    (vehicles, blocks, charging_events, trajectory) where vehicles maps the
    vehicle id to its end-of-service state and the other three are lists of
    records.
    """
    base_wh, bat_wh, dsl_wh, btms_wh = model.calculate_hvac_power_components(3600, is_deadhead=False)
    aux = {"battery_kw": (base_wh + bat_wh + btms_wh) / 1000.0, "diesel_kw": dsl_wh / 1000.0}
    depot = (config.DEPOT_LAT, config.DEPOT_LON)

    vehicles, blocks, charging_events, trajectory = {}, [], [], []

    def add_state(vehicle_id, start, end, state, energy_delta, energy_after, details):
        trajectory.append({"vehicle_id": vehicle_id, "start_time_sec": start, "end_time_sec": end, "state": state,
                           "energy_delta_kwh": energy_delta,
                           "soc_percent": energy_after / config.BATTERY_CAPACITY_KWH * 100, "details": details})

    for trip in fleet_input.itertuples(index=False):
        start_stop = stop_coordinates(stops, trip.start_stop_id)
        end_stop = stop_coordinates(stops, trip.end_stop_id)
        from_depot = deadhead(*depot, *start_stop, model)
        reserve = deadhead(*end_stop, *depot, model)

        # --- Best connection among existing buses ---------------------------------
        best_id, best = None, None
        for v_id, bus in vehicles.items():
            if bus["available_at"] + config.MIN_LAYOVER_TIME_S > trip.start_time_sec:
                continue
            to_start = deadhead(*bus["location"], *start_stop, model)
            if bus["available_at"] + to_start["time_s"] > trip.start_time_sec:
                continue
            layover = evaluate_terminal_layover(bus, trip, to_start, reserve, aux)
            depot_ret = evaluate_depot_return(bus, trip, deadhead(*bus["location"], *depot, model),
                                              from_depot, reserve)
            option = choose_connection(layover, depot_ret)
            if option is not None and (best is None or option["cost_kwh"] < best["cost_kwh"]):
                best_id, best = v_id, option

        # --- New bus if no existing bus is feasible -------------------------------
        if best is None:
            # A new bus is deployed even if a fully charged bus cannot serve the trip
            # within the state-of-charge limits; such violations are reported in main().
            best_id = f"Bus_{len(vehicles) + 1}"
            vehicles[best_id] = {"energy_kwh": E_FULL_KWH, "available_at": 0.0, "location": depot,
                                 "first_departure": trip.start_time_sec - from_depot["time_s"]}
            best = {"kind": "new_vehicle", "cost_kwh": from_depot["energy_kwh"], "standing_s": 0.0,
                    "standing_kwh": 0.0, "standing_diesel_kwh": 0.0, "legs": [from_depot]}

        bus = vehicles[best_id]
        t_cur, e_cur = bus["available_at"], bus["energy_kwh"]

        # --- Operating states before the trip -------------------------------------
        if best["kind"] == "depot_return":
            to_depot, out = best["legs"]
            add_state(best_id, t_cur, t_cur + to_depot["time_s"], "DEPOT DEADHEAD (IN)",
                      -to_depot["energy_kwh"], e_cur - to_depot["energy_kwh"], "Return to depot")
            t_cur += to_depot["time_s"]
            e_cur -= to_depot["energy_kwh"]
            charging_events.append({
                "vehicle_id": best_id, "arrival_time_sec": t_cur, "charge_duration_sec": best["charge_s"],
                "energy_charged_kwh": best["charge_kwh"],
                "energy_from_grid_kwh": best["charge_kwh"] / config.CHARGING_EFFICIENCY,
                "next_dispatch_time_sec": trip.start_time_sec - out["time_s"],
                "shortfall_kwh": 0.0,
            })
            add_state(best_id, t_cur, t_cur + best["charge_s"], "DEPOT CHARGING", best["charge_kwh"], E_FULL_KWH,
                      f"{config.CHARGING_POWER_KW:.0f} kW charging")
            t_cur += best["charge_s"]
            e_cur = E_FULL_KWH

        if best["kind"] == "terminal_layover":
            out = best["legs"][0]
            if best["standing_s"] > 0:
                add_state(best_id, t_cur, t_cur + best["standing_s"], "TERMINAL LAYOVER", -best["standing_kwh"],
                          e_cur - best["standing_kwh"], "Standing at terminal")
                t_cur += best["standing_s"]
                e_cur -= best["standing_kwh"]
            if out["time_s"] > 0:
                add_state(best_id, t_cur, t_cur + out["time_s"], "INTERLINING DEADHEAD", -out["energy_kwh"],
                          e_cur - out["energy_kwh"], "Deadhead between terminals")
                e_cur -= out["energy_kwh"]
        else:
            out = best["legs"][-1]
            departure = trip.start_time_sec - out["time_s"]
            if departure > t_cur:
                add_state(best_id, t_cur, departure, "IDLE IN DEPOT", 0.0, e_cur, "Standby")
            add_state(best_id, departure, trip.start_time_sec, "DEPOT DEADHEAD (OUT)", -out["energy_kwh"],
                      e_cur - out["energy_kwh"], "Deadhead from depot")
            e_cur -= out["energy_kwh"]

        e_cur -= trip.total_energy_kwh
        add_state(best_id, trip.start_time_sec, trip.end_time_sec, "REVENUE TRIP", -trip.total_energy_kwh, e_cur,
                  f"Trip ID: {trip.trip_id}")

        bus["energy_kwh"], bus["available_at"], bus["location"] = e_cur, trip.end_time_sec, end_stop
        blocks.append({
            "vehicle_id": best_id, "route_id": trip.route_id, "trip_id": trip.trip_id,
            "start_time_sec": trip.start_time_sec, "end_time_sec": trip.end_time_sec,
            "trip_energy_kwh": trip.total_energy_kwh,
            "deadhead_energy_kwh": sum(leg["energy_kwh"] for leg in best["legs"]),
            "deadhead_diesel_kwh": sum(leg["diesel_kwh"] for leg in best["legs"]),
            "deadhead_distance_km": sum(leg["distance_m"] for leg in best["legs"]) / 1000.0,
            "layover_heating_kwh": best["standing_kwh"], "layover_diesel_kwh": best["standing_diesel_kwh"],
            "remaining_soc": e_cur / config.BATTERY_CAPACITY_KWH, "operation_type": best["kind"],
        })

    return vehicles, blocks, charging_events, trajectory


def add_end_of_day_returns(vehicles: dict, blocks: list, charging_events: list, trajectory: list,
                           model: EnergyModel) -> None:
    """
    Return every bus to the depot after its last trip and create the
    overnight charging event.

    The reference day repeats, so the overnight charging must be completed
    by the next depot departure of the same bus: its first depot departure
    of the day plus 24 h. If the full recharge does not fit into this
    window, charging stops at the departure and the missing energy is
    recorded as shortfall_kwh.
    """
    first_departure = {}
    for state in trajectory:
        if state["state"] == "DEPOT DEADHEAD (OUT)":
            v_id = state["vehicle_id"]
            first_departure[v_id] = min(first_departure.get(v_id, np.inf), state["start_time_sec"])

    for v_id, v in vehicles.items():
        _, dh_time, return_energy, return_diesel = get_deadhead_metrics(
            *v["location"], config.DEPOT_LAT, config.DEPOT_LON, model)
        if dh_time > 0:
            trajectory.append({"vehicle_id": v_id, "start_time_sec": v["available_at"],
                               "end_time_sec": v["available_at"] + dh_time, "state": "DEPOT DEADHEAD (IN)",
                               "energy_delta_kwh": -return_energy,
                               "soc_percent": ((v["energy_kwh"] - return_energy) / config.BATTERY_CAPACITY_KWH) * 100,
                               "details": "End of Day Return"})
            for block in reversed(blocks):
                if block["vehicle_id"] == v_id:
                    block["deadhead_energy_kwh"] += return_energy
                    block["deadhead_diesel_kwh"] += return_diesel
                    block["deadhead_distance_km"] += (dh_time * config.AVG_DEADHEAD_SPEED_M_S) / 1000.0
                    block["remaining_soc"] = (v["energy_kwh"] - return_energy) / config.BATTERY_CAPACITY_KWH
                    break

        v["energy_kwh"] -= return_energy
        arrival = v["available_at"] + dh_time
        energy_needed = E_FULL_KWH - v["energy_kwh"]
        if energy_needed <= config.OVERNIGHT_CHARGE_THRESHOLD_KWH:
            continue

        deadline = first_departure[v_id] + DAY_S
        full_charge_s = energy_needed / config.CHARGING_POWER_KW * 3600.0
        charge_s = min(full_charge_s, max(0.0, deadline - arrival))
        charged_kwh = config.CHARGING_POWER_KW * charge_s / 3600.0
        trajectory.append({"vehicle_id": v_id, "start_time_sec": arrival, "end_time_sec": arrival + charge_s,
                           "state": "DEPOT CHARGING", "energy_delta_kwh": charged_kwh,
                           "soc_percent": (v["energy_kwh"] + charged_kwh) / config.BATTERY_CAPACITY_KWH * 100,
                           "details": "Overnight Charge"})
        charging_events.append({
            "vehicle_id": v_id,
            "arrival_time_sec": arrival,
            "charge_duration_sec": charge_s,
            "energy_charged_kwh": charged_kwh,
            "energy_from_grid_kwh": charged_kwh / config.CHARGING_EFFICIENCY,
            "next_dispatch_time_sec": deadline,
            "shortfall_kwh": energy_needed - charged_kwh,
        })


# =============================================================================
# FLEET STATE AND DEPOT LOAD PROFILE
# =============================================================================
def build_fleet_profile(trajectory: pd.DataFrame) -> pd.DataFrame:
    """
    Resolve the operating state of every bus and the uncontrolled depot grid
    load (DEPOT_BASELOAD_KW plus CHARGING_POWER_GRID_KW per charging bus) at
    1 s resolution on the closed 24 h cycle and average both over
    LOAD_PROFILE_INTERVAL_S. Times after midnight are mapped onto the early
    hours of the cycle. Times without a recorded operating state count as
    idle in depot.
    """
    interval_s = config.LOAD_PROFILE_INTERVAL_S
    n_intervals = DAY_S // interval_s

    vehicle_ids = trajectory["vehicle_id"].unique()
    vehicle_index = {v: i for i, v in enumerate(vehicle_ids)}
    states = np.full((len(vehicle_ids), DAY_S), STATE_CODES["IDLE IN DEPOT"], dtype=np.int8)
    grid_kw = np.full(DAY_S, config.DEPOT_BASELOAD_KW)

    for row in trajectory[trajectory["state"] != "IDLE IN DEPOT"].itertuples(index=False):
        start_s, end_s = int(round(row.start_time_sec)), int(round(row.end_time_sec))
        if end_s <= start_s:
            continue
        if end_s - start_s > DAY_S:
            raise ValueError(f"State '{row.state}' of {row.vehicle_id} lasts longer than 24 h.")
        idx = np.arange(start_s, end_s) % DAY_S
        states[vehicle_index[row.vehicle_id], idx] = STATE_CODES[row.state]
        if row.state == "DEPOT CHARGING":
            grid_kw[idx] += config.CHARGING_POWER_GRID_KW

    profile = {"time_stamp": [format_clock_time(i * interval_s) for i in range(n_intervals)]}
    for code, column in PROFILE_STATE_COLUMNS.items():
        counts = (states == code).sum(axis=0)
        profile[column] = counts.reshape(n_intervals, interval_s).mean(axis=1)
    profile["grid_load_mw"] = grid_kw.reshape(n_intervals, interval_s).mean(axis=1) / 1000.0
    profile["depot_baseload_mw"] = np.full(n_intervals, config.DEPOT_BASELOAD_KW / 1000.0)
    return pd.DataFrame(profile)


# =============================================================================
# MAIN
# =============================================================================
def main() -> None:
    print(f"\n{'=' * 80}\nMODULE 03: FLEET SCHEDULING AND UNCONTROLLED CHARGING\n{'=' * 80}")
    config.RESULTS_SYSTEM_DIR.mkdir(parents=True, exist_ok=True)
    model = EnergyModel()

    fleet_input, stops, route_id_to_short_name = load_fleet_input()
    fleet_input = restrict_network(fleet_input, route_id_to_short_name)
    print(f"Trips simulated: {len(fleet_input):,}")

    vehicles, blocks, charging_events, trajectory = schedule_fleet(fleet_input, stops, model)
    add_end_of_day_returns(vehicles, blocks, charging_events, trajectory, model)

    blocks = pd.DataFrame(blocks, columns=[
        "vehicle_id", "route_id", "trip_id", "start_time_sec", "end_time_sec", "trip_energy_kwh",
        "deadhead_energy_kwh", "deadhead_diesel_kwh", "deadhead_distance_km", "layover_heating_kwh",
        "layover_diesel_kwh", "remaining_soc", "operation_type"])
    charging_events = pd.DataFrame(charging_events, columns=[
        "vehicle_id", "arrival_time_sec", "charge_duration_sec", "energy_charged_kwh",
        "energy_from_grid_kwh", "next_dispatch_time_sec", "shortfall_kwh"])
    trajectory = pd.DataFrame(trajectory, columns=[
        "vehicle_id", "start_time_sec", "end_time_sec", "state", "energy_delta_kwh", "soc_percent", "details"])
    profile = build_fleet_profile(trajectory)

    blocks.to_csv(config.RESULTS_SYSTEM_DIR / "03_fleet_blocks.csv", index=False)
    charging_events.to_csv(config.RESULTS_SYSTEM_DIR / "03_charging_events.csv", index=False)
    trajectory.to_csv(config.RESULTS_SYSTEM_DIR / "03_soc_trajectory.csv", index=False)
    profile.to_csv(config.RESULTS_SYSTEM_DIR / "03_fleet_profile.csv", index=False)

    print(f"Buses: {len(vehicles)}, charging events: {len(charging_events)}, "
          f"uncontrolled depot peak load: {profile['grid_load_mw'].max():.2f} MW.")

    short = charging_events[charging_events["shortfall_kwh"] > 1e-6]
    if not short.empty:
        print(f"Warning: {len(short)} bus(es) cannot be fully recharged before their next depot departure "
              f"(missing energy {short['shortfall_kwh'].sum():,.1f} kWh in total, "
              f"maximum {short['shortfall_kwh'].max():,.1f} kWh).")

    # States in which a bus falls below the minimum state of charge
    soc_min_pct = config.MIN_SOC_LIMIT * 100
    violations = trajectory[trajectory["soc_percent"] < soc_min_pct - 1e-6].copy()
    violations.to_csv(config.RESULTS_SYSTEM_DIR / "03_soc_violations.csv", index=False)
    if not violations.empty:
        trip_ids = violations["details"].str.extract(r"Trip ID: (.+)")[0].dropna()
        print(f"Warning: {violations['vehicle_id'].nunique()} bus(es) fall below SoC_min = {soc_min_pct:.0f} % "
              f"in {len(violations)} state(s) (lowest SoC {violations['soc_percent'].min():.1f} %, "
              f"{len(trip_ids)} revenue trip(s)); details in 03_soc_violations.csv.")


if __name__ == "__main__":
    main()
