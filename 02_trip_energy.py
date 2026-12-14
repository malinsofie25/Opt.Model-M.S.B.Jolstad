"""
Module 02: energy demand of all revenue trips of the reference day.

Time definitions (per trip)
  scheduled duration T   arrival at the last stop - departure from the first stop
  standing time S        expected standing time at the intermediate stops:
                           GTFS dwell time > 0  -> the bus stands for the GTFS dwell time (probability 1)
                           GTFS dwell time = 0  -> stop_probability * dwell_time_s (stop service profile)
                         Time at the first and last stop belongs to the layover, not to the trip.
  moving time            T - S
  running speed          shape length / moving time   (commercial speed: shape length / T)

Energy components (per trip)
  traction               rolling, aerodynamic and gradient resistance along the shape at the trip speed
  traffic stop-and-go    shape length * TRAFFIC_EVENTS_PER_KM cycles
  stop stop-and-go       1 cycle for departure and arrival together + expected cycles at intermediate stops
  auxiliary loads        auxiliary power * T, reported as moving share (T - S) and standing share (S)

Inputs
  config.RESULTS_GTFS_DIR    shapes_cleaned_3d.csv, trips_refday.csv,
                             stop_times_refday.csv, routes_cleaned.csv

Outputs
  config.RESULTS_SYSTEM_DIR  02_trips_energy.csv         energy demand per trip
                             02_stops_energy.csv         standing energy and stop losses per stop event
                             02_shapes_energy_micro.csv  moving energy per shape point at the mean trip
                                                         speed of the shape (maps only)
"""

import numpy as np
import pandas as pd

import config
from energy_model import EnergyModel

TRIP_EXPORT_COLUMNS = [
    "route_id", "trip_id", "shape_id", "direction_id", "start_time_sec", "end_time_sec", "total_distance_m",
    "commercial_speed_kmh", "running_speed_kmh", "standing_time_s",
    "moving_traction_kwh", "moving_base_aux_kwh", "moving_heating_kwh", "moving_battery_heating_kwh",
    "moving_diesel_heating_kwh", "moving_btms_kwh", "moving_event_penalty_kwh",
    "idling_base_aux_kwh", "idling_heating_kwh", "idling_battery_heating_kwh", "idling_diesel_heating_kwh",
    "idling_btms_kwh", "stop_penalty_kwh", "total_energy_kwh", "consumption_kwh_per_km",
]


def gtfs_time_to_seconds(time_str) -> int:
    """
    Convert a GTFS time string (HH:MM:SS) to seconds after midnight. Times
    after midnight (e.g. 25:10:00) are converted without wrap-around.
    Raises ValueError for missing or malformed values.
    """
    if pd.isna(time_str):
        raise ValueError("Missing GTFS time value.")
    parts = str(time_str).strip().split(":")
    if len(parts) != 3:
        raise ValueError(f"Invalid GTFS time value: {time_str!r}")
    hours, minutes, seconds = (int(p) for p in parts)
    return hours * 3600 + minutes * 60 + seconds


def auxiliary_power_kw(model: EnergyModel) -> dict:
    """Return the auxiliary power components on revenue trips [kW]."""
    base, bat_heat, dsl_heat, btms = model.calculate_hvac_power_components(3600.0, is_deadhead=False)
    return {"base_aux": base / 1000.0, "battery_heating": bat_heat / 1000.0,
            "diesel_heating": dsl_heat / 1000.0, "btms": btms / 1000.0}


# =============================================================================
# STOP EVENTS AND TRIP TIMES
# =============================================================================
def build_stop_events(stop_times: pd.DataFrame, trips: pd.DataFrame, routes: pd.DataFrame,
                      model: EnergyModel) -> pd.DataFrame:
    """
    Return one row per stop event with the stop probability and the dwell
    time used in the standing time (see module docstring). Terminal stops
    get standing time 0 and half a stop-and-go cycle each.
    """
    route_category = dict(zip(routes["route_id"], routes["category"]))
    trip_category = trips.set_index("trip_id")["route_id"].map(route_category).fillna("unclassified")

    ev = stop_times.sort_values(["trip_id", "stop_sequence"]).reset_index(drop=True)
    ev["arr_sec"] = ev["arrival_time"].apply(gtfs_time_to_seconds)
    ev["dep_sec"] = ev["departure_time"].apply(gtfs_time_to_seconds)
    position = ev.groupby("trip_id").cumcount()
    n_stops = ev.groupby("trip_id")["stop_id"].transform("size")
    ev["is_terminal"] = (position == 0) | (position == n_stops - 1)

    params = trip_category.map(lambda c: model.get_stop_service_params(c)).reindex(ev["trip_id"]).to_numpy()
    p_s = np.array([p[0] for p in params])
    t_d = np.array([p[1] for p in params])

    gtfs_dwell = (ev["dep_sec"] - ev["arr_sec"]).to_numpy()
    ev["gtfs_dwell"] = ~ev["is_terminal"] & (gtfs_dwell > 0)
    ev["stop_probability"] = np.where(ev["is_terminal"], 0.5, np.where(ev["gtfs_dwell"], 1.0, p_s))
    ev["dwell_time_s"] = np.where(ev["is_terminal"], 0.0,
                                  np.where(ev["gtfs_dwell"], gtfs_dwell, p_s * t_d))
    return ev


def trip_times(events: pd.DataFrame) -> pd.DataFrame:
    """Return start, end, scheduled duration, standing time and number of stop-and-go cycles per trip."""
    grouped = events.groupby("trip_id")
    times = pd.DataFrame({
        "start_time_sec": grouped["dep_sec"].first(),
        "end_time_sec": grouped["arr_sec"].last(),
        "standing_time_s": grouped["dwell_time_s"].sum(),
        "stop_cycles": grouped["stop_probability"].sum(),
        "n_stops": grouped.size(),
    })
    times["duration_s"] = times["end_time_sec"] - times["start_time_sec"]
    return times.reset_index()


# =============================================================================
# ENERGY PER TRIP
# =============================================================================
def calculate_trip_energies(trips: pd.DataFrame, times: pd.DataFrame, shape_arrays: dict,
                            model: EnergyModel) -> pd.DataFrame:
    """Evaluate all energy components of every trip (see module docstring)."""
    aux = auxiliary_power_kw(model)
    trips = trips.merge(times, on="trip_id", how="left")
    records = []
    for trip in trips.itertuples(index=False):
        distances, gradients = shape_arrays[trip.shape_id]
        length_m = distances.sum()
        v_comm = model.calculate_commercial_speed_kmh(length_m, trip.duration_s)
        v_run = model.calculate_running_speed_kmh(length_m, trip.duration_s, trip.standing_time_s)
        speed = v_run if config.USE_DYNAMIC_RUNNING_SPEED else v_comm

        cycle_wh = model.calculate_stop_penalty_energy(speed) if speed > 0 else float("nan")
        moving_h = (trip.duration_s - trip.standing_time_s) / 3600.0
        standing_h = trip.standing_time_s / 3600.0
        records.append({
            "trip_id": trip.trip_id,
            "total_distance_m": length_m,
            "commercial_speed_kmh": v_comm,
            "running_speed_kmh": v_run,
            "moving_traction_kwh": model.calculate_traction_energy_profile(distances, gradients, speed).sum() / 1000.0
                                   if speed > 0 else float("nan"),
            "moving_event_penalty_kwh": model.calculate_traffic_event_penalty_energy(length_m, speed) / 1000.0,
            "stop_penalty_kwh": trip.stop_cycles * cycle_wh / 1000.0,
            "moving_base_aux_kwh": aux["base_aux"] * moving_h,
            "moving_battery_heating_kwh": aux["battery_heating"] * moving_h,
            "moving_diesel_heating_kwh": aux["diesel_heating"] * moving_h,
            "moving_btms_kwh": aux["btms"] * moving_h,
            "idling_base_aux_kwh": aux["base_aux"] * standing_h,
            "idling_battery_heating_kwh": aux["battery_heating"] * standing_h,
            "idling_diesel_heating_kwh": aux["diesel_heating"] * standing_h,
            "idling_btms_kwh": aux["btms"] * standing_h,
        })

    energy = trips.merge(pd.DataFrame(records), on="trip_id")
    energy["moving_heating_kwh"] = energy["moving_battery_heating_kwh"] + energy["moving_diesel_heating_kwh"]
    energy["idling_heating_kwh"] = energy["idling_battery_heating_kwh"] + energy["idling_diesel_heating_kwh"]
    energy["total_energy_kwh"] = (
        energy["moving_traction_kwh"] + energy["moving_event_penalty_kwh"] + energy["stop_penalty_kwh"]
        + energy["moving_base_aux_kwh"] + energy["moving_battery_heating_kwh"] + energy["moving_btms_kwh"]
        + energy["idling_base_aux_kwh"] + energy["idling_battery_heating_kwh"] + energy["idling_btms_kwh"]
    )
    energy["consumption_kwh_per_km"] = energy["total_energy_kwh"] / (energy["total_distance_m"] / 1000.0)
    return energy


def stop_event_energies(events: pd.DataFrame, energy: pd.DataFrame, model: EnergyModel) -> pd.DataFrame:
    """Return the standing energy and the stop-and-go loss of every stop event."""
    aux = auxiliary_power_kw(model)
    speed_col = "running_speed_kmh" if config.USE_DYNAMIC_RUNNING_SPEED else "commercial_speed_kmh"
    cycle_wh = energy.set_index("trip_id")[speed_col].map(lambda v: model.calculate_stop_penalty_energy(v))
    hours = events["dwell_time_s"] / 3600.0
    out = events[["trip_id", "stop_id", "stop_sequence", "dwell_time_s"]].copy()
    out["idling_base_aux_energy_wh"] = aux["base_aux"] * hours * 1000.0
    out["idling_battery_heating_energy_wh"] = aux["battery_heating"] * hours * 1000.0
    out["idling_diesel_heating_energy_wh"] = aux["diesel_heating"] * hours * 1000.0
    out["idling_heating_energy_wh"] = out["idling_battery_heating_energy_wh"] + out["idling_diesel_heating_energy_wh"]
    out["idling_btms_energy_wh"] = aux["btms"] * hours * 1000.0
    out["stop_penalty_energy_wh"] = events["stop_probability"] * events["trip_id"].map(cycle_wh)
    return out


def shape_micro_energies(shapes: pd.DataFrame, energy: pd.DataFrame, model: EnergyModel) -> pd.DataFrame:
    """
    Moving energy per shape point at the mean trip speed of the shape.
    Used for the route energy maps only.
    """
    aux = auxiliary_power_kw(model)
    speed_col = "running_speed_kmh" if config.USE_DYNAMIC_RUNNING_SPEED else "commercial_speed_kmh"
    mean_speed = energy.groupby("shape_id")[speed_col].mean()
    parts = []
    for shape_id, group in shapes.groupby("shape_id"):
        if shape_id not in mean_speed.index:
            continue
        v = mean_speed[shape_id]
        dist = group["dist_diff"].to_numpy()
        hours = np.where(dist > 0, dist / (v / 3.6) / 3600.0, 0.0)
        part = pd.DataFrame({
            "shape_id": shape_id,
            "shape_pt_sequence": group["shape_pt_sequence"].to_numpy(),
            "lat": group["shape_pt_lat"].to_numpy(),
            "lon": group["shape_pt_lon"].to_numpy(),
            "gradient_pct": group["gradient_pct"].to_numpy(),
            "segment_dist_m": dist,
            "traction_energy_wh": model.calculate_traction_energy_profile(dist, group["gradient_pct"].to_numpy(), v),
            "moving_base_aux_energy_wh": aux["base_aux"] * hours * 1000.0,
            "moving_battery_heating_energy_wh": aux["battery_heating"] * hours * 1000.0,
            "moving_diesel_heating_energy_wh": aux["diesel_heating"] * hours * 1000.0,
            "moving_btms_energy_wh": aux["btms"] * hours * 1000.0,
            "moving_event_penalty_energy_wh": dist / 1000.0 * config.TRAFFIC_EVENTS_PER_KM
                                              * model.calculate_stop_penalty_energy(v),
        })
        part["moving_heating_energy_wh"] = part["moving_battery_heating_energy_wh"] + part["moving_diesel_heating_energy_wh"]
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


# =============================================================================
# MAIN
# =============================================================================
def main() -> None:
    print(f"\n{'=' * 80}\nMODULE 02: TRIP ENERGY DEMAND\n{'=' * 80}")
    config.RESULTS_SYSTEM_DIR.mkdir(parents=True, exist_ok=True)
    model = EnergyModel()

    shapes = pd.read_csv(config.RESULTS_GTFS_DIR / "shapes_cleaned_3d.csv")
    trips = pd.read_csv(config.RESULTS_GTFS_DIR / "trips_refday.csv")
    stop_times = pd.read_csv(config.RESULTS_GTFS_DIR / "stop_times_refday.csv")
    routes = pd.read_csv(config.RESULTS_GTFS_DIR / "routes_cleaned.csv", dtype=str)

    # Shapes operated on the reference day: segment lengths and gradients
    shapes = shapes[shapes["shape_id"].isin(set(trips["shape_id"]))] \
        .sort_values(["shape_id", "shape_pt_sequence"]).reset_index(drop=True)
    shapes["dist_diff"] = shapes.groupby("shape_id")["shape_dist_traveled"].diff().fillna(0.0).clip(lower=0)
    shapes["gradient_pct"] = shapes["gradient_pct"].fillna(0.0)
    shape_arrays = {sid: (g["dist_diff"].to_numpy(), g["gradient_pct"].to_numpy())
                    for sid, g in shapes.groupby("shape_id")}

    n_trips_total = len(trips)
    trips = trips[trips["shape_id"].isin(shape_arrays)]
    n_without_shape = n_trips_total - len(trips)

    zero_length = [sid for sid, (dist, _) in shape_arrays.items() if dist.sum() <= 0]
    if zero_length:
        raise ValueError(f"{len(zero_length)} shape(s) operated on the reference day have zero length, "
                         f"e.g. {zero_length[:5]}")

    events = build_stop_events(stop_times[stop_times["trip_id"].isin(set(trips["trip_id"]))], trips, routes, model)
    times = trip_times(events)

    invalid = times[(times["duration_s"] <= 0) | (times["n_stops"] < 2)]
    if not invalid.empty:
        raise ValueError(f"{len(invalid)} trip(s) with non-positive scheduled duration or fewer than two stops, "
                         f"e.g. {invalid['trip_id'].head(5).tolist()}")

    energy = calculate_trip_energies(trips, times, shape_arrays, model)
    implausible = energy[energy["running_speed_kmh"].isna()]
    if not implausible.empty:
        raise ValueError(f"{len(implausible)} trip(s) with moving time below MIN_MOVING_TIME_FRACTION "
                         f"({config.MIN_MOVING_TIME_FRACTION}) of the scheduled duration, "
                         f"e.g. {implausible['trip_id'].head(5).tolist()}")

    energy[TRIP_EXPORT_COLUMNS].sort_values("start_time_sec") \
        .to_csv(config.RESULTS_SYSTEM_DIR / "02_trips_energy.csv", index=False)
    stop_event_energies(events, energy, model) \
        .to_csv(config.RESULTS_SYSTEM_DIR / "02_stops_energy.csv", index=False)
    shape_micro_energies(shapes, energy, model) \
        .to_csv(config.RESULTS_SYSTEM_DIR / "02_shapes_energy_micro.csv", index=False)

    intermediate = events[~events["is_terminal"]]
    print(f"Trips evaluated: {len(energy):,} of {n_trips_total:,} ({energy['shape_id'].nunique():,} shapes).")
    if n_without_shape:
        print(f"Warning: {n_without_shape} trip(s) without elevation-enriched shape excluded.")
    print(f"Intermediate stop events with GTFS dwell time > 0: {int(intermediate['gtfs_dwell'].sum()):,} of "
          f"{len(intermediate):,} ({intermediate['gtfs_dwell'].mean() * 100:.1f} %).")
    print(f"Standing time share of scheduled duration: "
          f"{energy['standing_time_s'].sum() / energy['duration_s'].sum() * 100:.1f} %.")
    print(f"Total energy demand of revenue trips: {energy['total_energy_kwh'].sum():,.1f} kWh.")


if __name__ == "__main__":
    main()
