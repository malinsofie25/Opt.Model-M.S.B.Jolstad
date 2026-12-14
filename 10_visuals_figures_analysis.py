"""
Module 10: figures, maps and route-level analysis.

Optional post-processing of the results of modules 01 to 05 (switch
RUN_VISUALS_FIGURES_ANALYSIS). The module does not change any simulation
result.

Figures (config.RESULTS_FIGS_DIR, format FIGURE_FORMAT)
  fleet_state_profile          vehicles per operating state over time
  depot_load_uncontrolled      uncontrolled depot grid load
  depot_load_smart_charging    uncontrolled vs. smart charging depot grid load
  energy_by_operation          battery energy by revenue driving, deadheading, layover
  energy_traction_breakdown    traction vs. stop and traffic stop-and-go losses
  energy_auxiliary_breakdown   cabin heating, BTMS and base auxiliaries
  energy_consumption_profile   battery energy consumption per ANALYSIS_BIN_S

Interactive maps (config.RESULTS_FIGS_DIR, HTML)
  map_network_categories       stops and routes by category
  map_network_elevation        elevation of the operated network
  map_corridor_gradients       road gradients of VISUALIZATION_TARGET_SHAPES
  map_route_explorer           every route as a separate layer
  map_route_energy_<route>     segment and stop energy of VISUALIZATION_TARGET_SHAPES

Tables (config.RESULTS_SYSTEM_DIR)
  10_route_energy.csv          energy per route (revenue, deadhead, layover)
  10_route_kinematics.csv      speeds and time shares per route
  10_category_kinematics.csv   speeds and time shares per route category
"""

import branca.colormap as cm
import folium
import matplotlib
import numpy as np
import pandas as pd
from folium.plugins import MarkerCluster

matplotlib.use("Agg")
matplotlib.rcParams["svg.fonttype"] = "none"  # keep text editable in SVG files
import matplotlib.pyplot as plt  # noqa: E402

import config  # noqa: E402

DAY_S = 86400
COLORS = config.PLOT_COLORS
FONTS = config.PLOT_FONT_SIZES
SYS = config.RESULTS_SYSTEM_DIR
GTFS = config.RESULTS_GTFS_DIR


# =============================================================================
# HELPERS
# =============================================================================
def save_figure(fig, name: str) -> None:
    """Save a matplotlib figure to RESULTS_FIGS_DIR and close it."""
    path = config.RESULTS_FIGS_DIR / f"{name}.{config.FIGURE_FORMAT}"
    fig.savefig(path, dpi=config.FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  {path.name}")


def format_time_axis(ax, time_labels, interval_s: int) -> None:
    """Label the x-axis of a time series with clock times every two hours."""
    x = np.arange(len(time_labels))
    step = max(1, int(7200 / interval_s))
    ax.set_xticks(x[::step])
    ax.set_xticklabels(np.asarray(time_labels)[::step], rotation=45, fontsize=FONTS["tick"])
    ax.set_xlim(0, len(time_labels) - 1)
    ax.set_xlabel("Time of day (hh:mm)", fontsize=FONTS["axis"], labelpad=8)
    ax.tick_params(axis="y", labelsize=FONTS["tick"])


def service_start_s(trajectory: pd.DataFrame) -> int:
    """
    Time of the first depot departure of the morning service, rounded down
    to ANALYSIS_BIN_S. Time-series figures of the 24 h cycle start here, so
    that they read as one operating day (pull-out, service, return,
    overnight charging). Night services after midnight appear at the end.
    """
    first = trajectory.loc[trajectory["state"] == "DEPOT DEADHEAD (OUT)", "start_time_sec"].min() % DAY_S
    return int(first // config.ANALYSIS_BIN_S * config.ANALYSIS_BIN_S)


def rotate_cycle(df: pd.DataFrame, start_s: int) -> pd.DataFrame:
    """Rotate a 24 h profile (one row per LOAD_PROFILE_INTERVAL_S, starting at 00:00) to begin at start_s."""
    k = start_s // config.LOAD_PROFILE_INTERVAL_S
    return pd.concat([df.iloc[k:], df.iloc[:k]], ignore_index=True)


def base_map(location=None, zoom: int = None) -> folium.Map:
    """Return a folium map with the configured base tiles."""
    m = folium.Map(location=location or config.MAP_CENTER, zoom_start=zoom or config.MAP_ZOOM, tiles=None)
    folium.TileLayer(tiles=config.MAP_TILE_URL, attr=config.MAP_TILE_ATTRIBUTION,
                     max_zoom=19, max_native_zoom=16, control=False).add_to(m)
    return m


def save_map(m: folium.Map, name: str) -> None:
    """Save a folium map to RESULTS_FIGS_DIR."""
    path = config.RESULTS_FIGS_DIR / f"{name}.html"
    m.save(str(path))
    print(f"  {path.name}")


def category_label(category: str) -> str:
    return config.CATEGORY_LABELS.get(category, category.capitalize())


def first_trip_stops(shape_id: str, trips_refday: pd.DataFrame, stop_times: pd.DataFrame,
                     stops: pd.DataFrame) -> pd.DataFrame:
    """Return the stops (with coordinates) of the first reference-day trip on a shape."""
    trip_ids = trips_refday.loc[trips_refday["shape_id"] == shape_id, "trip_id"]
    if trip_ids.empty:
        raise ValueError(f"Shape {shape_id} (VISUALIZATION_TARGET_SHAPES) has no trip on the reference day.")
    trip_stops = stop_times[stop_times["trip_id"] == trip_ids.iloc[0]].sort_values("stop_sequence")
    return trip_stops.merge(stops[["stop_id", "stop_name", "stop_lat", "stop_lon"]], on="stop_id", how="left")


def add_terminus_markers(layer, trip_stops: pd.DataFrame, prefix: str = "") -> None:
    """Add start and end markers of a trip to a map layer."""
    first, last = trip_stops.iloc[0], trip_stops.iloc[-1]
    folium.Marker([first["stop_lat"], first["stop_lon"]], popup=f"<b>{prefix}Start:</b> {first['stop_name']}",
                  icon=folium.Icon(color="green", icon="play", prefix="fa")).add_to(layer)
    folium.Marker([last["stop_lat"], last["stop_lon"]], popup=f"<b>{prefix}End:</b> {last['stop_name']}",
                  icon=folium.Icon(color="red", icon="stop", prefix="fa")).add_to(layer)


# =============================================================================
# DATA
# =============================================================================
def load_allocated_trips(trips_refday: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Return (allocated, trips_energy): the fleet blocks with the energy
    components, route name and category of their trips (one row per revenue
    trip), and the trip energy table with route name and category.
    """
    blocks = pd.read_csv(SYS / "03_fleet_blocks.csv")
    trips_energy = pd.read_csv(SYS / "02_trips_energy.csv")
    trips_energy = trips_energy.merge(trips_refday[["trip_id", "route_short_name", "category"]],
                                      on="trip_id", how="left")
    trips_energy["category"] = trips_energy["category"].fillna("unclassified")

    components = ["trip_id", "route_short_name", "category", "total_distance_m",
                  "moving_traction_kwh", "stop_penalty_kwh", "moving_event_penalty_kwh",
                  "moving_heating_kwh", "idling_heating_kwh", "moving_btms_kwh", "idling_btms_kwh",
                  "moving_base_aux_kwh", "idling_base_aux_kwh"]
    allocated = blocks.merge(trips_energy[components], on="trip_id", how="left")
    allocated["category"] = allocated["category"].fillna("unclassified")
    allocated["total_battery_kwh"] = (allocated["trip_energy_kwh"] + allocated["deadhead_energy_kwh"]
                                      + allocated["layover_heating_kwh"])
    return allocated, trips_energy


# =============================================================================
# TIME SERIES FIGURES
# =============================================================================
def plot_fleet_state_profile(profile: pd.DataFrame) -> None:
    """Stacked number of vehicles per operating state."""
    states = [("vehicles_on_line", "Revenue service", COLORS["blue"], 0.90),
              ("vehicles_deadhead", "Deadhead / interlining", COLORS["blue"], 0.45),
              ("vehicles_layover", "Terminal layover", COLORS["green"], 0.90),
              ("vehicles_charging", "Charging in depot", COLORS["green"], 0.45),
              ("vehicles_idle_in_depot", "Idle in depot", COLORS["gray_fill"], 0.85)]
    x = np.arange(len(profile))
    data = [profile[c] for c, _, _, _ in states]

    fig, ax = plt.subplots(figsize=(13, 6.5))
    polys = ax.stackplot(x, *data, labels=[s[1] for s in states], colors=[s[2] for s in states])
    for poly, (_, _, _, alpha) in zip(polys, states):
        poly.set_alpha(alpha)
    ax.plot(x, sum(data[:4]), color=COLORS["green"], linewidth=1.0, zorder=3)  # edge between charging and idle

    ax.set_ylabel("Number of vehicles", fontsize=FONTS["axis"])
    ax.set_ylim(0, sum(data).max() * 1.05)
    format_time_axis(ax, profile["time_stamp"], config.LOAD_PROFILE_INTERVAL_S)
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(loc="upper right", fontsize=FONTS["legend"], framealpha=0.9)
    save_figure(fig, "fleet_state_profile")


def plot_depot_load_uncontrolled(profile: pd.DataFrame) -> None:
    """Uncontrolled depot grid load with its peak."""
    x = np.arange(len(profile))
    load, base = profile["grid_load_mw"], profile["depot_baseload_mw"]
    peak_idx = int(load.argmax())

    fig, ax = plt.subplots(figsize=(13, 5))
    ax.fill_between(x, 0, base, color=COLORS["blue"], alpha=0.4, label="Depot base load")
    ax.plot(x, base, color=COLORS["blue"], linewidth=1.5, linestyle=":")
    ax.fill_between(x, base, load, color=COLORS["purple"], alpha=0.25, label="Uncontrolled charging")
    ax.plot(x, load, color=COLORS["purple"], linewidth=2.5)
    # Annotation and legend on opposite sides of the peak
    peak_on_right = peak_idx > len(profile) / 2
    ax.scatter(peak_idx, load.iloc[peak_idx], color=COLORS["purple"], s=50, zorder=5)
    ax.annotate(f"Peak load {load.iloc[peak_idx]:.2f} MW\nat {profile['time_stamp'].iloc[peak_idx]}",
                xy=(peak_idx, load.iloc[peak_idx]), xytext=(-150 if peak_on_right else 30, 15),
                textcoords="offset points", arrowprops=dict(arrowstyle="->", color=COLORS["purple"], lw=1.2),
                fontweight="bold", color=COLORS["purple"], fontsize=FONTS["legend"])
    ax.axhline(config.GRID_LIMIT_MW, color=COLORS["gray_line"], linewidth=1.0, zorder=1,
               label=f"Grid connection limit ({config.GRID_LIMIT_MW:.1f} MW)")

    ax.set_ylabel("Depot grid load (MW)", fontsize=FONTS["axis"])
    ax.set_ylim(0, max(load.max(), config.GRID_LIMIT_MW) * 1.25)
    format_time_axis(ax, profile["time_stamp"], config.LOAD_PROFILE_INTERVAL_S)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="upper left" if peak_on_right else "upper right", fontsize=FONTS["legend"], framealpha=0.9)
    save_figure(fig, "depot_load_uncontrolled")


def plot_depot_load_smart(smart: pd.DataFrame) -> None:
    """Uncontrolled vs. smart charging depot grid load."""
    x = np.arange(len(smart))
    base = smart["depot_baseload_mw"]
    unc, sm = smart["grid_load_mw_uncontrolled"], smart["grid_load_mw_smart"]

    fig, ax = plt.subplots(figsize=(13, 6))
    ax.fill_between(x, 0, base, color=COLORS["blue"], alpha=0.4, label="Depot base load")
    ax.plot(x, base, color=COLORS["blue"], linewidth=1.5, linestyle=":")
    ax.fill_between(x, base, unc, color=COLORS["purple"], alpha=0.12,
                    label=f"Uncontrolled charging (peak {unc.max():.2f} MW)")
    ax.plot(x, unc, color=COLORS["purple"], linewidth=1.5, linestyle="--")
    ax.fill_between(x, base, sm, color=COLORS["green"], alpha=0.4,
                    label=f"Smart charging (peak {sm.max():.2f} MW)")
    ax.plot(x, sm, color=COLORS["green"], linewidth=2.5)
    ax.axhline(config.GRID_LIMIT_MW, color=COLORS["gray_line"], linewidth=1.0, zorder=1,
               label=f"Grid connection limit ({config.GRID_LIMIT_MW:.1f} MW)")

    legend_headroom_mw = 4.0
    ax.set_ylabel("Depot grid load (MW)", fontsize=FONTS["axis"])
    ax.set_ylim(0, max(1.0, unc.max(), sm.max()) + legend_headroom_mw)
    format_time_axis(ax, smart["time_stamp"], config.LOAD_PROFILE_INTERVAL_S)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="upper right", fontsize=FONTS["legend"], framealpha=0.9)
    save_figure(fig, "depot_load_smart_charging")


def plot_energy_consumption_profile(trajectory: pd.DataFrame, profile: pd.DataFrame, start_s: int) -> None:
    """
    Battery energy consumed per ANALYSIS_BIN_S on the 24 h cycle, distributed
    uniformly over each consuming state and starting at start_s.
    ANALYSIS_BIN_S must divide 24 h and be a multiple of LOAD_PROFILE_INTERVAL_S;
    the clock-time labels are taken from the rotated fleet profile.
    """
    bin_s = config.ANALYSIS_BIN_S
    if bin_s % config.LOAD_PROFILE_INTERVAL_S or DAY_S % bin_s:
        raise ValueError("ANALYSIS_BIN_S must divide 24 h and be a multiple of LOAD_PROFILE_INTERVAL_S.")
    n_bins = DAY_S // bin_s
    energy = np.zeros(n_bins)

    consuming = trajectory[trajectory["energy_delta_kwh"] < 0]
    for start, end, delta in zip(consuming["start_time_sec"], consuming["end_time_sec"], consuming["energy_delta_kwh"]):
        if end <= start:
            continue
        power_kwh_per_s = -delta / (end - start)
        for i in range(int(start // bin_s), int(np.ceil(end / bin_s))):
            overlap = min(end, (i + 1) * bin_s) - max(start, i * bin_s)
            if overlap > 0:
                energy[i % n_bins] += power_kwh_per_s * overlap

    energy = np.roll(energy, -(start_s // bin_s))
    labels = profile["time_stamp"].to_numpy()[::bin_s // config.LOAD_PROFILE_INTERVAL_S]
    fig, ax = plt.subplots(figsize=(15, 6))
    ax.bar(np.arange(n_bins), energy, width=1.0, color=config.TEMPORAL_BAR_COLOR, edgecolor="white", linewidth=0.5)
    ax.set_ylabel(f"Battery energy consumed per {bin_s // 60} min (kWh)", fontsize=FONTS["axis"])
    format_time_axis(ax, labels, bin_s)
    ax.grid(axis="y", linestyle="--", alpha=0.6)
    save_figure(fig, "energy_consumption_profile")


# =============================================================================
# ENERGY BREAKDOWN FIGURES
# =============================================================================
def plot_breakdown(allocated: pd.DataFrame, components: list, labels: list, colors: list, name: str) -> None:
    """Donut charts of energy components for all routes and for each route category."""
    totals = allocated.groupby("category")[components].sum()
    categories = [c for c in config.ROUTE_CATEGORIES if c in totals.index and totals.loc[c].sum() > 0]
    panels = [("All routes", allocated[components].sum().to_numpy())] + \
             [(category_label(c), totals.loc[c].to_numpy()) for c in categories]

    fig, axes = plt.subplots(1, len(panels), figsize=(5.5 * len(panels), 5.5), squeeze=False)
    for ax, (title, values) in zip(axes[0], panels):
        ax.pie(values, labels=labels, autopct="%1.1f%%", startangle=140, colors=colors,
               wedgeprops=dict(width=0.4, edgecolor="white"))
        ax.set_title(f"{title}\n{values.sum():,.0f} kWh", fontsize=12, weight="bold", pad=12)
    fig.tight_layout()
    save_figure(fig, name)


def plot_energy_breakdowns(allocated: pd.DataFrame) -> None:
    plot_breakdown(allocated, ["trip_energy_kwh", "deadhead_energy_kwh", "layover_heating_kwh"],
                   ["Revenue driving", "Deadheading", "Terminal layover"],
                   config.PIE_COLORS["operation"], "energy_by_operation")

    plot_breakdown(allocated.fillna({"moving_traction_kwh": 0.0, "stop_penalty_kwh": 0.0,
                                     "moving_event_penalty_kwh": 0.0}),
                   ["moving_traction_kwh", "stop_penalty_kwh", "moving_event_penalty_kwh"],
                   ["Traction", "Stop-and-go (stops)", "Stop-and-go (traffic)"],
                   config.PIE_COLORS["traction"], "energy_traction_breakdown")

    aux = allocated.assign(
        heating_driving=allocated["moving_heating_kwh"].fillna(0.0),
        heating_stops=allocated["idling_heating_kwh"].fillna(0.0),
        btms=allocated["moving_btms_kwh"].fillna(0.0) + allocated["idling_btms_kwh"].fillna(0.0),
        base_aux=allocated["moving_base_aux_kwh"].fillna(0.0) + allocated["idling_base_aux_kwh"].fillna(0.0))
    plot_breakdown(aux, ["heating_driving", "heating_stops", "btms", "base_aux"],
                   ["Cabin heating (driving)", "Cabin heating (stops)", "Battery thermal management",
                    "Base auxiliaries"],
                   config.PIE_COLORS["auxiliary"], "energy_auxiliary_breakdown")


# =============================================================================
# ROUTE-LEVEL TABLES
# =============================================================================
def write_route_tables(allocated: pd.DataFrame, trips_energy: pd.DataFrame) -> None:
    """Write and print the energy and kinematics tables per route and per category."""
    route_energy = allocated.groupby("route_short_name").agg(
        trips=("trip_id", "count"),
        battery_energy_kwh=("total_battery_kwh", "sum"),
        battery_energy_per_trip_kwh=("total_battery_kwh", "mean"),
    ).reset_index().sort_values("battery_energy_kwh", ascending=False)

    t = trips_energy.copy()
    t["total_time_min"] = (t["end_time_sec"] - t["start_time_sec"]) / 60.0
    t["moving_time_min"] = np.where(t["running_speed_kmh"] > 0,
                                    t["total_distance_m"] / (t["running_speed_kmh"] / 3.6) / 60.0,
                                    t["total_time_min"])
    t["dwell_time_min"] = (t["total_time_min"] - t["moving_time_min"]).clip(lower=0.0)
    aggregations = dict(
        trips=("trip_id", "count"),
        mean_distance_km=("total_distance_m", lambda x: x.mean() / 1000.0),
        mean_commercial_speed_kmh=("commercial_speed_kmh", "mean"),
        mean_running_speed_kmh=("running_speed_kmh", "mean"),
        mean_trip_time_min=("total_time_min", "mean"),
        mean_moving_time_min=("moving_time_min", "mean"),
        mean_dwell_time_min=("dwell_time_min", "mean"),
    )
    route_kin = t.groupby("route_short_name").agg(**aggregations).reset_index() \
                 .sort_values("mean_running_speed_kmh", ascending=False)
    category_kin = t.groupby("category").agg(**aggregations).reset_index() \
                    .sort_values("mean_running_speed_kmh", ascending=False)

    for table, name in ((route_energy, "10_route_energy"), (route_kin, "10_route_kinematics"),
                        (category_kin, "10_category_kinematics")):
        table.to_csv(SYS / f"{name}.csv", index=False)
        print(f"\n{name}")
        print(table.to_string(index=False, float_format="%.2f"))


# =============================================================================
# INTERACTIVE MAPS
# =============================================================================
def map_network_categories(shapes: pd.DataFrame, trips_refday: pd.DataFrame, stops: pd.DataFrame,
                           stop_times: pd.DataFrame) -> None:
    """Stops and operated routes, one layer per route category."""
    m = base_map()
    shape_to_route = trips_refday.set_index("shape_id")["route_short_name"].to_dict()
    shape_to_category = trips_refday.set_index("shape_id")["category"].to_dict()
    operated = shapes[shapes["shape_id"].isin(shape_to_route)].sort_values(["shape_id", "shape_pt_sequence"])

    stop_layer = MarkerCluster(name="Stops", show=True).add_to(m)
    for row in stops[stops["stop_id"].isin(set(stop_times["stop_id"]))].itertuples(index=False):
        folium.CircleMarker([row.stop_lat, row.stop_lon], radius=3, color=config.MAP_STOP_COLOR, fill=True,
                            tooltip=f"Stop: {row.stop_name}").add_to(stop_layer)

    layers = {c: folium.FeatureGroup(name=f"Routes: {category_label(c)}", show=True).add_to(m)
              for c in config.MAP_CATEGORY_COLORS}
    for shape_id, group in operated.groupby("shape_id"):
        route = shape_to_route[shape_id]
        category = shape_to_category[shape_id] if shape_to_category[shape_id] in layers else "unclassified"
        folium.PolyLine(list(zip(group["shape_pt_lat"], group["shape_pt_lon"])),
                        color=config.MAP_CATEGORY_COLORS[category], weight=3, opacity=0.8,
                        tooltip=f"Route {route}<br>Shape {shape_id}").add_to(layers[category])
    folium.LayerControl(collapsed=False).add_to(m)
    save_map(m, "map_network_categories")


def map_network_elevation(shapes_3d: pd.DataFrame, operated_shape_ids: set, points_per_segment: int = 5) -> None:
    """Elevation of the operated network, drawn in segments of points_per_segment points."""
    shapes_3d = shapes_3d[shapes_3d["shape_id"].isin(operated_shape_ids)]
    m = base_map()
    cmap = cm.LinearColormap(config.MAP_ELEVATION_COLORS, vmin=shapes_3d["elevation_m"].min(),
                             vmax=shapes_3d["elevation_m"].max()).to_step(n=10)
    cmap.caption = "Elevation (m)"
    cmap.add_to(m)

    layer = folium.FeatureGroup(name=f"Elevation ({config.SHAPE_UPSAMPLE_DIST_M:.0f} m point spacing)").add_to(m)
    for shape_id, group in shapes_3d.groupby("shape_id"):
        group = group.sort_values("shape_pt_sequence")
        for i in range(0, len(group) - 1, points_per_segment):
            sub = group.iloc[i:i + points_per_segment + 1]
            elevation = sub["elevation_m"].median()
            folium.PolyLine(list(zip(sub["shape_pt_lat"], sub["shape_pt_lon"])), color=cmap(elevation),
                            weight=4, opacity=0.8, tooltip=f"Shape {shape_id}<br>Elevation {elevation:.1f} m").add_to(layer)
    folium.LayerControl().add_to(m)
    save_map(m, "map_network_elevation")


def map_corridor_gradients(shapes_3d: pd.DataFrame, trips_refday: pd.DataFrame, stop_times: pd.DataFrame,
                           stops: pd.DataFrame) -> None:
    """Road gradient along VISUALIZATION_TARGET_SHAPES, one layer per route."""
    m = base_map()
    limit = config.MAP_GRADIENT_RANGE_PCT
    cmap = cm.LinearColormap(config.MAP_GRADIENT_COLORS, vmin=-limit, vmax=limit).to_step(n=8)
    cmap.caption = "Road gradient (%)"
    cmap.add_to(m)

    for n, (route, shape_id) in enumerate(config.VISUALIZATION_TARGET_SHAPES.items()):
        shape = shapes_3d[shapes_3d["shape_id"] == shape_id].sort_values("shape_pt_sequence").reset_index(drop=True)
        if shape.empty:
            raise ValueError(f"Shape {shape_id} (VISUALIZATION_TARGET_SHAPES) not found.")
        layer = folium.FeatureGroup(name=f"Route {route}", show=(n == 0)).add_to(m)
        for i in range(len(shape) - 1):
            nxt = shape.iloc[i + 1]
            folium.PolyLine([(shape.iloc[i]["shape_pt_lat"], shape.iloc[i]["shape_pt_lon"]),
                             (nxt["shape_pt_lat"], nxt["shape_pt_lon"])],
                            color=cmap(nxt["gradient_pct"]), weight=5, opacity=0.9,
                            tooltip=(f"Route {route}<br>Distance {nxt['shape_dist_traveled'] / 1000:.2f} km<br>"
                                     f"Elevation {nxt['elevation_m']:.1f} m<br>Gradient {nxt['gradient_pct']:.2f} %")
                            ).add_to(layer)

        trip_stops = first_trip_stops(shape_id, trips_refday, stop_times, stops)
        add_terminus_markers(layer, trip_stops, prefix=f"Route {route} ")
        for row in trip_stops.iloc[1:-1].itertuples(index=False):
            folium.CircleMarker([row.stop_lat, row.stop_lon], radius=5, color=config.MAP_NETWORK_COLOR, fill=True,
                                fill_color="#FFFFFF", fill_opacity=1.0, weight=2,
                                tooltip=f"Route {route}, stop {row.stop_sequence}: {row.stop_name}").add_to(layer)
    folium.LayerControl(collapsed=False).add_to(m)
    save_map(m, "map_corridor_gradients")


def map_route_explorer(shapes: pd.DataFrame, trips_refday: pd.DataFrame) -> None:
    """Every operated route as a separate (initially hidden) layer."""
    m = base_map()
    shape_to_route = trips_refday.set_index("shape_id")["route_short_name"].to_dict()
    operated = shapes[shapes["shape_id"].isin(shape_to_route)].sort_values(["shape_id", "shape_pt_sequence"])
    operated = operated.assign(route=operated["shape_id"].map(shape_to_route))

    def sort_key(name: str):
        digits = "".join(ch for ch in name if ch.isdigit())
        return (int(digits) if digits else 0, name)

    for route in sorted(operated["route"].unique(), key=sort_key):
        layer = folium.FeatureGroup(name=f"Route {route}", show=False).add_to(m)
        for shape_id, group in operated[operated["route"] == route].groupby("shape_id"):
            folium.PolyLine(list(zip(group["shape_pt_lat"], group["shape_pt_lon"])), color=config.MAP_NETWORK_COLOR,
                            weight=3, opacity=0.85, tooltip=f"Route {route}<br>Shape {shape_id}").add_to(layer)
    folium.LayerControl(collapsed=False).add_to(m)
    save_map(m, "map_route_explorer")


def map_route_energy(shape_micro: pd.DataFrame, stops_energy: pd.DataFrame, trips_refday: pd.DataFrame,
                     stops: pd.DataFrame) -> None:
    """Moving energy per segment and stationary energy per stop for VISUALIZATION_TARGET_SHAPES."""
    moving_cols = ["traction_energy_wh", "moving_base_aux_energy_wh", "moving_heating_energy_wh",
                   "moving_btms_energy_wh", "moving_event_penalty_energy_wh"]

    for route, shape_id in config.VISUALIZATION_TARGET_SHAPES.items():
        line = shape_micro[shape_micro["shape_id"] == shape_id].sort_values("shape_pt_sequence").reset_index(drop=True)
        if line.empty:
            raise ValueError(f"Shape {shape_id} (VISUALIZATION_TARGET_SHAPES) not found in 02_shapes_energy_micro.csv.")
        # Wh per m equals kWh per km
        line["energy_kwh_per_km"] = (line[moving_cols].sum(axis=1)
                                     / line["segment_dist_m"].replace(0, np.nan)).fillna(0.0)

        cmap = cm.LinearColormap(config.MAP_ENERGY_COLORS, vmin=config.MAP_ENERGY_MIN_KWH_PER_KM,
                                 vmax=max(config.MAP_ENERGY_MAX_KWH_PER_KM,
                                          np.percentile(line["energy_kwh_per_km"], 98)))
        cmap.caption = f"Route {route}: moving energy demand (kWh/km), negative = recuperation"

        m = base_map(location=[line["lat"].mean(), line["lon"].mean()])
        m.fit_bounds([[line["lat"].min(), line["lon"].min()], [line["lat"].max(), line["lon"].max()]])
        m.add_child(cmap)
        for i in range(len(line) - 1):
            row, nxt = line.iloc[i], line.iloc[i + 1]
            folium.PolyLine([(row["lat"], row["lon"]), (nxt["lat"], nxt["lon"])], color=cmap(row["energy_kwh_per_km"]),
                            weight=4, opacity=0.8,
                            tooltip=f"{row['energy_kwh_per_km']:.2f} kWh/km (gradient {row['gradient_pct']:.1f} %)").add_to(m)

        trip_id = trips_refday.loc[trips_refday["shape_id"] == shape_id, "trip_id"]
        if trip_id.empty:
            raise ValueError(f"Shape {shape_id} (VISUALIZATION_TARGET_SHAPES) has no trip on the reference day.")
        stop_energy = stops_energy[stops_energy["trip_id"] == trip_id.iloc[0]] \
            .merge(stops[["stop_id", "stop_name", "stop_lat", "stop_lon"]], on="stop_id", how="left")
        stop_energy["aux_wh"] = (stop_energy["idling_heating_energy_wh"] + stop_energy["idling_base_aux_energy_wh"]
                                 + stop_energy["idling_btms_energy_wh"])
        stop_energy["total_wh"] = stop_energy["aux_wh"] + stop_energy["stop_penalty_energy_wh"]

        add_terminus_markers(m, stop_energy)
        for row in stop_energy.itertuples(index=False):
            if pd.isna(row.stop_lat):
                continue
            color = config.MAP_STOP_COLORS["high" if row.total_wh > config.MAP_STOP_ENERGY_THRESHOLD_WH else "normal"]
            tooltip = (f"<b>{row.stop_name}</b><br>Expected dwell time: {row.dwell_time_s:.1f} s<br>"
                       f"Auxiliary energy at stop: {row.aux_wh:.1f} Wh<br>"
                       f"Stop-and-go loss: {row.stop_penalty_energy_wh:.1f} Wh<br>"
                       f"<b>Total: {row.total_wh:.1f} Wh</b>")
            folium.CircleMarker([row.stop_lat, row.stop_lon], radius=3 + row.total_wh / 50.0, color=color, fill=True,
                                fill_color=color, fill_opacity=0.6, weight=1, tooltip=tooltip).add_to(m)
        save_map(m, f"map_route_energy_{route}")


# =============================================================================
# MAIN
# =============================================================================
def main() -> None:
    print(f"\n{'=' * 80}\nMODULE 10: FIGURES, MAPS AND ROUTE ANALYSIS\n{'=' * 80}")
    config.RESULTS_FIGS_DIR.mkdir(parents=True, exist_ok=True)
    config.RESULTS_SYSTEM_DIR.mkdir(parents=True, exist_ok=True)

    trips_refday = pd.read_csv(GTFS / "trips_refday.csv", dtype={"route_short_name": str})
    stop_times = pd.read_csv(GTFS / "stop_times_refday.csv")
    stops = pd.read_csv(GTFS / "stops_cleaned.csv")
    shapes = pd.read_csv(GTFS / "shapes_cleaned.csv")
    shapes_3d = pd.read_csv(GTFS / "shapes_cleaned_3d.csv")
    profile = pd.read_csv(SYS / "03_fleet_profile.csv")
    smart = pd.read_csv(SYS / "04_fleet_profile_smart.csv")
    trajectory = pd.read_csv(SYS / "03_soc_trajectory.csv")
    shape_micro = pd.read_csv(SYS / "02_shapes_energy_micro.csv")
    stops_energy = pd.read_csv(SYS / "02_stops_energy.csv")
    allocated, trips_energy = load_allocated_trips(trips_refday)

    start_s = service_start_s(trajectory)
    profile, smart = rotate_cycle(profile, start_s), rotate_cycle(smart, start_s)

    print(f"\nFigures (24 h cycle starting at the first depot departure, "
          f"{start_s // 3600:02d}:{start_s % 3600 // 60:02d}):")
    plot_fleet_state_profile(profile)
    plot_depot_load_uncontrolled(profile)
    plot_depot_load_smart(smart)
    plot_energy_consumption_profile(trajectory, profile, start_s)
    plot_energy_breakdowns(allocated)

    print("\nMaps:")
    map_network_categories(shapes, trips_refday, stops, stop_times)
    map_network_elevation(shapes_3d, set(trips_refday["shape_id"]))
    map_corridor_gradients(shapes_3d, trips_refday, stop_times, stops)
    map_route_explorer(shapes, trips_refday)
    map_route_energy(shape_micro, stops_energy, trips_refday, stops)

    write_route_tables(allocated, trips_energy)


if __name__ == "__main__":
    main()
