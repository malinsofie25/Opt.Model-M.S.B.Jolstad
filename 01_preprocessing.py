"""
Module 01: preprocessing of the GTFS feed and of the road elevation data.

Steps
  1. Load the raw GTFS feed.
  2. Restrict the feed to the contract routes and remove orphaned records.
  3. Assign the operational category to every route.
  4. Rank all service days of the feed by scheduled trip volume and report
     the position of the reference day.
  5. Extract the trips and stop times of the reference day.
  6. Export the cleaned feed.
  7. Densify the shapes, assign elevations from the NVDB road network,
     smooth them and derive road gradients.

Inputs
  config.GTFS_DIR      raw GTFS feed (text files)
  config.VEGNETT_DIR   NVDB road network (GML files, layer "Veglenke", with Z values)

Outputs
  config.RESULTS_GTFS_DIR    routes_cleaned.csv, trips_cleaned.csv, stop_times_cleaned.csv,
                             stops_cleaned.csv, calendar_cleaned.csv, shapes_cleaned.csv,
                             trips_refday.csv, stop_times_refday.csv, shapes_cleaned_3d.csv
  config.RESULTS_SYSTEM_DIR  01_reference_day_ranking.csv
"""

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from shapely.geometry import LineString, Point

import config

REQUIRED_GTFS_FILES = ["agency.txt", "routes.txt", "trips.txt", "stop_times.txt",
                       "stops.txt", "calendar.txt", "shapes.txt"]
OPTIONAL_GTFS_FILES = ["feed_info.txt", "calendar_dates.txt"]

EXPORT_FILES = {
    "routes_cleaned.csv":      "routes",
    "trips_cleaned.csv":       "trips",
    "stop_times_cleaned.csv":  "stop_times",
    "stops_cleaned.csv":       "stops",
    "calendar_cleaned.csv":    "calendar",
    "shapes_cleaned.csv":      "shapes",
    "trips_refday.csv":        "trips_refday",
    "stop_times_refday.csv":   "stop_times_refday",
}


# =============================================================================
# GTFS LOADING AND CLEANING
# =============================================================================
def load_gtfs(gtfs_dir) -> dict:
    """
    Load the GTFS text files as DataFrames. All columns are read as strings
    to preserve identifiers with leading zeros.
    """
    if not gtfs_dir.exists():
        raise FileNotFoundError(f"GTFS directory not found: {gtfs_dir}")

    tables = {}
    for filename in REQUIRED_GTFS_FILES + OPTIONAL_GTFS_FILES:
        path = gtfs_dir / filename
        if filename == "routes.txt" and not path.exists() and (gtfs_dir / "routestxt").exists():
            path = gtfs_dir / "routestxt"  # file name variant without extension dot
        if filename in OPTIONAL_GTFS_FILES and not path.exists():
            continue
        tables[filename.replace(".txt", "")] = pd.read_csv(path, dtype=str, low_memory=False)
    return tables


def filter_to_contract_routes(tables: dict, contract_routes: set) -> dict:
    """
    Restrict the feed to the contract routes by cascading the selection
    through routes, trips, stop times, stops, service calendars and shapes.
    """
    t = {k: v.copy() for k, v in tables.items()}

    t["routes"] = t["routes"][t["routes"]["route_short_name"].isin(contract_routes)].copy()
    route_ids = set(t["routes"]["route_id"])

    t["trips"] = t["trips"][t["trips"]["route_id"].isin(route_ids)].copy()
    trip_ids = set(t["trips"]["trip_id"])

    t["stop_times"] = t["stop_times"][t["stop_times"]["trip_id"].isin(trip_ids)].copy()
    stop_ids = set(t["stop_times"]["stop_id"])
    t["stops"] = t["stops"][t["stops"]["stop_id"].isin(stop_ids)].copy()

    service_ids = set(t["trips"]["service_id"])
    t["calendar"] = t["calendar"][t["calendar"]["service_id"].isin(service_ids)].copy()
    if "calendar_dates" in t:
        t["calendar_dates"] = t["calendar_dates"][t["calendar_dates"]["service_id"].isin(service_ids)].copy()

    shape_ids = set(t["trips"]["shape_id"])
    t["shapes"] = t["shapes"][t["shapes"]["shape_id"].isin(shape_ids)].copy()
    return t


def _valid_service_ids(tables: dict) -> set:
    """Return all service_ids defined in calendar or calendar_dates."""
    ids = set(tables["calendar"]["service_id"])
    if "calendar_dates" in tables:
        ids |= set(tables["calendar_dates"]["service_id"])
    return ids


def check_consistency(tables: dict) -> bool:
    """Return True if all foreign keys between the GTFS tables resolve."""
    trips, stop_times = tables["trips"], tables["stop_times"]
    has_issues = [
        (~trips["route_id"].isin(tables["routes"]["route_id"])).any(),
        (~trips["service_id"].isin(_valid_service_ids(tables))).any(),
        (~trips["shape_id"].isin(tables["shapes"]["shape_id"])).any(),
        (~stop_times["trip_id"].isin(trips["trip_id"])).any(),
        (~stop_times["stop_id"].isin(tables["stops"]["stop_id"])).any(),
    ]
    return not any(has_issues)


def clean_gtfs(tables: dict) -> dict:
    """
    Remove orphaned records iteratively until all foreign keys resolve or
    GTFS_CLEANING_MAX_ITERATIONS is reached.
    """
    t = {k: v.copy() for k, v in tables.items()}

    for _ in range(config.GTFS_CLEANING_MAX_ITERATIONS):
        t["stops"] = t["stops"][t["stops"]["stop_id"].isin(set(t["stop_times"]["stop_id"]))]
        t["stop_times"] = t["stop_times"][
            t["stop_times"]["trip_id"].isin(set(t["trips"]["trip_id"]))
            & t["stop_times"]["stop_id"].isin(set(t["stops"]["stop_id"]))
        ]
        t["shapes"] = t["shapes"][t["shapes"]["shape_id"].isin(set(t["trips"]["shape_id"]))]
        t["calendar"] = t["calendar"][t["calendar"]["service_id"].isin(set(t["trips"]["service_id"]))]
        if "calendar_dates" in t:
            t["calendar_dates"] = t["calendar_dates"][
                t["calendar_dates"]["service_id"].isin(set(t["trips"]["service_id"]))
            ]

        valid_service_ids = _valid_service_ids(t)
        t["trips"] = t["trips"][
            t["trips"]["route_id"].isin(t["routes"]["route_id"])
            & t["trips"]["service_id"].isin(valid_service_ids)
            & t["trips"]["shape_id"].isin(set(t["shapes"]["shape_id"]))
            & t["trips"]["trip_id"].isin(set(t["stop_times"]["trip_id"]))
        ]
        t["routes"] = t["routes"][t["routes"]["route_id"].isin(set(t["trips"]["route_id"]))]

        if check_consistency(t):
            return t

    print(f"Warning: GTFS cleaning did not converge within "
          f"{config.GTFS_CLEANING_MAX_ITERATIONS} iterations.")
    return t


def get_route_category(route_short_name) -> str:
    """Return the key of config.ROUTE_CATEGORIES containing the route, or 'unclassified'."""
    name = str(route_short_name).strip()
    for category, routes in config.ROUTE_CATEGORIES.items():
        if name in routes:
            return category
    return "unclassified"


def categorize_routes(routes: pd.DataFrame) -> pd.DataFrame:
    """Add the operational route category (column 'category')."""
    df = routes.copy()
    df["category"] = df["route_short_name"].apply(get_route_category)
    return df


# =============================================================================
# SERVICE DAYS AND REFERENCE DAY
# =============================================================================
def _parse_calendar(calendar: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of calendar.txt with parsed start and end dates."""
    cal = calendar.copy()
    cal["start_date"] = pd.to_datetime(cal["start_date"], format="%Y%m%d")
    cal["end_date"] = pd.to_datetime(cal["end_date"], format="%Y%m%d")
    return cal


def get_active_service_ids(cal: pd.DataFrame, calendar_dates, date: pd.Timestamp) -> set:
    """
    Return the service_ids active on a date: services of calendar.txt that
    run on the weekday within their validity period, corrected by the
    additions (exception_type 1) and removals (exception_type 2) of
    calendar_dates.txt.

    Parameters
    ----------
    cal : DataFrame
        calendar.txt with parsed dates (see _parse_calendar).
    calendar_dates : DataFrame or None
    date : Timestamp
    """
    weekday = date.day_name().lower()
    active = set(cal.loc[(cal[weekday] == "1")
                         & (cal["start_date"] <= date)
                         & (cal["end_date"] >= date), "service_id"])

    if calendar_dates is not None:
        exceptions = calendar_dates[calendar_dates["date"] == date.strftime("%Y%m%d")]
        for service_id, exception_type in zip(exceptions["service_id"],
                                              exceptions["exception_type"].astype(int)):
            if exception_type == 1:
                active.add(service_id)
            elif exception_type == 2:
                active.discard(service_id)
    return active


def rank_service_days(tables: dict) -> pd.DataFrame:
    """
    Count the scheduled trips of every day within the calendar validity
    period of the cleaned feed and rank the days in descending order.
    Days without service are omitted.
    """
    cal = _parse_calendar(tables["calendar"])
    calendar_dates = tables.get("calendar_dates")
    trips_per_service = tables["trips"]["service_id"].value_counts().to_dict()

    records = []
    for day in pd.date_range(cal["start_date"].min(), cal["end_date"].max(), freq="D"):
        active = get_active_service_ids(cal, calendar_dates, day)
        records.append({
            "date": day.strftime("%Y-%m-%d"),
            "weekday": day.day_name(),
            "scheduled_trips": sum(trips_per_service.get(s, 0) for s in active),
        })

    ranking = pd.DataFrame(records)
    ranking = ranking[ranking["scheduled_trips"] > 0]
    ranking = ranking.sort_values("scheduled_trips", ascending=False, kind="stable").reset_index(drop=True)
    ranking.insert(0, "rank", ranking["scheduled_trips"].rank(method="min", ascending=False).astype(int))
    return ranking


def report_reference_day(ranking: pd.DataFrame, ref_date: pd.Timestamp) -> None:
    """Print the ten busiest service days and the position of the reference day."""
    print("\nService days with the highest scheduled trip volume:")
    print(ranking.head(10).to_string(index=False))

    ref_str = ref_date.strftime("%Y-%m-%d")
    row = ranking[ranking["date"] == ref_str]
    if row.empty:
        raise ValueError(f"Reference day {ref_str} has no scheduled service in the feed.")
    trips = int(row["scheduled_trips"].iloc[0])
    n_equal = int((ranking["scheduled_trips"] == trips).sum())
    print(f"\nReference day {ref_str} ({ref_date.day_name()}): {trips} scheduled trips, "
          f"rank {int(row['rank'].iloc[0])} of {len(ranking)} service days "
          f"({n_equal} days with the same trip volume).")


def select_reference_day(tables: dict, ref_date: pd.Timestamp) -> dict:
    """Add the trips and stop times of the reference day (keys 'trips_refday', 'stop_times_refday')."""
    t = tables.copy()
    active = get_active_service_ids(_parse_calendar(t["calendar"]), t.get("calendar_dates"), ref_date)

    trips_refday = t["trips"][t["trips"]["service_id"].isin(active)].copy()
    stop_times_refday = t["stop_times"][t["stop_times"]["trip_id"].isin(trips_refday["trip_id"])].copy()

    merge_cols = ["route_id"] + [c for c in ["route_short_name", "route_long_name", "category"]
                                 if c not in trips_refday.columns]
    trips_refday = trips_refday.merge(t["routes"][merge_cols], on="route_id", how="left")

    t["trips_refday"], t["stop_times_refday"] = trips_refday, stop_times_refday
    return t


def export_cleaned_feed(tables: dict, output_dir) -> None:
    """Write the cleaned GTFS tables and the reference day extract as CSV files."""
    for filename, key in EXPORT_FILES.items():
        tables[key].to_csv(output_dir / filename, index=False)
    print(f"Cleaned feed written to {output_dir} ({len(EXPORT_FILES)} files).")


# =============================================================================
# SHAPE DENSIFICATION AND ELEVATION
# =============================================================================
def upsample_shapes(shapes: pd.DataFrame, max_dist_m: float) -> pd.DataFrame:
    """
    Insert points into every shape so that consecutive points are at most
    max_dist_m apart (distance measured in PROJECTED_CRS). New points are
    placed linearly between the original points; shape_dist_traveled is
    interpolated with the same fraction.
    """
    parts = []
    for shape_id, group in shapes.groupby("shape_id"):
        group = group.sort_values("shape_pt_sequence").reset_index(drop=True)
        if len(group) < 2:
            parts.append(group)
            continue

        lat = group["shape_pt_lat"].to_numpy()
        lon = group["shape_pt_lon"].to_numpy()
        dist = group["shape_dist_traveled"].to_numpy()
        pts = gpd.GeoSeries(gpd.points_from_xy(lon, lat), crs=config.GEOGRAPHIC_CRS) \
                 .to_crs(config.PROJECTED_CRS).to_numpy()
        seg_len = shapely.distance(pts[:-1], pts[1:])

        # Interpolated points of all segments longer than max_dist_m
        seg_index, alphas, lines = [], [], []
        for i in np.flatnonzero(seg_len > max_dist_m):
            num_segments = int(np.ceil(seg_len[i] / max_dist_m))
            line = LineString([pts[i], pts[i + 1]])
            for j in range(1, num_segments):
                seg_index.append(i)
                alphas.append(j / num_segments)
                lines.append(line)

        if lines:
            interp_utm = shapely.line_interpolate_point(np.array(lines, dtype=object),
                                                        np.array(alphas), normalized=True)
            interp_wgs = gpd.GeoSeries(interp_utm, crs=config.PROJECTED_CRS).to_crs(config.GEOGRAPHIC_CRS)
            interp_lat, interp_lon = interp_wgs.y.to_numpy(), interp_wgs.x.to_numpy()

        out_lat, out_lon, out_dist = [], [], []
        k = 0
        for i in range(len(group) - 1):
            out_lat.append(lat[i]); out_lon.append(lon[i]); out_dist.append(dist[i])
            while k < len(seg_index) and seg_index[k] == i:
                out_lat.append(interp_lat[k])
                out_lon.append(interp_lon[k])
                out_dist.append(dist[i] + (dist[i + 1] - dist[i]) * alphas[k])
                k += 1
        out_lat.append(lat[-1]); out_lon.append(lon[-1]); out_dist.append(dist[-1])

        parts.append(pd.DataFrame({
            "shape_id": shape_id,
            "shape_pt_sequence": np.arange(1, len(out_lat) + 1),
            "shape_pt_lat": out_lat,
            "shape_pt_lon": out_lon,
            "shape_dist_traveled": out_dist,
        }))

    return pd.concat(parts, ignore_index=True)


def load_road_network() -> gpd.GeoDataFrame:
    """Load all NVDB road link layers ('Veglenke') from the GML files in VEGNETT_DIR."""
    files = sorted(config.VEGNETT_DIR.glob("*.gml"))
    if not files:
        raise FileNotFoundError(f"No NVDB GML files found in {config.VEGNETT_DIR}")
    layers = [gpd.read_file(f, layer="Veglenke") for f in files]
    return pd.concat(layers, ignore_index=True).to_crs(config.PROJECTED_CRS)


def get_precise_vertex_z(point, line) -> float:
    """
    Return the elevation of a road link at the projection of a point onto
    the link, interpolated linearly between the two neighbouring vertices.
    Returns 0.0 for links without Z coordinates.
    """
    coords = list(line.coords)
    if len(coords) < 2:
        return coords[0][2] if len(coords) > 0 and len(coords[0]) > 2 else 0.0
    if len(coords[0]) < 3:
        return 0.0

    linear_pos_m = line.project(point)
    accumulated_dist_m = 0.0
    for i in range(len(coords) - 1):
        p1 = Point(coords[i][0], coords[i][1])
        p2 = Point(coords[i + 1][0], coords[i + 1][1])
        seg_len = p1.distance(p2)
        if accumulated_dist_m <= linear_pos_m <= (accumulated_dist_m + seg_len + 0.001):
            if seg_len == 0:
                return coords[i][2]
            seg_alpha = (linear_pos_m - accumulated_dist_m) / seg_len
            return coords[i][2] + (coords[i + 1][2] - coords[i][2]) * seg_alpha
        accumulated_dist_m += seg_len
    return coords[-1][2]


def assign_elevations(shapes: pd.DataFrame, roads: gpd.GeoDataFrame) -> np.ndarray:
    """
    Assign to every shape point the elevation of the nearest road link
    (nearest in 2D, PROJECTED_CRS). Prints the distribution of the matching
    distances and the number of points matched to links without Z values.
    """
    points = gpd.GeoSeries(gpd.points_from_xy(shapes["shape_pt_lon"], shapes["shape_pt_lat"]),
                           crs=config.GEOGRAPHIC_CRS).to_crs(config.PROJECTED_CRS).to_numpy()
    road_geoms = roads.geometry.to_numpy()

    input_idx, tree_idx = roads.sindex.nearest(points, return_all=False)
    if not np.array_equal(input_idx, np.arange(len(points))):
        raise RuntimeError("Nearest road link search did not return exactly one link per shape point.")
    nearest_lines = road_geoms[tree_idx]

    elevations = np.array([get_precise_vertex_z(p, line) for p, line in zip(points, nearest_lines)])

    match_dist = shapely.distance(points, nearest_lines)
    n_without_z = int((~shapely.has_z(nearest_lines)).sum())
    print(f"Road matching distance [m]: median {np.median(match_dist):.1f}, "
          f"95th percentile {np.percentile(match_dist, 95):.1f}, maximum {match_dist.max():.1f}.")
    if n_without_z:
        print(f"Warning: {n_without_z} shape points matched to road links without Z values "
              f"(elevation set to 0.0 m).")
    return elevations


def smooth_elevations(shapes: pd.DataFrame) -> pd.Series:
    """
    Apply a centred moving median (ELEVATION_FILTER_WINDOW points) to the raw
    elevations of each shape. Shapes with fewer points than the window keep
    their raw elevations.
    """
    smoothed = shapes["elevation_raw"].copy()
    for _, group in shapes.groupby("shape_id"):
        if len(group) < config.ELEVATION_FILTER_WINDOW:
            continue
        smoothed.loc[group.index] = group["elevation_raw"].rolling(
            window=config.ELEVATION_FILTER_WINDOW, center=True, min_periods=1).median()
    return smoothed


def compute_gradients(shapes: pd.DataFrame) -> pd.Series:
    """
    Compute the road gradient [%] between consecutive shape points from the
    smoothed elevation and shape_dist_traveled, clipped to +/- GRADIENT_CLIP_PCT.
    The first point of a shape takes the gradient of the second point.
    """
    gradients_all = pd.Series(0.0, index=shapes.index)
    n_clipped = 0
    for _, group in shapes.groupby("shape_id"):
        if len(group) < 2:
            continue
        delta_h = group["elevation_m"].diff()
        delta_d = group["shape_dist_traveled"].diff()
        gradients = (delta_h / delta_d.replace(0, np.nan)).fillna(0.0) * 100.0
        gradients.iloc[0] = gradients.iloc[1]

        n_clipped += int(((gradients < -config.GRADIENT_CLIP_PCT) | (gradients > config.GRADIENT_CLIP_PCT)).sum())
        gradients_all.loc[group.index] = gradients.clip(lower=-config.GRADIENT_CLIP_PCT,
                                                        upper=config.GRADIENT_CLIP_PCT)

    print(f"Gradient limit of +/-{config.GRADIENT_CLIP_PCT:.0f} % applied to {n_clipped:,} of "
          f"{len(shapes):,} points ({n_clipped / len(shapes) * 100:.2f} %).")
    return gradients_all


def build_shapes_3d(shapes: pd.DataFrame) -> pd.DataFrame:
    """Densify the shapes and add elevation_raw, elevation_m and gradient_pct."""
    shapes_3d = upsample_shapes(shapes, config.SHAPE_UPSAMPLE_DIST_M)
    print(f"Shape points: {len(shapes):,} -> {len(shapes_3d):,} after densification "
          f"to {config.SHAPE_UPSAMPLE_DIST_M:.0f} m.")

    shapes_3d["elevation_raw"] = assign_elevations(shapes_3d, load_road_network())
    shapes_3d["elevation_m"] = smooth_elevations(shapes_3d)
    shapes_3d["gradient_pct"] = compute_gradients(shapes_3d)
    return shapes_3d


# =============================================================================
# MAIN
# =============================================================================
def main() -> None:
    print(f"\n{'=' * 80}\nMODULE 01: PREPROCESSING\n{'=' * 80}")
    config.RESULTS_GTFS_DIR.mkdir(parents=True, exist_ok=True)
    config.RESULTS_SYSTEM_DIR.mkdir(parents=True, exist_ok=True)
    ref_date = pd.Timestamp(config.REF_DATE_STR)

    tables = load_gtfs(config.GTFS_DIR)
    print(f"Raw feed: {len(tables['routes']):,} routes, {len(tables['trips']):,} trips, "
          f"{len(tables['stops']):,} stops, {tables['shapes']['shape_id'].nunique():,} shapes.")

    feed_route_names = set(tables["routes"]["route_short_name"].astype(str).str.strip())
    missing = config.CONTRACT_ROUTES - feed_route_names
    if missing:
        print(f"Warning: {len(missing)} contract route(s) not found in the feed: {sorted(missing)}")

    tables = clean_gtfs(filter_to_contract_routes(tables, config.CONTRACT_ROUTES))
    print(f"Contract network: {len(tables['routes']):,} routes, {len(tables['trips']):,} trips, "
          f"{len(tables['stops']):,} stops, {tables['shapes']['shape_id'].nunique():,} shapes.")
    tables["routes"] = categorize_routes(tables["routes"])

    ranking = rank_service_days(tables)
    ranking.to_csv(config.RESULTS_SYSTEM_DIR / "01_reference_day_ranking.csv", index=False)
    report_reference_day(ranking, ref_date)

    tables = select_reference_day(tables, ref_date)
    print(f"Reference day {config.REF_DATE_STR}: {len(tables['trips_refday']):,} trips.")
    export_cleaned_feed(tables, config.RESULTS_GTFS_DIR)

    # The shapes are re-read from the exported file so that the numeric parsing
    # is identical to that of all downstream modules.
    shapes = pd.read_csv(config.RESULTS_GTFS_DIR / "shapes_cleaned.csv")
    shapes_3d = build_shapes_3d(shapes)
    out_path = config.RESULTS_GTFS_DIR / "shapes_cleaned_3d.csv"
    shapes_3d.to_csv(out_path, index=False)
    print(f"3D shapes written to {out_path}.")


if __name__ == "__main__":
    main()
