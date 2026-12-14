"""
Central configuration of the Tromso battery-electric bus simulation framework.

All modules read paths, model parameters and run switches exclusively from
this file. Recalibrating the model therefore requires editing this file only.
The module overview and the data flow between modules are documented in
run_pipeline.py.

Units are stated in the comment of every parameter.
"""

from pathlib import Path


# =============================================================================
# 1. RUN CONTROL
# =============================================================================
RUN_PREPROCESSING            = False  # Run 01_preprocessing.py (only required for new GTFS/NVDB input)
RUN_VISUALS_FIGURES_ANALYSIS = False  # Run 10_visuals_figures_analysis.py


# =============================================================================
# 2. PATHS
# =============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Input data
DATA_DIR    = PROJECT_ROOT / "data_resources"
GTFS_DIR    = DATA_DIR / "GTFS_data" / "rb_tro-aggregated-gtfs"
VEGNETT_DIR = DATA_DIR / "geo_data" / "vegnett"

# Output data
RESULTS_DIR        = PROJECT_ROOT / "results"
RESULTS_GTFS_DIR   = RESULTS_DIR / "cleaned_gtfs"
RESULTS_SYSTEM_DIR = RESULTS_DIR / "system"
RESULTS_FIGS_DIR   = RESULTS_DIR / "figures"


# =============================================================================
# 3. NETWORK SCOPE AND REFERENCE DAY
# =============================================================================
REF_DATE_STR = "2026-12-11"           # Simulated reference day (weekday is derived from the date)
GTFS_CLEANING_MAX_ITERATIONS = 20     # Upper bound for the iterative removal of orphaned GTFS records

# Contract routes by operational category (route_short_name)
ROUTE_CATEGORIES = {
    "city_bus": {"20", "21", "22", "24", "26", "26B", "28", "30", "33", "34", "40", "42"},
    "express":  {"X23", "X27", "X29", "X31", "X32", "X35", "X36", "X43", "X44"},
    "regional": {"400", "401", "402", "404", "413", "420", "421", "422", "425", "426",
                 "428", "430", "435", "440", "445", "450"},
    "other":    {"550"},
}
CONTRACT_ROUTES = set().union(*ROUTE_CATEGORIES.values())

# Optional restriction of the simulated network (module 03).
# None simulates all contract routes. Categories use the keys of ROUTE_CATEGORIES.
SIMULATION_SELECTED_CATEGORIES = None  # e.g. {"city_bus", "express"}
SIMULATION_SELECTED_ROUTES     = None  # e.g. {"400"}
SIMULATION_EXCLUDED_ROUTES     = None  # Excluded routes override both selections above


# =============================================================================
# 4. ENVIRONMENT (winter design day)
# =============================================================================
GRAVITY         = 9.81       # g      [m/s^2]
STD_PRESSURE_PA = 101325.0   # p_std  [Pa]
R_SPECIFIC_AIR  = 287.05     # R_air  [J/(kg K)], dry air
TEMP_OUTSIDE    = -13.0      # T_out  [degC], ambient temperature
TEMP_INSIDE     = 22.0       # T_in   [degC], cabin set point

ROLLING_RESISTANCE = 0.018   # c_rr   [-], winter road conditions

# Air density from the ideal gas law: rho = p_std / (R_air * T_out[K])
AIR_DENSITY = STD_PRESSURE_PA / (R_SPECIFIC_AIR * (TEMP_OUTSIDE + 273.15))  # rho [kg/m^3]


# =============================================================================
# 5. VEHICLE
# =============================================================================
BUS_MASS_EMPTY_KG       = 17044   # m_empty [kg], fleet-weighted curb mass
MAX_PASSENGERS          = 101     # n_pax   [-]
AVG_PASSENGER_WEIGHT_KG = 68      # m_pax   [kg]
PAYLOAD_FACTOR          = 0.34    # phi     [-], occupancy factor on revenue trips
FRONTAL_AREA_SQM        = 8.80    # A       [m^2]
DRAG_COEFFICIENT        = 0.7     # c_d     [-]
BATTERY_CAPACITY_KWH    = 465.0   # E_bat   [kWh], nominal capacity

EFF_DRIVETRAIN   = 0.82           # eta_drive [-], battery -> wheel
EFF_RECUPERATION = 0.64           # eta_rec   [-], wheel -> battery


# =============================================================================
# 6. AUXILIARY AND THERMAL LOADS
# =============================================================================
USE_DIESEL_HEATER = False         # True: cabin heat from diesel heater; False: electric heating

P_BASE_W       = 1400.0           # P_base [W], auxiliary base load
C_HVAC_W_PER_K = 910              # c_HVAC [W/K], heating conductance
DT_HVAC_ON_K   = 5.0              # dT_on  [K], temperature difference below which no heating is required
P_BTMS_W       = 5700.0           # P_BTMS [W], battery thermal management load


# =============================================================================
# 7. STOP SERVICE, DWELL TIME AND RUNNING SPEED
#    Stop service is modelled by expected values (no random sampling). An
#    intermediate stop with a scheduled GTFS dwell time > 0 is always served
#    for that dwell time; any other intermediate stop contributes
#    stop_probability * dwell_time_s of standing time and stop_probability
#    stop-and-go cycles. Departure from the first and arrival at the last
#    stop count as one stop-and-go cycle together.
# =============================================================================
STOP_SERVICE_PARAMS = {
    "high_turnover": {"stop_probability": 0.75, "dwell_time_s": 15.0},  # p_s [-], t_d [s]
    "low_turnover":  {"stop_probability": 0.05, "dwell_time_s": 15.0},
}
CATEGORY_STOP_PROFILE = {           # Route category -> stop service profile
    "city_bus": "high_turnover",
    "express":  "high_turnover",
    "regional": "low_turnover",
    "other":    "low_turnover",
}
DEFAULT_STOP_PROFILE = "low_turnover"  # Profile for routes outside ROUTE_CATEGORIES

TRAFFIC_EVENTS_PER_KM = 4.4       # n_ev [1/km], unscheduled stop-and-go events (signals, junctions, congestion)

USE_DYNAMIC_RUNNING_SPEED = True  # True: running speed excluding dwell time; False: commercial speed
MIN_MOVING_TIME_FRACTION  = 0.5   # f_min [-], lower bound of moving time relative to scheduled trip duration


# =============================================================================
# 8. FLEET DISPATCH AND DEADHEADING
# =============================================================================
DEPOT_LAT = 69.689528             # Skattora depot, latitude  [deg]
DEPOT_LON = 19.009000             # Skattora depot, longitude [deg]

MIN_LAYOVER_TIME_S          = 0       # t_lay,min [s], minimum terminal recovery time
CIRCUITY_FACTOR             = 1.42    # f_c  [-], road distance / great-circle distance
AVG_DEADHEAD_SPEED_M_S      = 8.33    # v_DH [m/s] (approx. 30 km/h)
DEADHEAD_HEATING_MULTIPLIER = 0.5     # [-], cabin heating share during deadhead trips
DEADHEAD_GRADIENT_PCT       = 0.0     # [%], deadhead trips are evaluated on flat terrain
EARTH_RADIUS_M              = 6371000.0  # R [m], mean Earth radius (haversine distance)


# =============================================================================
# 9. CHARGING INFRASTRUCTURE AND SMART CHARGING (V1G)
# =============================================================================
GRID_LIMIT_MW     = 5.0           # P_grid,max [MW], depot grid connection capacity
DEPOT_BASELOAD_KW = 300.0         # P_base,depot [kW], workshop ventilation, staff rooms, floor heating

CHARGING_POWER_KW   = 150.0       # P_charge [kW], DC charger power at the battery
CHARGING_EFFICIENCY = 0.92        # eta_charge [-], grid -> battery
CHARGING_POWER_GRID_KW = CHARGING_POWER_KW / CHARGING_EFFICIENCY  # [kW], grid-side power per charging bus

MIN_SOC_LIMIT = 0.25              # SoC_min [-]
MAX_SOC_LIMIT = 1.00              # SoC_max [-], charging target

OVERNIGHT_CHARGE_THRESHOLD_KWH = 0.1     # [kWh], minimum energy deficit that creates an overnight charging event
V1G_ENERGY_TOLERANCE_KWH       = 0.001   # [kWh], residual energy treated as fully charged
V1G_POWER_CONVERGENCE_KW       = 50.0    # [kW], termination width of the peak-power bisection
V1G_INITIAL_CEILING_PAD_KW     = 1000.0  # [kW], margin added to the upper bisection bound


# =============================================================================
# 10. SPATIAL PROCESSING
# =============================================================================
GEOGRAPHIC_CRS = "EPSG:4326"      # WGS 84 (GTFS coordinates)
PROJECTED_CRS  = "EPSG:25833"     # ETRS89 / UTM zone 33N (metric operations, NVDB data)

SHAPE_UPSAMPLE_DIST_M   = 40.0    # ds_max [m], maximum distance between shape points after upsampling
ELEVATION_FILTER_WINDOW = 5       # [points], centred moving-median window for elevation smoothing
GRADIENT_CLIP_PCT       = 20.0    # [%], plausibility limit for road gradients


# =============================================================================
# 11. SIMULATION TIME
#    The reference day repeats: the time axis is a closed 24 h cycle. Times
#    after midnight (GTFS times >= 24:00, overnight charging) are mapped onto
#    the early hours of the same cycle. Overnight charging must be completed
#    by the next depot departure of the same bus (24 h after its first one).
# =============================================================================
LOAD_PROFILE_INTERVAL_S  = 300                        # dt_profile [s], aggregation interval of load profiles
ANALYSIS_BIN_S           = 900                        # dt_bin [s], bin width of the temporal energy analysis


# =============================================================================
# 12a. OPTIMIZATION (modules 06-09, master thesis M. S. B. Jølstad)
#    The optimization replaces the greedy assignment of module 03 and the
#    deadline heuristic of module 04. Energy per trip (module 02), the
#    deadhead model and all vehicle/charging parameters above are reused
#    unchanged, so that results are comparable with the heuristic benchmark.
# =============================================================================
RESULTS_OPT_DIR = RESULTS_DIR / "optimization"

# Connection graph (module 06)
OPT_MAX_TERMINAL_WAIT_S   = 3600    # [s], longest standing time at a terminal for a direct connection
OPT_MIN_DEPOT_WINDOW_S    = 600     # [s], shortest time at the depot for a depot-return connection
OPT_MAX_DEPOT_GAP_S       = 8 * 3600  # [s], longest gap (end of trip i to start of trip j) for a depot return
OPT_MAX_DEPOT_ARCS_PER_TRIP = 25    # [-], depot-return connections kept per trip (earliest successors first)

# Charging and grid in the optimization (modules 08, 09)
OPT_GRID_INTERVAL_S       = 900     # [s], time step of the grid constraint and the depot pool (15 min)

# Solver (all modules). "auto" tries appsi_highs (highspy), gurobi, then HiGHS via SciPy.
OPT_SOLVER                = "auto"
OPT_TIME_LIMIT_S          = 1200    # [s], time limit per MILP solve
OPT_MIP_GAP               = 0.05     # [-], relative optimality gap at which the solver stops
OPT_SLOW_RECHARGE_H       = 6.0
OPT_GUROBI_OPTIONS        = {"MIPFocus": 1, "Cuts": 0, "Heuristics": 0.2}
OPT_GRID_SWEEP_MW         = [5.0, 5.5, 6.0, 6.5, 7.0, 8.0]  # [MW], grid capacities for the fleet-grid frontier
OPT_GUROBI_OPTIONS = {"MIPFocus": 1, "Cuts": 0, "Heuristics": 0.2}
OPT_UPDATE_FIGURES        = True    # redraw the figures of module 11 after modules 06, 08 and 09

# =============================================================================
# 12. FIGURES AND MAPS (module 10 only, no influence on results)
# =============================================================================
FIGURE_FORMAT = "svg"
FIGURE_DPI    = 300               # Applies to raster formats only

PLOT_COLORS = {
    "green":     "#5B8E39",       # Smart charging / charging state
    "blue":      "#4A7FB0",       # Facility baseload / revenue service
    "purple":    "#A02B93",       # Uncontrolled charging
    "gray_line": "#999999",       # Grid connection limit
    "gray_fill": "#bdc3c7",       # Idle in depot
}

PLOT_FONT_SIZES = {
    "title":  15,
    "axis":   13,
    "legend": 11,
    "tick":   12,
}

CATEGORY_LABELS = {
    "city_bus": "City bus",
    "express":  "Express",
    "regional": "Regional",
    "other":    "Other",
}

# Colour sets of the energy breakdown charts
PIE_COLORS = {
    "operation": ["#27ae60", "#c0392b", "#f1c40f"],             # revenue driving, deadheading, layover
    "traction":  ["#3498db", "#e74c3c", "#9b59b6"],             # traction, stop penalty, traffic penalty
    "auxiliary": ["#f39c12", "#e67e22", "#d35400", "#7f8c8d"],  # heating driving, heating stops, BTMS, base aux
}
TEMPORAL_BAR_COLOR = "#3498db"

# Interactive maps
MAP_CENTER    = [69.67, 18.95]    # [lat, lon]
MAP_ZOOM      = 12
MAP_TILE_URL  = ("https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/"
                 "World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}")
MAP_TILE_ATTRIBUTION = "Esri, HERE, Garmin, NGA, USGS"

MAP_CATEGORY_COLORS = {
    "city_bus":     "#1f77b4",
    "express":      "#d62728",
    "regional":     "#2ca02c",
    "other":        "#7f7f7f",
    "unclassified": "#bcbd22",
}
MAP_NETWORK_COLOR = "#005293"
MAP_STOP_COLOR    = "red"

MAP_ELEVATION_COLORS = ["#2ca02c", "#ff7f0e", "#d62728"]   # low -> high elevation
MAP_GRADIENT_COLORS  = ["#1f77b4", "#2ca02c", "#d62728"]   # downhill -> uphill
MAP_GRADIENT_RANGE_PCT = 8.0                               # colour scale limits +/- [%]

MAP_ENERGY_COLORS = ["#27ae60", "#f1c40f", "#c0392b"]      # recuperation -> high demand
MAP_ENERGY_MIN_KWH_PER_KM = -1.5                           # lower colour scale limit [kWh/km]
MAP_ENERGY_MAX_KWH_PER_KM = 4.0                            # minimum upper colour scale limit [kWh/km]
MAP_STOP_ENERGY_THRESHOLD_WH = 250.0                       # stop events above this energy are highlighted
MAP_STOP_COLORS = {"normal": "#e67e22", "high": "#e74c3c"}

# Representative shapes for the route-level energy and gradient maps
VISUALIZATION_TARGET_SHAPES = {
    "20":  "TRO:JourneyPattern:20_Inbound_260428074623493_260324133919670",
    "26":  "TRO:JourneyPattern:26_Outbound_260427180873916_260324133919670",
    "42":  "TRO:JourneyPattern:42_Outbound_260427185151979_260324133919670",
    "401": "TRO:JourneyPattern:401_Outbound_260212091041339_260212091018041",
}
