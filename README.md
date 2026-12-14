# Opt.Model-M.S.B.Jolstad

Optimal fleet and charging planning for electric city buses under a 5 MW grid limit: the case of Tromsø.

This repository contains the model code used in the master thesis
*"Optimal Fleet and Charging Planning for Electric City Buses Under a 5 MW Grid Limit: The Case of Tromsø"*
by Malin Sofie Berg Jølstad (Master thesis in Renewable Energy, UiT The Arctic University of Norway, December 2026).

The repository contains the full model used in the thesis:

- **Modules 01–05** are the Heuristic Model developed by Kai Beer. They calculate the energy demand of every trip
  and assign trips to buses with a greedy heuristic, followed by deadline-based smart charging at the depot.
  These modules are used with the permission of the author, including the later corrections C1–C6.
- **Modules 06–11** are the optimization modules developed in this thesis. They replace the greedy vehicle
  assignment (module 03) and the deadline charging heuristic (module 04) with an optimization model in Pyomo.
  The energy model (modules 01–02) and the parameters in `config.py` are reused unchanged. The settings for the
  optimization are in section 12a of `config.py`.

Modules 06–11 were developed with the assistance of Claude (Anthropic), which was used as a programming aid for writing, debugging and documenting the code. All code has been reviewed, tested and verified by the author.

## Repository structure

| File | Description |
|---|---|
| `01_preprocessing.py` | Filters the GTFS data to the routes of the contract, selects the reference day and adds elevation |
| `02_trip_energy.py` | Battery energy of every trip (longitudinal energy model) |
| `03_fleet_scheduling.py` | Greedy assignment of trips to buses (Heuristic Model) |
| `04_smart_charging.py` | Deadline-based coordinated charging at the depot (Heuristic Model) |
| `05_system_kpis.py` | System indicators: fleet size, energy balance, peak load, hours above the grid limit |
| `06_connection_graph.py` | Connection graph between trips and standalone check of each trip |
| `07_min_fleet.py` | Schedule-only minimum fleet (maximum matching) |
| `08_charging_lp.py` | Optimal charging for fixed vehicle blocks (LP) |
| `09_evsp_milp.py` | Integrated fleet and charging optimization (MILP) and the energy bound |
| `10_visuals_figures_analysis.py` | Figures of the Heuristic Model |
| `11_optimization_figures.py` | Figures of the optimization |
| `config.py` | All parameters, scenario switches and optimization settings |
| `energy_model.py` | Energy model used by modules 02 and 09 |
| `opt_common.py`, `opt_solver.py` | Shared functions and the solver interface for modules 06–09 |
| `run_pipeline.py`, `run_scenarios.py`, `compare_scenarios.py` | Run the full pipeline, run all scenarios and compare them |

## Data

The input data are not included in this repository, but are openly available:

- **GTFS timetable data** from Entur, the national platform for public transport data in Norway:
  <https://developer.entur.org/stops-and-timetable-data>.
  Download the GTFS extract for the Troms operating area and place the unzipped files
  (`routes.txt`, `trips.txt`, `stop_times.txt`, `stops.txt`, `shapes.txt`, `calendar.txt`, ...) in `data/gtfs/`.
- **Road network with elevation (NVDB Vegnett Pluss)** from the Norwegian Mapping Authority, distributed through
  Geonorge: <https://data.norge.no/en/datasets/41f11074-28dd-3447-9463-f4294274cde6/nvdb-vegnett-pluss>.
  Download the data set for Troms and place it in `data/nvdb/`.

The paths can be changed in `config.py`. Module 01 reads the raw data from these folders and writes the
preprocessed trips to `results/`.

## Installation

```
pip install pyomo highspy networkx        # HiGHS (free)
pip install gurobipy                      # optional: Gurobi, needs an academic licence (recommended for the full model)
```

The solver interface (`opt_solver.py`) uses the first available of: `appsi_highs` (highspy), `gurobi`,
HiGHS via SciPy. Set `OPT_SOLVER` in `config.py` to force one.

## Order of runs

Modules 01–05 of the Heuristic Model must be run first. Their results are written to `results/system`.

```
python 01_preprocessing.py
python 02_trip_energy.py
python 03_fleet_scheduling.py
python 04_smart_charging.py
python 05_system_kpis.py
```

The optimization modules are then run in this order:

```
python 06_connection_graph.py        # trip-connection graph and standalone check
python 07_min_fleet.py               # schedule-only minimum fleet (matching)
python 08_charging_lp.py             # optimal charging of the heuristic blocks (LP)
python 09_evsp_milp.py energy        # lower bound on the grid capacity for any schedule (average load)
python 09_evsp_milp.py schedule      # stage 0: schedule-only bound with the depot pool
python 09_evsp_milp.py fleet         # stage 1: minimum fleet F*
python 09_evsp_milp.py grid          # stage 2: minimum grid capacity with F <= F*
python 09_evsp_milp.py grid 150,175,200   # minimum grid capacity for several fleet sizes
python 09_evsp_milp.py limit 5.0     # stage 3: minimum fleet with depot load <= 5 MW
python 09_evsp_milp.py frontier      # fleet-grid frontier for OPT_GRID_SWEEP_MW
python 09_evsp_milp.py frontier 6,7,8     # frontier for other grid capacities [MW]
python 11_optimization_figures.py    # figures (also redrawn automatically after 06, 08 and 09)
```

`run_pipeline.py` runs the modules in this order, and `run_scenarios.py` runs them for each of the scenarios
in the thesis. In the thesis, the stages `energy`, `fleet` and `limit 5.0` were used. The stages `grid` and
`frontier` are implemented, but were not solved within the time frame of the thesis.

Figures are written as PNG to `results/figures` (prefix `11_`), next to the figures of module 10.
Modules 06, 08 and 09 redraw them at the end of every run; set `OPT_UPDATE_FIGURES = False` in
`config.py` to switch this off.

Depot pool: every bus that returns to the depot gets a fast (about 2.5 h) or slow recharge
(`OPT_SLOW_RECHARGE_H`, default 6 h); the MILP chooses, see `recharge` in `09_<stage>_duties.csv`.

Options for module 09:

- `--routes 20,26,40,420` solves a small verification instance (only these routes) in its own output folder.
- `--kernel` solves the MILP on the arcs suggested by the LP relaxation. Use it only if the full model does
  not solve within `OPT_TIME_LIMIT_S`; the reported gap is still measured against the full model.
  All runs in the thesis were solved with `--kernel`.

Every solve appends one row to `results/optimization/09_results.csv` with the status, objective, bound, gap,
solver, run time, the exact peak from the LP of module 08, and the checks of the optimization specification.
