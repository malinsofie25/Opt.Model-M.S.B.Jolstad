# Opt.Model-M.S.B.Jolstad
Optimization Model for Master Thesis in Renewable Energy 
# Optimization modules 06–09 (Master Thesis, M. S. B. Jølstad)

These modules replace the greedy vehicle assignment (module 03) and the deadline charging heuristic
(module 04) with an optimization model in Pyomo. The energy model (modules 01–02) and the parameters
in `config.py` are reused unchanged. The settings for the optimization are in section 12a of `config.py`.

## Installation

```
pip install pyomo highspy networkx        # HiGHS (free)
pip install gurobipy                      # optional: Gurobi, needs an academic licence (recommended for the full model)
```

The solver interface (`opt_solver.py`) uses the first available of: `appsi_highs` (highspy), `gurobi`,
HiGHS via SciPy. Set `OPT_SOLVER` in `config.py` to force one.

## Order of runs

Modules 01–05 must have been run first.

```
python 06_connection_graph.py        # trip-connection graph and standalone check
python 07_min_fleet.py               # schedule-only minimum fleet (matching)
python 08_charging_lp.py             # optimal charging of Kai's blocks (LP)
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

Figures are written as PNG to `results/figures` (prefix `11_`), next to the figures of module 10.
Modules 06, 08 and 09 redraw them at the end of every run; set `OPT_UPDATE_FIGURES = False` in
`config.py` to switch this off.

Depot pool: every bus that returns to the depot gets a fast (about 2.5 h) or slow recharge
(`OPT_SLOW_RECHARGE_H`, default 6 h); the MILP chooses, see `recharge` in `09_<stage>_duties.csv`.

Options for module 09:

- `--routes 20,26,40,420` solves a small verification instance (only these routes) in its own output folder.
- `--kernel` solves the MILP on the arcs suggested by the LP relaxation. Use it only if the full model does
  not solve within `OPT_TIME_LIMIT_S`; the reported gap is still measured against the full model.

Every solve appends one row to `results/optimization/09_results.csv` with the status, objective, bound, gap,
solver, run time, the exact peak from the LP of module 08, and the checks of the optimization specification.
