"""
Solver interface for the Pyomo models of modules 08 and 09.

All models are formulated in Pyomo. They are solved with the first solver
that is available, in this order:

  gurobi        Gurobi via 'gurobipy' (pip install gurobipy + academic licence)
  appsi_highs   HiGHS via the 'highspy' package   (pip install highspy)
  scipy_highs   HiGHS bundled with SciPy

The last option converts the Pyomo model to matrix form with Pyomo's
LinearStandardFormCompiler and solves it with scipy.optimize.milp, which
calls the same HiGHS solver. It needs nothing beyond Pyomo and SciPy and is
used where the other packages cannot be installed. config.OPT_SOLVER can
force one of the options.
"""

import time
from dataclasses import dataclass

import numpy as np
import pyomo.environ as pyo
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix

import config


@dataclass
class SolveResult:
    status: str          # "optimal", "time_limit_feasible", "infeasible", "error"
    objective: float     # objective value of the best solution (nan if none)
    bound: float         # best proven bound (equals objective when optimal)
    gap: float           # relative optimality gap
    seconds: float
    solver: str


def _scipy_highs(model, time_limit, mip_gap, verbose) -> SolveResult:
    from pyomo.repn.plugins.standard_form import LinearStandardFormCompiler

    t0 = time.time()
    rep = LinearStandardFormCompiler().write(model, mixed_form=True)
    obj = next(model.component_data_objects(pyo.Objective, active=True))
    sign = 1.0 if obj.sense == pyo.minimize else -1.0
    c = sign * np.asarray(rep.c.todense()).ravel()
    offset = sign * float(np.asarray(rep.c_offset).ravel()[0]) if len(rep.c_offset) else 0.0

    lb = np.array([-np.inf if v.lb is None else v.lb for v in rep.columns], float)
    ub = np.array([np.inf if v.ub is None else v.ub for v in rep.columns], float)
    integrality = np.array([1 if v.is_integer() else 0 for v in rep.columns])
    rhs = np.asarray(rep.rhs, float)
    btype = np.array([r.bound_type for r in rep.rows])
    row_lb = np.where(btype == 1, -np.inf, rhs)
    row_ub = np.where(btype == -1, np.inf, rhs)

    if not integrality.any() and rep.A.shape[0] > 50000:
        return _scipy_ipm(rep, c, offset, sign, lb, ub, btype, rhs, time_limit, t0)
    options = {"disp": verbose, "time_limit": time_limit, "mip_rel_gap": mip_gap, "presolve": True}
    constraints = [LinearConstraint(csr_matrix(rep.A), row_lb, row_ub)] if rep.A.shape[0] else []
    res = milp(c, constraints=constraints, integrality=integrality, bounds=Bounds(lb, ub), options=options)
    seconds = time.time() - t0

    if res.x is None:
        status = "infeasible" if res.status == 2 else "error"
        return SolveResult(status, np.nan, np.nan, np.nan, seconds, "scipy_highs")
    for var, val in zip(rep.columns, res.x):
        var.set_value(round(val) if var.is_integer() else val, skip_validation=True)
    objective = sign * (res.fun + offset)
    bound = getattr(res, "mip_dual_bound", None)
    bound = sign * (bound + offset) if bound is not None and np.isfinite(bound) else objective
    gap = getattr(res, "mip_gap", 0.0) if integrality.any() else 0.0
    status = "optimal" if res.status == 0 else "time_limit_feasible"
    return SolveResult(status, objective, bound, float(gap or 0.0), seconds, "scipy_highs")


def _scipy_ipm(rep, c, offset, sign, lb, ub, btype, rhs, time_limit, t0) -> SolveResult:
    """Large pure LPs (LP relaxations) with the HiGHS interior-point method, which is faster here."""
    from scipy.optimize import linprog
    from scipy.sparse import vstack
    A = csr_matrix(rep.A)
    le, ge, eq = btype == 1, btype == -1, btype == 0
    res = linprog(c, A_ub=vstack([A[le], -A[ge]]), b_ub=np.concatenate([rhs[le], -rhs[ge]]),
                  A_eq=A[eq], b_eq=rhs[eq], bounds=np.c_[lb, ub], method="highs-ipm",
                  options={"time_limit": float(time_limit)})
    seconds = time.time() - t0
    if res.status != 0:
        return SolveResult("infeasible" if res.status == 2 else "error", np.nan, np.nan, np.nan, seconds, "scipy_ipm")
    for var, val in zip(rep.columns, res.x):
        var.set_value(val, skip_validation=True)
    obj = sign * (res.fun + offset)
    return SolveResult("optimal", obj, obj, 0.0, seconds, "scipy_ipm")


def _pyomo_solver(name, model, time_limit, mip_gap, verbose, warmstart) -> SolveResult:
    t0 = time.time()
    if name == "appsi_highs":
        from pyomo.contrib.appsi.solvers import Highs
        solver = Highs()
        if not any(v.is_integer() and not v.fixed for v in model.component_data_objects(pyo.Var)):
            solver.highs_options = {"solver": "ipm"}          # large LP relaxations: interior point is faster
        solver.config.time_limit = time_limit
        solver.config.mip_gap = mip_gap
        solver.config.load_solution = False
        solver.config.stream_solver = verbose
        solver.config.warmstart = warmstart
        res = solver.solve(model)
        ok = res.best_feasible_objective is not None
        if ok:
            res.solution_loader.load_vars()
        bound = res.best_objective_bound
        obj = res.best_feasible_objective if ok else np.nan
        no_solution = "error" if "infeasible" not in str(res.termination_condition).lower() else "infeasible"
    else:  # gurobi (gurobipy) and other classic Pyomo interfaces
        solver = pyo.SolverFactory("gurobi_direct" if name == "gurobi" else name)
        solver.options["TimeLimit"] = time_limit
        solver.options["MIPGap"] = mip_gap
        if name == "gurobi":
            for key, val in getattr(config, "OPT_GUROBI_OPTIONS", {}).items():
                solver.options[key] = val
        res = solver.solve(model, tee=verbose, load_solutions=False, warmstart=warmstart)
        tc = str(res.solver.termination_condition).lower()
        no_solution = "infeasible" if "infeasible" in tc else "error"
        ok = len(res.solution) > 0 and "infeasible" not in tc and "unbounded" not in tc
        obj = np.nan
        if ok:
            model.solutions.load_from(res)
            try:
                obj = pyo.value(next(model.component_data_objects(pyo.Objective, active=True)))
            except ValueError:                  # no usable values loaded
                ok = False
        bound = res.problem.lower_bound
    gap = abs(obj - bound) / max(abs(obj), 1e-9) if ok and bound is not None else np.nan
    status = ("optimal" if (gap or 0) <= mip_gap + 1e-6 else "time_limit_feasible") if ok else no_solution
    return SolveResult(status, obj, bound if bound is not None else np.nan, gap, time.time() - t0, name)


def solve(model, time_limit=None, mip_gap=None, verbose=False, warmstart=False) -> SolveResult:
    """
    Solve a Pyomo model with the configured or first available solver.
    warmstart=True passes the current variable values as a starting solution
    (appsi_highs and gurobi; ignored by scipy_highs).
    """
    time_limit = config.OPT_TIME_LIMIT_S if time_limit is None else time_limit
    mip_gap = config.OPT_MIP_GAP if mip_gap is None else mip_gap
    order = ["gurobi", "appsi_highs", "scipy_highs"] if config.OPT_SOLVER == "auto" else [config.OPT_SOLVER]
    for name in order:
        if name == "scipy_highs":
            return _scipy_highs(model, time_limit, mip_gap, verbose)
        try:
            factory = pyo.SolverFactory("gurobi_direct" if name == "gurobi" else name)
            available = factory.available(exception_flag=False)
        except Exception:
            available = False
        if available:
            try:
                return _pyomo_solver(name, model, time_limit, mip_gap, verbose, warmstart)
            except Exception as err:            # e.g. size-limited Gurobi licence: try the next solver
                print(f"Solver {name} failed ({err}); trying the next one.", flush=True)
    raise RuntimeError(f"No solver available from {order}.")