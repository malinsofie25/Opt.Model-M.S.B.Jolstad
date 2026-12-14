"""
Module 09: battery-constrained fleet and charging optimization (Pyomo MILP).

Arc-based electric vehicle scheduling model on the connection graph of
module 06 (optimization specification, Sections 2-4).

A vehicle duty starts with a pull-out arc from Skattora and ends with a
pull-in arc back to Skattora. Inside a duty, trips are linked by direct
arcs (terminal layover) or depot arcs (return to Skattora with partial
charging). Between duties the buses wait in the depot pool. All buses are
identical, so a returning bus can take any later duty once it is fully
recharged. The pool is periodic over 24 h because the reference day
repeats; overnight charging is therefore limited by the actual departures
of the next morning (specification, Section 2.4).

Variables
  z[a]   binary, arc a is used
  w[a]   battery energy at the end of trip i above the lowest allowed level
         lo[a], if the bus continues via arc a                      [kWh]
  c[a]   energy charged into the battery during depot arc a          [kWh]
  R[t]   fully charged buses in the depot at the start of interval t [-]
  U[t]   energy still missing in the recharging buses at the start of t [kWh]
  Q[t]   energy charged into recharging buses during interval t       [kWh]
  F      fleet size = buses on duty + buses in the depot             [-]
  P      depot grid capacity (grid-coupled stages)                   [kW]

Energy flow (no big-M constraints). The energy at the end of trip i when
the bus continues via arc a is x[a] = lo[a] z[a] + w[a], where lo[a] is the
reserve E_min (minus the relaxation r_i, see below) plus the deadhead
energy to the depot for depot and pull-in arcs. The energy at the start of
trip j is x[a] - e[a] z[a] + c[a], and E_max - e[a] after a pull-out. Then

  coverage   sum z over arcs into j = 1 and out of i = 1             every trip
  balance    sum_out x[a] = sum_in (energy at the start of j) - e_trip,j
  bounds     w[a] <= (E_max - lo[a]) z[a]                            direct, pull-in
             c[a] <= P_chg * window[a] * z[a]                        depot
             w[a] + c[a] <= (E_max - E_floor,i) z[a]                 depot (battery <= E_max)

Depot pool. A bus that pulls in is recharging for a time L and is then full
and ready for any duty. The MILP chooses L for every returning bus: 'fast'
(the time to charge from the lowest allowed energy to full at charger power,
2.5 h in 15-min steps) or 'slow' (OPT_SLOW_RECHARGE_H, e.g. overnight). A
slow bus is unavailable for longer but its charging can be spread out, which
lowers the depot peak. Each pull-in arc exists once per recharge class.

  ready      R[t+1] = R[t] - D[t] + (buses whose recharge time ends in t),  R[t] >= D[t]
  energy     U[t+1] = U[t] - Q[t] + (missing energy of buses arriving in t)
             Q[t] <= U[t],   U[t] <= missing energy of the buses still recharging
             Q[t] <= P_chg * dt * (number of buses recharging)    one charger per bus
  fleet      F = R[0] + buses recharging at midnight + duties on the road at midnight
  grid       P_base + daytime depot charging[t] + Q[t] / (eta dt) <= P   every interval t

D[t] = pull-outs in interval t. Within an interval, departures are taken at
its start and arrivals at its end (conservative). In the grid constraint the
energy of a depot arc is spread evenly over its window, and the energy of
recharging buses is pooled. Afterwards every duty is given a ready bus
(first in, first out) and the charging of all buses is re-scheduled per bus
with the LP of module 08 on 5-min steps; that LP gives the reported peak.

r_i is zero except for the trips that no fully charged bus can serve from
and back to the depot (module 06); for these the reserve is reduced by
the missing energy plus 1 kWh (numerical margin), so that every passenger
trip stays in service.

Stages (lexicographic, specification Section 3)
  energy     lower bound on P for any schedule: average load with the least
             possible deadhead and standing energy (network LP)
  schedule   min F without battery constraints (cyclic schedule-only bound)
  fleet      min F, grid not limited
  grid       min P with F <= N (N = minimum fleet, or a list: grid 150,175,200)
  limit      min F with P <= a given capacity (e.g. 5 MW)
  frontier   'limit' for every capacity in OPT_GRID_SWEEP_MW

Usage
  python 09_evsp_milp.py energy | schedule | fleet | grid [N,...] | limit [MW] | frontier [MW,...]   [--kernel]

  --kernel solves the MILP on the arcs suggested by the LP relaxation (see
  lp_kernel). Use it only if the full model does not solve within
  OPT_TIME_LIMIT_S on the computer at hand; the reported gap stays valid.

Inputs   config.RESULTS_OPT_DIR  06_trips.csv, 06_arcs.csv, 06_deadheads.npz,
                                 06_standalone_infeasible.csv
Outputs  config.RESULTS_OPT_DIR  09_<tag>_blocks.csv, 09_<tag>_charging_events.csv,
                                 09_<tag>_profile.csv, 09_results.csv (one row per solve)
"""

import json
import sys
import time

import numpy as np
import pandas as pd
import pyomo.environ as pyo

import config
from opt_common import DAY_S, E_MAX_KWH, E_MIN_KWH, interval_overlaps, load_module, update_figures
from opt_solver import solve

OUT = config.RESULTS_OPT_DIR


# =============================================================================
# DATA
# =============================================================================
def load_data():
    trips = pd.read_csv(OUT / "06_trips.csv")
    arcs = pd.read_csv(OUT / "06_arcs.csv")
    dh = np.load(OUT / "06_deadheads.npz")
    infeasible = pd.read_csv(OUT / "06_standalone_infeasible.csv")
    relax = np.zeros(len(trips))
    relax[infeasible["trip_index"].to_numpy(int)] = infeasible["shortfall_kwh"].to_numpy() + 1.0  # +1 kWh numerical margin
    floor = E_MIN_KWH - relax                                   # lowest energy after a trip
    arcs["e_in"] = 0.0                                          # deadhead energy to the depot
    to_depot = arcs["kind"].isin(["depot", "pullin"])
    arcs.loc[to_depot, "e_in"] = dh["e_id"][arcs.loc[to_depot, "i"].to_numpy(int)]
    arcs["lo"] = 0.0
    leaves = arcs["kind"] != "pullout"
    arcs.loc[leaves, "lo"] = floor[arcs.loc[leaves, "i"].to_numpy(int)] + arcs.loc[leaves, "e_in"]
    # Every pull-in exists twice: 'fast' (full after the shortest possible recharge) and
    # 'slow' (full after OPT_SLOW_RECHARGE_H). The MILP picks one per returning bus.
    arcs["recharge"] = ""
    pin = arcs["kind"] == "pullin"
    arcs.loc[pin, "recharge"] = "fast"
    slow = arcs[pin].copy()
    slow["recharge"] = "slow"
    arcs = pd.concat([arcs, slow], ignore_index=True)
    arcs["arc_id"] = np.arange(len(arcs))
    return trips, arcs, floor


def subset(trips, arcs, floor, routes):
    """Small verification instance: only the trips of the given routes (route_short_name)."""
    keep = trips["route_short_name"].astype(str).isin(routes).to_numpy()
    new = -np.ones(len(trips), int)
    new[keep] = np.arange(keep.sum())
    ok = ((arcs["i"] < 0) | keep[arcs["i"].clip(lower=0)]) & ((arcs["j"] < 0) | keep[arcs["j"].clip(lower=0)])
    arcs = arcs[ok].copy()
    arcs["i"] = np.where(arcs["i"] >= 0, new[arcs["i"].clip(lower=0)], -1)
    arcs["j"] = np.where(arcs["j"] >= 0, new[arcs["j"].clip(lower=0)], -1)
    return trips[keep].reset_index(drop=True), arcs.reset_index(drop=True), floor[keep]


# =============================================================================
# MODEL
# =============================================================================
def build_model(trips, arcs, floor, energy=True, grid=False, grid_limit_kw=None,
                fleet_limit=None, objective="fleet"):
    n, dt = len(trips), config.OPT_GRID_INTERVAL_S
    n_int, dt_h = DAY_S // dt, dt / 3600.0
    e_trip = trips["total_energy_kwh"].to_numpy(float)
    kind = arcs["kind"].to_numpy()
    ai, aj = arcs["i"].to_numpy(int), arcs["j"].to_numpy(int)
    e_arc, e_in, lo = (arcs[c].to_numpy(float) for c in ("energy_kwh", "e_in", "lo"))
    maxc = arcs["max_charge_kwh"].to_numpy(float)
    depot, pullout, pullin = (np.nonzero(kind == k)[0] for k in ("depot", "pullout", "pullin"))
    capped = np.nonzero((kind == "direct") | (kind == "pullin"))[0]
    leaves = np.nonzero(kind != "pullout")[0]

    into = {j: [] for j in range(n)}
    outof = {i: [] for i in range(n)}
    for k in range(len(arcs)):
        if aj[k] >= 0:
            into[aj[k]].append(k)
        if ai[k] >= 0:
            outof[ai[k]].append(k)
    t_out = arcs["win_end_s"].to_numpy(float)                  # pull-out: leaves the depot
    t_in = arcs["win_start_s"].to_numpy(float)                 # pull-in: arrives at the depot
    # recharge time after a pull-in: from the lowest allowed energy to full, at charger power
    lag = np.zeros(len(arcs), int)
    if energy:
        lag[pullin] = np.ceil((E_MAX_KWH - floor[ai[pullin]]) / config.CHARGING_POWER_KW / dt_h - 1e-9)
        if "recharge" in arcs:                   # slow recharge: ready later, charging spread over more time
            slow = pullin[arcs["recharge"].to_numpy()[pullin] == "slow"]
            slow_lag = int(np.ceil(getattr(config, "OPT_SLOW_RECHARGE_H", 6.0) / dt_h))
            lag[slow] = np.maximum(lag[slow], slow_lag)
    dep, arr, ready, charging = ({t: [] for t in range(n_int)} for _ in range(4))
    for k in pullout:
        dep[int((t_out[k] % DAY_S) // dt)].append(k)
    for k in pullin:
        s_k = int((t_in[k] % DAY_S) // dt)                    # arrives at the end of interval s_k
        arr[s_k].append(k)
        ready[(s_k + lag[k]) % n_int].append(k)               # full and ready from interval s_k + lag + 1
        for t in range(s_k + 1, s_k + lag[k] + 1):
            charging[t % n_int].append(k)

    m = pyo.ConcreteModel()
    m.A = pyo.Set(initialize=range(len(arcs)))
    m.T = pyo.Set(initialize=range(n_int))
    m.z = pyo.Var(m.A, within=pyo.Binary)
    m.F = pyo.Var(within=pyo.NonNegativeIntegers)
    m.R = pyo.Var(m.T, within=pyo.NonNegativeReals)

    # --- coverage and depot pool (number of buses) ------------------------------
    m.cover_in = pyo.Constraint(range(n), rule=lambda m, j: sum(m.z[k] for k in into[j]) == 1)
    m.cover_out = pyo.Constraint(range(n), rule=lambda m, i: sum(m.z[k] for k in outof[i]) == 1)
    D = lambda m, t: sum(m.z[k] for k in dep[t])
    m.pool_ready = pyo.Constraint(m.T, rule=lambda m, t: m.R[(t + 1) % n_int]
                                  == m.R[t] - D(m, t) + sum(m.z[k] for k in ready[t]))
    m.pool_avail = pyo.Constraint(m.T, rule=lambda m, t: m.R[t] - D(m, t) >= 0)
    m.fleet_def = pyo.Constraint(expr=m.F == m.R[0] + sum(m.z[k] for k in charging[0])
                                 + sum(m.z[k] for k in pullout if t_out[k] < DAY_S)
                                 - sum(m.z[k] for k in pullin if t_in[k] < DAY_S))

    if energy:
        m.L = pyo.Set(initialize=leaves.tolist())
        m.Dp = pyo.Set(initialize=depot.tolist())
        m.w = pyo.Var(m.L, within=pyo.NonNegativeReals)
        m.c = pyo.Var(m.Dp, bounds=lambda m, k: (0.0, maxc[k]))
        m.U = pyo.Var(m.T, within=pyo.NonNegativeReals)
        m.Q = pyo.Var(m.T, within=pyo.NonNegativeReals)

        def x_end(m, k):          # energy at the end of trip ai[k] if the bus continues via arc k
            return lo[k] * m.z[k] + m.w[k]

        def x_start(m, k):        # energy at the start of trip aj[k] if arc k is used
            if kind[k] == "pullout":
                return (E_MAX_KWH - e_arc[k]) * m.z[k]
            return x_end(m, k) - e_arc[k] * m.z[k] + (m.c[k] if kind[k] == "depot" else 0.0)

        m.balance = pyo.Constraint(range(n), rule=lambda m, j: sum(x_end(m, k) for k in outof[j])
                                   == sum(x_start(m, k) for k in into[j]) - e_trip[j])
        m.w_cap = pyo.Constraint(capped.tolist(), rule=lambda m, k: m.w[k] <= (E_MAX_KWH - lo[k]) * m.z[k])
        m.charge_on = pyo.Constraint(m.Dp, rule=lambda m, k: m.c[k] <= maxc[k] * m.z[k])
        m.charge_cap = pyo.Constraint(m.Dp, rule=lambda m, k: m.w[k] + m.c[k]
                                      <= (E_MAX_KWH - floor[ai[k]]) * m.z[k])

        # --- depot pool (energy): missing energy of the buses that are recharging --
        deficit = lambda m, k: (E_MAX_KWH - floor[ai[k]]) * m.z[k] - m.w[k]
        m.pool_energy = pyo.Constraint(m.T, rule=lambda m, t: m.U[(t + 1) % n_int]
                                       == m.U[t] - m.Q[t] + sum(deficit(m, k) for k in arr[t]))
        m.pool_charge = pyo.Constraint(m.T, rule=lambda m, t: m.Q[t] <= m.U[t])
        m.pool_full = pyo.Constraint(m.T, rule=lambda m, t: m.U[t] <= sum(deficit(m, k) for k in charging[t]))
        m.pool_rate = pyo.Constraint(m.T, rule=lambda m, t: m.Q[t]
                                     <= config.CHARGING_POWER_KW * dt_h * sum(m.z[k] for k in charging[t]))
        m.deadhead_energy = pyo.Expression(expr=sum(e_arc[k] * m.z[k] for k in range(len(arcs))))

    if grid:
        share = {t: [] for t in range(n_int)}
        for k in depot:
            w = arcs.at[k, "win_end_s"] - arcs.at[k, "win_start_s"]
            for t, sec in interval_overlaps(arcs.at[k, "win_start_s"], arcs.at[k, "win_end_s"], dt).items():
                share[t].append((k, sec / w))
        kw = 1.0 / (config.CHARGING_EFFICIENCY * dt_h)          # battery kWh in interval -> grid kW
        m.P = pyo.Var(bounds=(config.DEPOT_BASELOAD_KW, grid_limit_kw))
        m.grid = pyo.Constraint(m.T, rule=lambda m, t: config.DEPOT_BASELOAD_KW
                                + kw * (sum(f * m.c[k] for k, f in share[t]) + m.Q[t]) <= m.P)
    if fleet_limit is not None:
        m.fleet_limit = pyo.Constraint(expr=m.F <= fleet_limit)

    if objective == "fleet":
        m.obj = pyo.Objective(expr=m.F, sense=pyo.minimize)
    elif objective == "grid":
        m.obj = pyo.Objective(expr=m.P, sense=pyo.minimize)
    return m


def greedy_start(trips, arcs, floor):
    """
    Feasible starting solution for the MILP (warm start), in the spirit of the
    greedy assignment of module 03. Trips are taken in order of departure.
    Each trip goes to the bus on duty that reaches it with the shortest
    terminal wait, else to a bus on duty that can return to Skattora and
    charge in between, else a fully charged bus leaves the depot. A bus only
    takes a trip if it can still return to the depot above its reserve.
    Returns z (0/1 per arc).
    """
    n = len(trips)
    e_trip = trips["total_energy_kwh"].to_numpy(float)
    order = np.argsort(trips["start_time_sec"].to_numpy(float), kind="stable")
    kind = arcs["kind"].to_numpy()
    ai, aj = arcs["i"].to_numpy(int), arcs["j"].to_numpy(int)
    e_arc, e_in = arcs["energy_kwh"].to_numpy(float), arcs["e_in"].to_numpy(float)
    maxc, wait = arcs["max_charge_kwh"].to_numpy(float), arcs["standing_s"].to_numpy(float)
    win = (arcs["win_end_s"] - arcs["win_start_s"]).to_numpy(float)
    direct, via_depot, pull_out, pull_in = {}, {}, {}, {}
    for k in range(len(arcs)):
        if kind[k] == "direct":
            direct.setdefault(aj[k], []).append(k)
        elif kind[k] == "depot":
            via_depot.setdefault(aj[k], []).append(k)
        elif kind[k] == "pullout":
            pull_out[aj[k]] = k
        else:
            if "recharge" not in arcs or arcs.at[k, "recharge"] != "slow":
                pull_in[ai[k]] = k          # the start uses fast recharge
    e_home = np.array([e_in[pull_in[i]] for i in range(n)])  # energy to return to the depot after trip i
    z, e_end, open_end = np.zeros(len(arcs)), np.zeros(n), np.zeros(n, bool)
    for j in order:
        need = e_trip[j] + floor[j] + e_home[j]              # energy needed at the start of trip j
        best = None
        for k in sorted(direct.get(j, []), key=lambda k: wait[k]):
            if open_end[ai[k]] and e_end[ai[k]] - e_arc[k] >= need:
                best = (k, e_end[ai[k]] - e_arc[k])
                break
        if best is None:
            for k in sorted(via_depot.get(j, []), key=lambda k: win[k]):
                i = ai[k]
                if open_end[i]:
                    at_depot = e_end[i] - e_in[k]
                    e_start = at_depot + min(maxc[k], E_MAX_KWH - at_depot) - (e_arc[k] - e_in[k])
                    if e_start >= need:
                        best = (k, e_start)
                        break
        if best is None:
            best = (pull_out[j], E_MAX_KWH - e_arc[pull_out[j]])
        k, e_start = best
        z[k] = 1.0
        if ai[k] >= 0:
            open_end[ai[k]] = False
        e_end[j], open_end[j] = e_start - e_trip[j], True
    for i in np.nonzero(open_end)[0]:
        z[pull_in[i]] = 1.0
    return z


def warm_start(m, z0):
    """Fix z to z0, solve the remaining (continuous) problem and free z again."""
    for k in m.z:
        m.z[k].fix(round(z0[k]))
    res = solve(m)
    for k in m.z:
        m.z[k].unfix()
    return res


def lp_kernel(trips, arcs, floor, model_args, k_direct=8, k_depot=4):
    """
    Kernel of promising arcs from the LP relaxation (kernel search,
    Angelelli et al., 2010). Used only when the full MILP cannot be solved
    within the time limit on the available computer.

    The kernel holds every arc with a positive value in the LP relaxation,
    all pull-out and pull-in arcs, and per trip the k_direct direct and
    k_depot depot connections with the shortest waiting time. The MILP is
    then solved on the kernel. The LP relaxation of the full model is a
    valid lower bound, so the optimality gap reported is for the full model.

    Returns (kernel arcs with a new index, LP bound, LP solve time).
    """
    m = build_model(trips, arcs, floor, **model_args)
    pyo.TransformationFactory("core.relax_integer_vars").apply_to(m)
    res = solve(m)
    if res.status != "optimal":
        return None, np.nan, res.seconds
    z = np.array([pyo.value(m.z[k]) for k in range(len(arcs))])
    keep = (z > 1e-6) | arcs["kind"].isin(["pullout", "pullin"]).to_numpy()
    for kind, k in (("direct", k_direct), ("depot", k_depot)):
        sub = arcs[arcs["kind"] == kind]
        wait = sub["standing_s"] if kind == "direct" else sub["win_end_s"] - sub["win_start_s"]
        first = sub.assign(w=wait).sort_values(["i", "w"]).groupby("i").head(k).index
        keep[first] = True
    return arcs[keep].reset_index(drop=True), res.objective, res.seconds


# =============================================================================
# SOLUTION -> DUTIES, CHARGING TASKS, CHECKS
# =============================================================================
def dispatch_pairing(dep_s, arr_s, arr_kwh, fleet):
    """
    Give every duty a bus from the depot, as a depot dispatcher would: the
    bus that leaves is the one that arrived first among the buses that are
    full, assuming each bus charges at charger power from its arrival. If no
    bus is full (not expected after the MILP), the bus with the most energy
    leaves. This pairs every duty end with the next duty of the same bus. The
    simulation starts with all buses full in the depot, runs four days and
    uses day 2 (periodic steady state).
    Returns, per duty b, (next duty, arrival time, departure time) in seconds.
    """
    dur, dc = arr_s - dep_s, dep_s % DAY_S
    full_after = (E_MAX_KWH - arr_kwh) / config.CHARGING_POWER_KW * 3600.0
    events = []
    for day in range(4):
        for b in range(len(dep_s)):
            t_dep = dc[b] + day * DAY_S
            events.append((t_dep, 1, b, day))                  # departure (after arrivals at equal times)
            events.append((t_dep + dur[b], 0, b, day))         # arrival of the same duty
    events.sort()
    parked = [(-1e9, -1e9, None, None)] * fleet                # (full from, arrival time, duty, day)
    nxt = {}
    for t, typ, b, day in events:
        if typ == 0:
            parked.append((t + full_after[b], t, b, day))
            continue
        if not parked:
            raise RuntimeError("Depot pool empty in the pairing - fleet too small.")
        full = [q for q in range(len(parked)) if parked[q][0] <= t]
        best = min(full, key=lambda q: parked[q][1]) if full else min(range(len(parked)), key=lambda q: parked[q][0])
        _, t_in, b_in, day_in = parked.pop(best)
        if b_in is not None:
            nxt[(b_in, day_in)] = (b, t_in, t)
    return {b: nxt[(b, 1)] for b in range(len(dep_s))}


def extract(m, trips, arcs, floor):
    """Duties, charging tasks and pool pairing from a solved model."""
    z = np.array([pyo.value(m.z[k]) > 0.5 for k in range(len(arcs))])
    w = {k: pyo.value(m.w[k]) for k in m.w}
    c = {k: pyo.value(m.c[k]) for k in m.c}
    used = arcs[z]
    incoming = {int(r.j): r for r in used.itertuples() if r.j >= 0}
    outgoing = {int(r.i): r for r in used.itertuples() if r.i >= 0}
    e_trip = trips["total_energy_kwh"].to_numpy(float)
    start, end = trips["start_time_sec"].to_numpy(float), trips["end_time_sec"].to_numpy(float)
    op_type = {"pullout": "new_duty", "direct": "terminal_layover", "depot": "depot_return"}

    blocks, events, duties = [], [], []
    firsts = sorted(used.loc[used["kind"] == "pullout", "j"].astype(int), key=lambda j: start[j])
    for b, i in enumerate(firsts):
        arc_in = incoming[i]
        e_start = E_MAX_KWH - arc_in.energy_kwh
        dep_s = arc_in.win_end_s
        while True:
            out = outgoing[i]
            e_end = e_start - e_trip[i]
            blocks.append({"duty_id": b, "trip_id": trips.at[i, "trip_id"], "route_id": trips.at[i, "route_id"],
                           "start_time_sec": start[i], "end_time_sec": end[i], "trip_energy_kwh": e_trip[i],
                           "deadhead_energy_kwh": arc_in.energy_kwh, "deadhead_distance_km": arc_in.deadhead_km,
                           "return_energy_kwh": 0.0, "return_distance_km": 0.0,
                           "soc_start": e_start / config.BATTERY_CAPACITY_KWH,
                           "soc_end": e_end / config.BATTERY_CAPACITY_KWH,
                           "soc_floor": floor[i] / config.BATTERY_CAPACITY_KWH,
                           "operation_type": op_type[arc_in.kind]})
            if out.kind == "pullin":
                blocks[-1].update({"return_energy_kwh": out.energy_kwh, "return_distance_km": out.deadhead_km})
                duties.append({"duty_id": b, "dep_s": dep_s, "arr_s": out.win_start_s,
                               "arrival_energy_kwh": e_end - out.e_in,
                               "recharge": getattr(out, "recharge", "")})
                break
            charge = c.get(out.Index, 0.0) if out.kind == "depot" else 0.0
            if charge > config.V1G_ENERGY_TOLERANCE_KWH:
                events.append({"duty_id": b, "type": "depot_return", "start_s": out.win_start_s,
                               "deadline_s": out.win_end_s, "energy_charged_kwh": charge})
            e_start = e_end - out.energy_kwh + charge
            arc_in, i = out, int(out.j)

    duties = pd.DataFrame(duties)
    fleet = int(round(pyo.value(m.F)))
    pairs = dispatch_pairing(duties["dep_s"].to_numpy(float), duties["arr_s"].to_numpy(float),
                             duties["arrival_energy_kwh"].to_numpy(float), fleet)
    stays = pd.DataFrame([(b, *pairs[b]) for b in duties["duty_id"]],
                         columns=["duty_id", "next_duty_id", "pool_arrival_s", "pool_departure_s"])
    duties = duties.merge(stays, on="duty_id")
    need = E_MAX_KWH - duties["arrival_energy_kwh"]
    possible = config.CHARGING_POWER_KW * (duties["pool_departure_s"] - duties["pool_arrival_s"]) / 3600.0
    duties["pool_shortfall_kwh"] = (need - possible).clip(lower=0.0)
    for b, t_in, t_out, e in zip(duties["duty_id"], duties["pool_arrival_s"], duties["pool_departure_s"],
                                 np.minimum(need, possible)):
        events.append({"duty_id": b, "type": "depot_pool", "start_s": t_in, "deadline_s": t_out,
                       "energy_charged_kwh": e})
    events = pd.DataFrame(events)
    events["energy_grid_kwh"] = events["energy_charged_kwh"] / config.CHARGING_EFFICIENCY
    return pd.DataFrame(blocks), events, duties


def checks(trips, blocks, events, duties) -> dict:
    """Non-negotiable checks of the optimization specification (Section 7)."""
    counts = blocks["trip_id"].value_counts()
    consumed = blocks[["trip_energy_kwh", "deadhead_energy_kwh", "return_energy_kwh"]].to_numpy().sum()
    return {
        "all_trips_once": bool(len(counts) == len(trips) and (counts == 1).all()),
        "soc_within_limits": bool((blocks["soc_end"] >= blocks["soc_floor"] - 1e-6).all()
                                  and (blocks["soc_start"] <= config.MAX_SOC_LIMIT + 1e-6).all()),
        "energy_balance_kwh": round(float(consumed - events["energy_charged_kwh"].sum()
                                          - duties["pool_shortfall_kwh"].sum()), 6),
        "pool_shortfall_kwh": round(float(duties["pool_shortfall_kwh"].sum()), 3),
        "trips_below_25pct": int((blocks["soc_end"] < config.MIN_SOC_LIMIT - 1e-6).sum()),
    }


# =============================================================================
# STAGES
# =============================================================================
def run(stage: str, trips, arcs, floor, grid_limit_mw=None, fleet_fixed=None, kernel=False):
    args = {"schedule": dict(energy=False), "fleet": dict(),
            "grid": dict(grid=True, fleet_limit=fleet_fixed, objective="grid"),
            "limit": dict(grid=True, grid_limit_kw=grid_limit_mw * 1000.0 if grid_limit_mw else None)}[stage]
    row = {"stage": stage, "grid_limit_mw": grid_limit_mw, "fleet_fixed": fleet_fixed, "kernel": kernel}
    lp_bound, lp_s = np.nan, 0.0
    if kernel:
        arcs, lp_bound, lp_s = lp_kernel(trips, arcs, floor, args)
        if arcs is None:                       # LP relaxation infeasible -> MILP infeasible
            row.update({"status": "infeasible", "solve_s": round(lp_s, 1), "solver": "LP relaxation"})
            return _log(row)
    t0 = time.time()
    m = build_model(trips, arcs, floor, **args)
    build_s = time.time() - t0
    start = stage != "schedule"                # warm start from the greedy solution
    if start:
        ws = warm_start(m, greedy_start(trips, arcs, floor))
        row["start_objective"] = ws.objective
    res = solve(m, verbose=True, warmstart=start)
    bound, gap = res.bound, res.gap
    if kernel and np.isfinite(res.objective):  # valid bound for the full model: its LP relaxation
        bound = np.ceil(lp_bound - 1e-6) if stage != "grid" else lp_bound
        gap = (res.objective - bound) / max(abs(res.objective), 1e-9)
    row.update({"status": res.status, "objective": res.objective, "bound": bound, "gap": gap,
                "arcs": len(arcs), "build_s": round(build_s, 1), "lp_s": round(lp_s, 1),
                "solve_s": round(res.seconds, 1), "solver": res.solver})
    feasible = res.status in ("optimal", "time_limit_feasible")
    if feasible:
        row["fleet"] = int(round(pyo.value(m.F)))
    if feasible and stage != "schedule":
        blocks, events, duties = extract(m, trips, arcs, floor)
        tag = stage if grid_limit_mw is None else f"{stage}_{grid_limit_mw:g}MW"
        blocks.to_csv(OUT / f"09_{tag}_blocks.csv", index=False)
        events.to_csv(OUT / f"09_{tag}_charging_events.csv", index=False)
        duties.to_csv(OUT / f"09_{tag}_duties.csv", index=False)
        lp = load_module("08_charging_lp.py")
        _, peak_kw, load = lp.min_peak_lp(events[["start_s", "deadline_s", "energy_grid_kwh"]])
        if load is not None:
            pd.DataFrame({"interval": range(len(load)), "grid_load_mw": load / 1000.0}).to_csv(
                OUT / f"09_{tag}_profile.csv", index=False)
        row.update({"duties": len(duties),
                    "milp_grid_mw": pyo.value(m.P) / 1000.0 if hasattr(m, "P") else np.nan,
                    "peak_lp_mw": peak_kw / 1000.0,
                    "hours_above_5mw": float((load / 1000.0 > config.GRID_LIMIT_MW + 1e-6).sum()
                                             * config.LOAD_PROFILE_INTERVAL_S / 3600.0) if load is not None else np.nan,
                    "energy_grid_mwh": events["energy_grid_kwh"].sum() / 1000.0,
                    "depot_returns": int((blocks["operation_type"] == "depot_return").sum()),
                    "deadhead_km": float(blocks["deadhead_distance_km"].sum() + blocks["return_distance_km"].sum()),
                    "checks": json.dumps(checks(trips, blocks, events, duties))})
    return _log(row)


def _log(row: dict) -> dict:
    print(pd.Series(row).to_string(), flush=True)
    log = OUT / "09_results.csv"
    try:
        old = pd.read_csv(log) if log.exists() else pd.DataFrame()
    except PermissionError:
        old = pd.DataFrame()
    table = pd.concat([old, pd.DataFrame([row])], ignore_index=True)
    try:
        table.to_csv(log, index=False)
    except PermissionError:          # file open in Excel or locked by OneDrive: keep the result anyway
        alt = log.with_name(f"09_results_{time.strftime('%Y%m%d_%H%M%S')}.csv")
        table.to_csv(alt, index=False)
        print(f"{log.name} is locked (open in Excel?). Results written to {alt.name} instead.", flush=True)
    return row


def energy_bound(trips, floor):
    """
    Lower bound on the depot grid capacity for ANY schedule (stage 'energy').
    The peak can never be lower than the average load over the day:

        P >= P_base + (E_trips + E_nonrevenue,min) / (eta * 24 h)

    E_nonrevenue,min is the smallest possible deadhead and terminal standing
    energy. It is found with a network LP on all time-feasible connections
    (any terminal wait; depot visits through the pool), so it does not depend
    on the arc rules of module 06.
    """
    from energy_model import EnergyModel
    from opt_common import standing_aux_kw
    m06 = load_module("06_connection_graph.py")
    dh = dict(np.load(config.RESULTS_OPT_DIR / "06_deadheads.npz"))
    keep = config.OPT_MAX_TERMINAL_WAIT_S, config.OPT_MAX_DEPOT_GAP_S
    config.OPT_MAX_TERMINAL_WAIT_S, config.OPT_MAX_DEPOT_GAP_S = 10 * DAY_S, 0
    try:
        arcs = m06.build_arcs(trips, dh, standing_aux_kw(EnergyModel()))
    finally:
        config.OPT_MAX_TERMINAL_WAIT_S, config.OPT_MAX_DEPOT_GAP_S = keep
    arcs["e_in"], arcs["lo"] = 0.0, 0.0
    e = arcs["energy_kwh"].to_numpy(float)
    m = build_model(trips, arcs, floor, energy=False)
    m.obj.deactivate()
    m.obj_energy = pyo.Objective(expr=sum(e[k] * m.z[k] for k in range(len(arcs))))
    pyo.TransformationFactory("core.relax_integer_vars").apply_to(m)   # network LP, integral optimum
    res = solve(m)
    e_trips = trips["total_energy_kwh"].sum()
    avg_kw = config.DEPOT_BASELOAD_KW + (e_trips + res.objective) / (config.CHARGING_EFFICIENCY * 24.0)
    row = {"stage": "energy", "status": res.status, "arcs": len(arcs), "solve_s": round(res.seconds, 1),
           "solver": res.solver, "e_trips_mwh": e_trips / 1000.0, "e_nonrevenue_min_mwh": res.objective / 1000.0,
           "avg_load_bound_mw": avg_kw / 1000.0,
           "max_baseload_kw_for_grid_limit": config.GRID_LIMIT_MW * 1000.0 - (avg_kw - config.DEPOT_BASELOAD_KW)}
    return _log(row)


def main() -> None:
    global OUT
    print(f"\n{'=' * 80}\nMODULE 09: FLEET AND CHARGING OPTIMIZATION (MILP)\n{'=' * 80}", flush=True)
    trips, arcs, floor = load_data()
    args = sys.argv[1:]
    kernel = "--kernel" in args
    if "--routes" in args:                     # small verification instance, separate output folder
        routes = args[args.index("--routes") + 1].split(",")
        trips, arcs, floor = subset(trips, arcs, floor, routes)
        OUT = OUT / f"subset_{'_'.join(routes)}"
        OUT.mkdir(parents=True, exist_ok=True)
        args = [a for a in args if a not in ("--routes", ",".join(routes))]
        print(f"Verification instance: routes {routes}, {len(trips)} trips, {len(arcs)} arcs", flush=True)
    argv = [a for a in args if a != "--kernel"]
    stage = argv[0] if argv else "fleet"
    if stage in ("schedule", "fleet"):
        run(stage, trips, arcs, floor, kernel=kernel)
    elif stage == "energy":
        energy_bound(trips, floor)
    elif stage == "grid":                      # one fleet size, or a list: grid 150,175,200
        fleets = [int(x) for x in argv[1].split(",")] if len(argv) > 1 else [int(
            pd.read_csv(OUT / "09_results.csv").query("stage == 'fleet'")["fleet"].min())]
        for fleet in fleets:
            run("grid", trips, arcs, floor, fleet_fixed=fleet, kernel=kernel)
    elif stage == "limit":
        run("limit", trips, arcs, floor, kernel=kernel,
            grid_limit_mw=float(argv[1]) if len(argv) > 1 else config.GRID_LIMIT_MW)
    elif stage == "frontier":
        for p in ([float(x) for x in argv[1].split(",")] if len(argv) > 1 else config.OPT_GRID_SWEEP_MW):
            run("limit", trips, arcs, floor, grid_limit_mw=p, kernel=kernel)
    update_figures()


if __name__ == "__main__":
    main()