"""
Module 11: figures for the optimization results (modules 06-09).

Reads the result files of Kai's pipeline (results/system) and of the
optimization (results/optimization) and writes PNG figures to results/figures,
next to the figures of module 10. Every figure is skipped with a short note
if its input files do not exist yet, so the module can be run at any stage.
Modules 06, 08 and 09 call this module at the end of each run when
OPT_UPDATE_FIGURES is True, so the figures follow the latest results.

  11_01_depot_load_kai_schedules   depot load with Kai's vehicle schedules:
                                   uncontrolled, deadline heuristic, optimal LP
  11_02_depot_load_<stage>         depot load of an optimized solution (module 09)
  11_03_fleet_comparison           fleet sizes: heuristic, greedy start, MILP, lower bound
  11_04_average_depot_load         average depot load (baseload, trips, deadhead)
                                   against the 5 MW limit: why 5 MW is or is not possible
  11_05_fleet_grid_frontier        minimum fleet per grid capacity ('limit'/'frontier')
                                   and peak load per fleet size ('grid')
  11_06_soc_after_trips_<stage>    state of charge at the end of every trip
  11_07_buses_over_day_<stage>     buses on duty and in the depot over the day
  11_08_regional_trip_shortfall    trips that cannot be served from Skattora with a 25 % reserve

Figures of a verification instance get the suffix _subset_<routes>.

Usage
  python 11_optimization_figures.py                          figures for the full network
  python 11_optimization_figures.py --routes 20,26,40,420    figures for a verification instance
"""

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config  # noqa: E402

DAY_S = 86400
# Validated categorical palette (light surface): blue, orange, aqua. Text stays in ink colours.
C = {"s1": "#2a78d6", "s2": "#eb6834", "s3": "#1baf7a", "ink": "#0b0b0b", "ink2": "#52514e",
     "grid": "#e4e3df", "base": "#c9c7c0", "surface": "#fcfcfb"}
FS = config.PLOT_FONT_SIZES

plt.rcParams.update({
    "font.size": FS["tick"], "axes.titlesize": FS["axis"], "axes.labelsize": FS["axis"],
    "legend.fontsize": FS["legend"], "xtick.labelsize": FS["tick"] - 1, "ytick.labelsize": FS["tick"] - 1,
    "axes.edgecolor": C["ink2"], "axes.labelcolor": C["ink"], "xtick.color": C["ink2"], "ytick.color": C["ink2"],
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": C["grid"],
    "grid.linewidth": 0.8, "axes.axisbelow": True, "figure.facecolor": "white", "axes.facecolor": "white",
    "legend.frameon": False, "svg.fonttype": "none", "pdf.fonttype": 42,
})


# =============================================================================
# HELPERS
# =============================================================================
def read(path):
    return pd.read_csv(path) if path.exists() else None


SUFFIX = ""                                   # "_subset_<routes>" for a verification instance


def save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}{SUFFIX}.png", dpi=config.FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {name}{SUFFIX}.png")


def skip(name, why):
    print(f"  skipped {name}: {why}")


def hours(n):
    """x positions (h) for n equal intervals over 24 h."""
    return np.arange(n) * 24.0 / n


def time_axis(ax):
    ax.set_xlim(0, 24)
    ax.set_xticks(range(0, 25, 3))
    ax.set_xticklabels([f"{h:02d}:00" for h in range(0, 25, 3)])
    ax.set_xlabel("Time of day")


LABEL_BOX = dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85)


def limit_line(ax, mw=config.GRID_LIMIT_MW):
    ax.axhline(mw, color=C["ink"], lw=1.2, ls=(0, (5, 4)))
    ax.text(24.3, mw, f"Grid limit\n{mw:g} MW", color=C["ink"], va="center", ha="left",
            fontsize=FS["legend"], clip_on=False)


def baseload_band(ax, base_mw):
    ax.fill_between([0, 24], 0, base_mw, color=C["base"], alpha=0.6, lw=0, label=f"Depot baseload ({base_mw:g} MW)")


def mark_peak(ax, x, y, color):
    i = int(np.argmax(y))
    ax.plot(x[i], y[i], "o", ms=7, color=color, mec="white", mew=2, zorder=5)
    ax.annotate(f"{y[i]:.2f} MW", (x[i], y[i]), xytext=(6, 6), textcoords="offset points",
                color=C["ink"], fontsize=FS["legend"], bbox=LABEL_BOX)


def kpi(kpis, section, indicator):
    row = kpis[(kpis["section"] == section) & (kpis["indicator"] == indicator)]
    return float(row["value"].iloc[0]) if len(row) else np.nan


def stage_row(results, tag):
    """Most recent row of 09_results.csv that belongs to an output tag (fleet, grid, limit_5MW, ...)."""
    if results is None:
        return None
    stage = tag.split("_")[0]
    rows = results[results["stage"] == stage]
    if stage == "limit" and "MW" in tag:
        rows = rows[np.isclose(rows["grid_limit_mw"].astype(float), float(tag.split("_")[1].replace("MW", "")))]
    return rows.iloc[-1] if len(rows) else None


# =============================================================================
# FIGURES
# =============================================================================
def fig_load_kai(sysdir, optdir, out):
    name = "11_01_depot_load_kai_schedules"
    smart, lp = read(sysdir / "04_fleet_profile_smart.csv"), read(optdir / "08_profile_heuristic_blocks.csv")
    if smart is None or lp is None:
        return skip(name, "run modules 04 and 08 first")
    x = hours(len(smart))
    fig, ax = plt.subplots(figsize=(9, 4.6))
    baseload_band(ax, float(smart["depot_baseload_mw"].iloc[0]))
    series = [("Uncontrolled charging", smart["grid_load_mw_uncontrolled"].to_numpy(), C["s2"], "-"),
              ("Deadline heuristic (Kai)", smart["grid_load_mw_smart"].to_numpy(), C["s1"], "-"),
              ("Optimal charging (LP)", lp["grid_load_mw_lp"].to_numpy(), C["s3"], (0, (6, 2)))]
    for label, y, color, ls in series:
        ax.plot(x, y, color=color, lw=2, ls=ls, label=label)
        mark_peak(ax, x, y, color)
    limit_line(ax)
    time_axis(ax)
    ax.set_ylabel("Depot grid load (MW)")
    ax.set_ylim(0, None)
    ax.set_title("Depot load with Kai's vehicle schedules", loc="left", color=C["ink"])
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.18), ncol=2)
    save(fig, out, name)


def fig_load_stage(optdir, sysdir, out, tag, compare):
    name = f"11_02_depot_load_{tag}"
    prof = read(optdir / f"09_{tag}_profile.csv")
    if prof is None:
        return skip(name, f"no 09_{tag}_profile.csv")
    y = prof["grid_load_mw"].to_numpy()
    x = hours(len(y))
    fig, ax = plt.subplots(figsize=(9, 4.6))
    smart = read(sysdir / "04_fleet_profile_smart.csv")
    base = float(smart["depot_baseload_mw"].iloc[0]) if smart is not None else y.min()
    baseload_band(ax, base)
    if compare and smart is not None:
        ys = smart["grid_load_mw_smart"].to_numpy()
        ax.plot(hours(len(ys)), ys, color=C["s1"], lw=2, label="Deadline heuristic (Kai)")
        mark_peak(ax, hours(len(ys)), ys, C["s1"])
    ax.plot(x, y, color=C["s2"], lw=2, label=f"Optimized schedules and charging ({tag})")
    mark_peak(ax, x, y, C["s2"])
    limit_line(ax)
    time_axis(ax)
    ax.set_ylabel("Depot grid load (MW)")
    ax.set_ylim(0, max(y.max(), config.GRID_LIMIT_MW) * 1.15)
    ax.set_title(f"Depot load, optimized solution ({tag})", loc="left", color=C["ink"])
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.18), ncol=2)
    save(fig, out, name)


def fig_fleet(sysdir, optdir, out, results, full_network):
    name = "11_03_fleet_comparison"
    row = stage_row(results, "fleet")
    bars = []
    if full_network:
        kpis = read(sysdir / "05_system_kpis.csv")
        if kpis is not None:
            bars.append(("Kai's heuristic", kpi(kpis, "Fleet", "Fleet size (greedy vehicle assignment)")))
    if row is not None and pd.notna(row.get("start_objective")):
        bars.append(("Greedy start (shared depot)", float(row["start_objective"])))
    if row is not None and pd.notna(row.get("objective")):
        bars.append(("Optimized (MILP)", float(row["objective"])))
    sched = stage_row(results, "schedule")
    if sched is not None and pd.notna(sched.get("objective")):
        bars.append(("Timetable lower bound", float(sched["objective"])))
    if len(bars) < 2:
        return skip(name, "needs at least two fleet numbers (run 05, and 09 'schedule' and 'fleet')")
    fig, ax = plt.subplots(figsize=(8.5, 0.62 * len(bars) + 1.4))
    labels, vals = zip(*bars)
    ypos = np.arange(len(bars))[::-1]
    colors = [C["s2"] if lab.startswith("Optimized") else C["s1"] for lab in labels]
    ax.barh(ypos, vals, height=0.6, color=colors)
    for yp, v, lab in zip(ypos, vals, labels):
        text = f"{v:.0f} buses"
        if lab.startswith("Optimized") and pd.notna(row.get("bound")) and float(row["bound"]) > 0:
            text += f"  (lower bound {np.ceil(float(row['bound']) - 1e-6):.0f}, gap {100 * float(row['gap']):.1f} %)"
        ax.text(v + max(vals) * 0.01, yp, text, va="center", color=C["ink"], fontsize=FS["legend"])
    ax.set_yticks(ypos)
    ax.set_yticklabels(labels)
    ax.set_xlim(0, max(vals) * 1.45)
    ax.set_xlabel("Number of buses")
    ax.grid(axis="y", visible=False)
    ax.set_title("Fleet size", loc="left", color=C["ink"])
    save(fig, out, name)


def fig_average_load(sysdir, results, out):
    name = "11_04_average_depot_load"
    eta = config.CHARGING_EFFICIENCY
    kpis, smart = read(sysdir / "05_system_kpis.csv"), read(sysdir / "04_fleet_profile_smart.csv")
    rows = []
    if kpis is not None and smart is not None:
        base = float(smart["depot_baseload_mw"].iloc[0])
        trips = kpi(kpis, "Battery energy", "Revenue trips")
        nonrev = kpi(kpis, "Battery energy", "Deadhead trips") + kpi(kpis, "Battery energy", "Terminal layovers")
        rows.append(("Kai's vehicle schedules", base, trips / eta / 24000, nonrev / eta / 24000))
    erow = stage_row(results, "energy")
    if erow is not None and pd.notna(erow.get("avg_load_bound_mw")):
        trips, nonrev = float(erow["e_trips_mwh"]) / eta / 24, float(erow["e_nonrevenue_min_mwh"]) / eta / 24
        rows.append(("Least possible (any schedule)", float(erow["avg_load_bound_mw"]) - trips - nonrev, trips, nonrev))
    if not rows:
        return skip(name, "run module 05 and/or 09 'energy' first")
    fig, ax = plt.subplots(figsize=(9, 0.9 * len(rows) + 1.8))
    ypos = np.arange(len(rows))[::-1]
    parts = [("Depot baseload", C["base"]), ("Passenger trips", C["s1"]), ("Deadhead and terminal waiting", C["s2"])]
    for yp, (label, *vals) in zip(ypos, rows):
        left = 0.0
        for k, ((pname, color), v) in enumerate(zip(parts, vals)):
            ax.barh(yp, v, left=left, height=0.55, color=color, edgecolor="white", linewidth=2,
                    label=pname if yp == ypos[0] else None)
            left += v
        ax.text(left + 0.05, yp, f"{left:.2f} MW", va="center", color=C["ink"], fontsize=FS["legend"])
    ax.axvline(config.GRID_LIMIT_MW, color=C["ink"], lw=1.2, ls=(0, (5, 4)))
    ax.text(config.GRID_LIMIT_MW, ypos[0] + 0.45, f" Grid limit {config.GRID_LIMIT_MW:g} MW",
            color=C["ink"], fontsize=FS["legend"], va="bottom")
    ax.set_yticks(ypos)
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlim(0, max(config.GRID_LIMIT_MW, max(sum(r[1:]) for r in rows)) * 1.18)
    ax.set_ylim(-0.6, len(rows) - 0.1)
    ax.set_xlabel("Average depot load over the day (MW)")
    ax.grid(axis="y", visible=False)
    ax.set_title("The peak can never be lower than the daily average", loc="left", color=C["ink"])
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.3), ncol=3)
    save(fig, out, name)


def fig_frontier(results, out):
    name = "11_05_fleet_grid_frontier"
    if results is None:
        return skip(name, "no 09_results.csv")
    lim = results[results["stage"] == "limit"].drop_duplicates("grid_limit_mw", keep="last")
    grd = results[results["stage"] == "grid"].drop_duplicates("fleet_fixed", keep="last")
    panels = [p for p in ((lim, "limit"), (grd, "grid")) if len(p[0])]
    if not panels:
        return skip(name, "run 09 'limit', 'frontier' or 'grid' first")
    fig, axes = plt.subplots(1, len(panels), figsize=(6.2 * len(panels), 4.4), squeeze=False)
    for ax, (df, kind) in zip(axes[0], panels):
        ok = df[df["status"].isin(["optimal", "time_limit_feasible"])]
        if kind == "limit":
            x, y = ok["grid_limit_mw"].astype(float), ok["objective"].astype(float)
            lo = np.ceil(ok["bound"].astype(float) - 1e-6)
            ax.vlines(x, lo, y, color=C["s1"], lw=2, alpha=0.5)
            ax.plot(x, y, "o-", color=C["s1"], lw=2, ms=8, mec="white", mew=2, label="Best fleet found")
            ax.plot(x, lo, "_", color=C["s1"], ms=14, mew=2, label="Lower bound")
            bad = df.loc[~df.index.isin(ok.index), "grid_limit_mw"].astype(float)
            if len(bad):
                bottom = ax.get_ylim()[0]
                ax.plot(bad, [bottom] * len(bad), "x", color=C["ink"], ms=10, mew=2, clip_on=False,
                        label="No solution (infeasible)")
            ax.set_xlabel("Grid capacity (MW)")
            ax.set_ylabel("Minimum number of buses")
            ax.set_title("Buses needed per grid capacity", loc="left", color=C["ink"])
        else:
            x, y = ok["fleet_fixed"].astype(float), ok["peak_lp_mw"].astype(float)
            ax.plot(x, y, "o-", color=C["s2"], lw=2, ms=8, mec="white", mew=2, label="Peak, optimized")
            ax.axhline(config.GRID_LIMIT_MW, color=C["ink"], lw=1.2, ls=(0, (5, 4)))
            ax.text(1.0, config.GRID_LIMIT_MW, f"Grid limit {config.GRID_LIMIT_MW:g} MW ", color=C["ink"],
                    ha="right", va="bottom", fontsize=FS["legend"], transform=ax.get_yaxis_transform())
            ax.set_xlabel("Number of buses")
            ax.set_ylabel("Depot peak load (MW)")
            ax.set_title("Peak load per fleet size", loc="left", color=C["ink"])
        ax.legend(loc="best")
    save(fig, out, name)


def fig_soc(optdir, out, tag):
    name = f"11_06_soc_after_trips_{tag}"
    blocks = read(optdir / f"09_{tag}_blocks.csv")
    if blocks is None:
        return skip(name, f"no 09_{tag}_blocks.csv")
    soc = 100 * blocks["soc_end"].to_numpy()
    relaxed = int((blocks["soc_floor"] < config.MIN_SOC_LIMIT - 1e-6).sum())
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.hist(soc, bins=np.arange(0, 102.5, 2.5), color=C["s1"], edgecolor="white", linewidth=1.5)
    ax.axvline(100 * config.MIN_SOC_LIMIT, color=C["ink"], lw=1.2, ls=(0, (5, 4)))
    ax.text(100 * config.MIN_SOC_LIMIT - 1, ax.get_ylim()[1] * 0.92,
            f"Reserve {100 * config.MIN_SOC_LIMIT:.0f} %", color=C["ink"], fontsize=FS["legend"], ha="right")
    ax.set_xlabel("State of charge at the end of the trip (%)")
    ax.set_ylabel("Number of trips")
    ax.set_xlim(0, 100)
    note = f"{len(soc)} trips; {relaxed} regional trips with a lowered reserve" if relaxed else f"{len(soc)} trips"
    ax.set_title(f"State of charge after each trip ({tag})", loc="left", color=C["ink"])
    ax.text(0, -0.28, note, transform=ax.transAxes, color=C["ink2"], fontsize=FS["legend"])
    save(fig, out, name)


def fig_buses(optdir, out, tag, results):
    name = f"11_07_buses_over_day_{tag}"
    duties, row = read(optdir / f"09_{tag}_duties.csv"), stage_row(results, tag)
    if duties is None or row is None or pd.isna(row.get("fleet")):
        return skip(name, f"no 09_{tag}_duties.csv or result row")
    fleet = int(row["fleet"])
    t = np.arange(0, DAY_S, 300)
    on_duty = np.zeros(len(t))
    for dep, arr in zip(duties["dep_s"], duties["arr_s"]):
        for shift in (-DAY_S, 0, DAY_S):                      # duties that run past midnight
            on_duty += (t >= dep + shift) & (t < arr + shift)
    x = t / 3600.0
    fig, ax = plt.subplots(figsize=(9, 4.4))
    ax.fill_between(x, 0, on_duty, color=C["s1"], lw=0, label="On duty (trips and deadheads)")
    ax.fill_between(x, on_duty, fleet, color=C["base"], lw=0, label="In the depot (charging or ready)")
    ax.axhline(fleet, color=C["ink"], lw=1.2)
    ax.text(0.3, fleet, f"Fleet: {fleet} buses", color=C["ink"], va="bottom", fontsize=FS["legend"], bbox=LABEL_BOX)
    time_axis(ax)
    ax.set_ylim(0, fleet * 1.12)
    ax.set_ylabel("Number of buses")
    ax.set_title(f"Where the buses are over the day ({tag})", loc="left", color=C["ink"])
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.18), ncol=2)
    save(fig, out, name)


def fig_regional(optdir, out):
    name = "11_08_regional_trip_shortfall"
    inf = read(optdir / "06_standalone_infeasible.csv")
    if inf is None or inf.empty:
        return skip(name, "no trips without enough energy (06_standalone_infeasible.csv empty or missing)")
    by_route = inf.groupby(inf["route_short_name"].astype(str)).agg(
        trips=("trip_id", "size"), worst=("shortfall_kwh", "max")).sort_values("worst")
    fig, ax = plt.subplots(figsize=(8.5, 0.45 * len(by_route) + 1.6))
    ypos = np.arange(len(by_route))
    ax.barh(ypos, by_route["worst"], height=0.6, color=C["s1"])
    for yp, (route, r) in zip(ypos, by_route.iterrows()):
        ax.text(r["worst"] + by_route["worst"].max() * 0.01, yp,
                f"{r['worst']:.0f} kWh ({int(r['trips'])} trip{'s' if r['trips'] > 1 else ''})",
                va="center", color=C["ink"], fontsize=FS["legend"])
    ax.set_yticks(ypos)
    ax.set_yticklabels([f"Route {r}" for r in by_route.index])
    ax.set_xlim(0, by_route["worst"].max() * 1.4)
    ax.set_xlabel("Energy missing for the worst trip on the route (kWh)")
    ax.grid(axis="y", visible=False)
    ax.set_title(f"Trips a full bus cannot serve from Skattøra with a {100 * config.MIN_SOC_LIMIT:.0f} % reserve",
                 loc="left", color=C["ink"])
    save(fig, out, name)


# =============================================================================
# MAIN
# =============================================================================
def main() -> None:
    global SUFFIX
    print(f"\n{'=' * 80}\nMODULE 11: OPTIMIZATION FIGURES\n{'=' * 80}")
    sysdir, optdir = config.RESULTS_SYSTEM_DIR, config.RESULTS_OPT_DIR
    out = config.RESULTS_FIGS_DIR
    full = "--routes" not in sys.argv
    if not full:
        routes = sys.argv[sys.argv.index("--routes") + 1].split(",")
        optdir = optdir / f"subset_{'_'.join(routes)}"
        SUFFIX = f"_subset_{'_'.join(routes)}"
    results = read(optdir / "09_results.csv")
    tags = sorted(p.name[3:-len("_profile.csv")] for p in optdir.glob("09_*_profile.csv"))

    if full:
        fig_load_kai(sysdir, optdir, out)
    for tag in tags:
        fig_load_stage(optdir, sysdir, out, tag, compare=full)
    fig_fleet(sysdir, optdir, out, results, full)
    if full:
        fig_average_load(sysdir, results, out)
    fig_frontier(results, out)
    for tag in tags:
        fig_soc(optdir, out, tag)
        fig_buses(optdir, out, tag, results)
    if full:
        fig_regional(optdir, out)
    print(f"Figures in {out}")


if __name__ == "__main__":
    main()
