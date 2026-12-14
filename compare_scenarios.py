"""
Figures that compare the scenarios run by run_scenarios.py.

    python compare_scenarios.py

Reads   results/scenarios/<scenario>/...
Writes  results/scenarios/comparison/
          fig_energy_bound.png                    energy bound per scenario (lowest possible depot peak)
          load_profiles/load_<n>_<scenario>.png   depot load over 24 h for the MILP solution,
                                                  one bar per 15-min interval, one file per scenario

The folder can also be given on the command line:  python compare_scenarios.py <path to scenarios> [output folder]
"""

import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE_DIR))
try:
    import config  # noqa: E402
    ROOT = Path(config.RESULTS_DIR) / "scenarios"
    OPT = Path(config.RESULTS_OPT_DIR).name
    LIMIT_MW = config.GRID_LIMIT_MW
except ImportError:
    ROOT, OPT, LIMIT_MW = Path("."), "optimization", 5.0
if len(sys.argv) > 1:
    ROOT = Path(sys.argv[1])
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "comparison"

BAR_MINUTES = 15          # length of one bar in the load profiles [min]

# Scenarios in the order they are shown: folder name -> (number, short label for bar charts, title for load profiles)
SCENARIOS = {
    "reference":    (1, "Reference",            "Reference"),
    "baseload_300": (2, "Baseload\n300 kW",     "Baseload 300 kW"),
    "diesel":       (3, "Diesel\nheating",      "Diesel heating on"),
    "regional":     (4, "Regional\non diesel",  "No regional routes"),
    "regional_300": (5, "Regional\n+ 300 kW",   "No regional routes, baseload 300 kW"),
}

C_BASE, C_TRIPS, C_NONREV, C_MILP, C_LIM, C_BOUND = "#9AA5B1", "#2E6DA4", "#8FB8DE", "#1FA67A", "#C8553D", "#2E6DA4"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#5B6B80", "xtick.color": "#5B6B80", "ytick.color": "#5B6B80",
                     "savefig.dpi": 300, "savefig.bbox": "tight"})


# ----------------------------------------------------------------------------- helpers
def save(fig, name):
    """Save a figure. OneDrive can block overwriting a file (e.g. while it syncs or is open in a viewer);
    then the old file is removed first, and if that also fails the figure gets a new name."""
    path = OUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(3):
        try:
            fig.savefig(path)
            plt.close(fig)
            return
        except OSError:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
            time.sleep(1)
    path = path.with_name(f"{path.stem}_{time.strftime('%H%M%S')}{path.suffix}")
    fig.savefig(path)
    plt.close(fig)
    print(f"  could not overwrite {name}; saved as {path.name}")


def read(path):
    return pd.read_csv(path) if path.exists() else None


def last(df, **cond):
    """Last row of the 09 results log that matches all conditions."""
    if df is None:
        return None
    sel = df
    for col, val in cond.items():
        sel = sel[np.isclose(sel[col], val)] if isinstance(val, float) else sel[sel[col] == val]
    return sel.iloc[-1] if len(sel) else None


def to_interval(y, minutes):
    """Average a 24-h profile to intervals of the given length. Returns (values, interval length)."""
    y = np.asarray(y, float)
    dt = 24 * 60 / len(y)
    k = minutes / dt
    if k > 1 and k.is_integer():
        k = int(k)
        return y[: len(y) // k * k].reshape(-1, k).mean(axis=1), float(minutes)
    return y, dt


# ----------------------------------------------------------------------------- data
def collect(name):
    d = ROOT / name / OPT
    r09 = read(d / "09_results.csv")
    row = {"scenario": name, "energy_bound_mw": np.nan}

    e = last(r09, stage="energy")
    if e is not None:
        row["energy_bound_mw"] = e["avg_load_bound_mw"]
        # split of the bound: base load + charging for revenue trips + charging for the minimum non-revenue energy
        chg = LIMIT_MW - e["max_baseload_kw_for_grid_limit"] / 1000.0      # average charging power [MW]
        e_tr, e_nr = e["e_trips_mwh"], e["e_nonrevenue_min_mwh"]
        row["bound_baseload_mw"] = row["energy_bound_mw"] - chg
        row["bound_trips_mw"] = chg * e_tr / (e_tr + e_nr)
        row["bound_nonrevenue_mw"] = chg * e_nr / (e_tr + e_nr)

    # MILP load profile: the 5 MW run if it has a solution, otherwise the run without grid limit
    row["profile"], row["profile_run"], row["fleet"], row["status"] = None, "", np.nan, "not run"
    lim = last(r09, stage="limit", grid_limit_mw=float(LIMIT_MW))
    fl = last(r09, stage="fleet")
    ok = ("optimal", "time_limit_feasible")
    if lim is not None:
        row["status"] = lim["status"]
        row["solver"] = str(lim.get("solver", ""))
    p = read(d / f"09_limit_{LIMIT_MW:g}MW_profile.csv")
    if lim is not None and lim["status"] in ok and p is not None:
        row["profile"], row["profile_run"], row["fleet"] = p["grid_load_mw"].to_numpy(), f"{LIMIT_MW:g} MW limit", lim["fleet"]
    else:
        p = read(d / "09_fleet_profile.csv")
        if fl is not None and fl["status"] in ok and p is not None:
            row["profile"], row["profile_run"], row["fleet"] = p["grid_load_mw"].to_numpy(), "no grid limit", fl["fleet"]
    return row


# ----------------------------------------------------------------------------- figures
def fig_energy_bound(df):
    """Energy bound per scenario: the lowest average depot load any schedule can have."""
    x = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    parts = [("bound_baseload_mw", C_BASE, "Depot base load"),
             ("bound_trips_mw", C_TRIPS, "Charging for revenue trips"),
             ("bound_nonrevenue_mw", C_NONREV, "Charging for minimum deadhead and standing")]
    bottom = np.zeros(len(df))
    for col, c, lab in parts:
        v = np.nan_to_num(df[col].to_numpy(float)) if col in df else np.zeros(len(df))
        ax.bar(x, v, 0.55, bottom=bottom, color=c, label=lab)
        bottom += v
    tot = df["energy_bound_mw"].to_numpy(float)
    for xi, v in zip(x, tot):
        if np.isfinite(v):
            ax.text(xi, v + 0.08, f"{v:.2f} MW", ha="center", va="bottom", fontsize=8, fontweight="bold",
                    color=C_LIM if v > LIMIT_MW else "#1B1F24")
    ax.axhline(LIMIT_MW, color=C_LIM, ls="--", lw=1.2, label=f"{LIMIT_MW:g} MW grid limit")
    ax.set_xticks(x, [SCENARIOS[n][1] for n in df["scenario"]])
    ax.set_ylabel("Average depot load [MW]")
    ax.set_ylim(0, max(LIMIT_MW, np.nanmax(tot)) * 1.3)
    ax.legend(frameon=False, fontsize=7, ncol=2, loc="upper right")
    ax.set_title("Energy bound per scenario (lowest possible depot peak)", loc="left", fontsize=10)
    save(fig, "fig_energy_bound.png")


def fig_load_profiles(rows):
    """One bar chart per scenario: depot load of the MILP solution in every 15-min interval."""
    for r in rows:
        num, _, title = SCENARIOS[r["scenario"]]
        if r["profile"] is None:
            why = ("proven infeasible at 5 MW" if r.get("solver") == "LP relaxation"
                   else "no solution found by the MILP (reduced model)")
            print(f"  scenario {num} ({title}): no load profile, {why}")
            continue
        y, dt = to_interval(r["profile"], BAR_MINUTES)
        t = np.arange(len(y)) * dt / 60.0
        fig, ax = plt.subplots(figsize=(7.5, 3.2))
        cols = np.where(y > LIMIT_MW + 1e-6, C_LIM, C_MILP)            # intervals above the limit in red
        ax.bar(t + 0.1 * dt / 60.0, y, width=0.8 * dt / 60.0, align="edge", color=cols, lw=0)
        ax.axhline(LIMIT_MW, color=C_LIM, ls="--", lw=1.1, label=f"{LIMIT_MW:g} MW grid limit")
        if np.isfinite(r["energy_bound_mw"]):
            ax.axhline(r["energy_bound_mw"], color=C_BOUND, ls=":", lw=1.2,
                       label=f"Energy bound ({r['energy_bound_mw']:.2f} MW)")
        above = (y > LIMIT_MW + 1e-6).sum() * dt / 60.0
        ax.text(0.01, 0.97, f"{r['fleet']:.0f} buses   |   peak {np.nanmax(y):.2f} MW   |   "
                f"{above:.2f} h above {LIMIT_MW:g} MW   |   {np.nansum(y) * dt / 60.0:.1f} MWh per day",
                transform=ax.transAxes, ha="left", va="top", fontsize=8)
        ax.set_xticks(range(0, 25, 3)); ax.set_xlim(0, 24)
        ax.set_ylim(0, max(np.nanmax(y), LIMIT_MW) * 1.2)
        ax.set_xlabel(f"Hour of day ({dt:g}-min average values)")
        ax.set_ylabel("Depot grid load [MW]")
        ax.set_title(f"Scenario {num}: {title} (MILP, {r['profile_run']})", loc="left", fontsize=10)
        ax.legend(frameon=False, fontsize=7, loc="upper right")
        save(fig, f"load_profiles/load_{num}_{r['scenario']}.png")


# ----------------------------------------------------------------------------- main
def main():
    names = [n for n in SCENARIOS if (ROOT / n).is_dir()]
    if not names:
        sys.exit(f"No scenario folders found in {ROOT}. Run run_scenarios.py first.")
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [collect(n) for n in names]
    df = pd.DataFrame([{k: v for k, v in r.items() if k != "profile"} for r in rows])
    fig_energy_bound(df)
    fig_load_profiles(rows)
    print(f"\nFigures written to {OUT}")


if __name__ == "__main__":
    main()