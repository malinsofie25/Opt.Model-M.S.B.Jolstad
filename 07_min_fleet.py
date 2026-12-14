"""
Module 07: schedule-only minimum fleet (lower bound).

Ignoring the battery, the minimum number of buses that can serve all trips
equals n - |M*|, where M* is a maximum matching in the bipartite graph of
compatible trip pairs (Ye and Shmoys 2023). Two trips i -> j are compatible
if a bus can reach the start of j after finishing i, using the same deadhead
times as module 03 (a detour via the depot is never faster than the direct
deadhead, so it adds no extra pairs).

The result is a lower bound for every battery-constrained fleet: the
battery only adds constraints. It is computed twice:
  (1) on all compatible pairs, and
  (2) on the reduced arc set of module 06,
so that the effect of the arc reduction on the fleet dimension is visible.

Inputs   config.RESULTS_OPT_DIR  06_trips.csv, 06_arcs.csv, 06_deadheads.npz
Outputs  config.RESULTS_OPT_DIR  07_min_fleet.csv
"""

import networkx as nx
import numpy as np
import pandas as pd

import config


def min_fleet(n: int, i: np.ndarray, j: np.ndarray) -> int:
    """Minimum path cover of a DAG with n nodes and edges i -> j: n - maximum matching."""
    graph = nx.Graph()
    graph.add_nodes_from(range(2 * n))
    graph.add_edges_from(zip(i.tolist(), (j + n).tolist()))
    matching = nx.bipartite.hopcroft_karp_matching(graph, top_nodes=range(n))
    return int(n - len(matching) // 2)


def main() -> None:
    print(f"\n{'=' * 80}\nMODULE 07: SCHEDULE-ONLY MINIMUM FLEET\n{'=' * 80}")
    trips = pd.read_csv(config.RESULTS_OPT_DIR / "06_trips.csv")
    arcs = pd.read_csv(config.RESULTS_OPT_DIR / "06_arcs.csv")
    dh = np.load(config.RESULTS_OPT_DIR / "06_deadheads.npz")
    n = len(trips)
    start = trips["start_time_sec"].to_numpy(float)
    end = trips["end_time_sec"].to_numpy(float)

    ok = start[None, :] - end[:, None] - config.MIN_LAYOVER_TIME_S - dh["t_ij"] >= 0
    np.fill_diagonal(ok, False)
    i_all, j_all = np.nonzero(ok)
    n_all = min_fleet(n, i_all, j_all)

    inner = arcs[arcs["kind"].isin(["direct", "depot"])]
    n_red = min_fleet(n, inner["i"].to_numpy(int), inner["j"].to_numpy(int))
    n_direct = min_fleet(n, *[arcs.loc[arcs["kind"] == "direct", c].to_numpy(int) for c in ("i", "j")])

    res = pd.DataFrame([
        ("all compatible pairs", len(i_all), n_all),
        ("reduced arc set (module 06)", len(inner), n_red),
        ("direct arcs only", int((arcs["kind"] == "direct").sum()), n_direct),
    ], columns=["arc_set", "n_arcs", "min_fleet"])
    res.to_csv(config.RESULTS_OPT_DIR / "07_min_fleet.csv", index=False)
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
