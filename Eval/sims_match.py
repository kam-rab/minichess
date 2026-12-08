"""
Match between search sizes: the same model (or different ones) playing at different simulation counts.

Players are '<model spec>@<sims>', with model specs as in Eval/round_robin.py, e.g. avg16_12500@20000 avg16_12500@256.
Every pair of players plays every eval position twice (each side once), with no noise and the most-visited move,
like the round robin. The round robin plays each agent at its default search size; this script sets it per player.

Each game is appended to Eval/tournaments/<name>.csv as it finishes (same columns as the round robin), so a run that is
stopped (e.g. by a Slurm time limit) keeps its games, and running the same command again only plays the missing ones.

Usage (from the repo root):
    python -m Eval.sims_match --players avg16_12500@20000 avg16_12500@256
    python -m Eval.sims_match --players avg16_12500@20000 avg16_12500@2000 avg16_12500@256 --workers 24 --name sims
    python -m Eval.sims_match --players avg16_12500@20000 avg16_12500@256 --report      # print from the CSV only
    python -m Eval.sims_match --players avg16_12500@64 avg16_12500@256 avg16_12500@1000 avg16_12500@4000 \
        avg16_12500@20000 --name sims --report --plot
        # also saves Eval/tournaments/plots/<name>.png: Elo against sims (Bradley-Terry over all pairs) and the crosstable
"""

import os
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")    # one thread per worker process
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import csv
import importlib
import time
from itertools import combinations

import numpy as np

from Eval.eval_suite import default_positions, subset_positions
from Eval.opening_book import load_book, opening_state
from Eval.round_robin import RESULTS_DIR, long_name, ratings, resolve, tally
from Model.util import terminal_value

WORKERS = 7
FIELDS = ["a", "b", "position", "a_white", "result", "plies"]

_agents = {}


def _agent(module, name, path, sims):
    key = (module, name, path, sims)        # one agent (and search tree) per player, even when two share weights
    if key not in _agents:
        cls = getattr(importlib.import_module(module), name)
        if path is None:
            agent = cls()
        else:
            agent = cls(load_checkpoint=False)
            agent.model.load(path)
        _agents[key] = agent
    return _agents[key]


def _play(args):
    """One game. Returns (task id, result from player a's view, plies)."""
    task_id, a, b, moves, a_white = args
    players = {}
    for color, (module, name, path, sims) in ((0 if a_white else 1, a), (1 if a_white else 0, b)):
        players[color] = (_agent(module, name, path, sims), sims)
    for agent, _ in players.values():
        if hasattr(agent, "mcts"):
            agent.mcts.reset()
    state = opening_state(moves)
    plies = 0
    while True:
        agent, sims = players[state.turn]
        move = agent.get_move(state, num_simulations=sims) if hasattr(agent, "mcts") else agent.get_move(state)
        term = state.play_move(move)
        plies += 1
        if term is not None:
            result = terminal_value(term)          # +1 White wins
            return task_id, (result if a_white else -result), plies


def parse_player(spec, agent):
    """'avg16_12500@20000' -> (label, (module, class name, weights path or None, sims))."""
    model, _, sims = spec.rpartition("@")
    if not model:
        model, sims = spec, None
    label, cls, path = resolve(model, agent)
    sims = int(sims) if sims else None
    return f"{label}@{sims}" if sims else label, (cls.__module__, cls.__name__, str(path) if path else None, sims)


def load_games(csv_path):
    if not csv_path.exists():
        return []
    with open(csv_path, newline="") as f:
        return [{**r, "result": int(r["result"])} for r in csv.DictReader(f)]


def summary(games, labels):
    for a, b in combinations(labels, 2):
        res = [g["result"] if g["a"] == a else -g["result"] for g in games if {g["a"], g["b"]} == {a, b}]
        if not res:
            continue
        w, d, l = res.count(1), res.count(0), res.count(-1)
        s = (w + 0.5 * d) / len(res)
        se = np.std([(r + 1) / 2 for r in res]) / np.sqrt(len(res))
        elo = 400 * np.log10(s / (1 - s)) if 0 < s < 1 else float("inf") * np.sign(s - 0.5)
        print(f"  {a} vs {b}: +{w} ={d} -{l}   score {s:.3f} +- {se:.3f}   ({elo:+.0f} Elo, {len(res)} games)")


def plot(name, labels, games, agent):
    """Save Eval/tournaments/plots/<name>.png: Elo against sims (+- 1 SE, the 256-sim player or the first at 0)
    and the crosstable. Players without games are left out."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    points, n = tally(games, labels)
    keep = [i for i in range(len(labels)) if n[i].sum() > 0]
    if len(keep) < 2:
        print("not enough games to plot")
        return
    labels = [labels[i] for i in keep]
    points, n = points[np.ix_(keep, keep)], n[np.ix_(keep, keep)]
    sims = [int(l.rpartition("@")[2]) if "@" in l else None for l in labels]
    anchor = sims.index(256) if 256 in sims else 0
    order = [anchor] + [i for i in range(len(labels)) if i != anchor]      # ratings() fixes its first model at 0
    elo_o, se_o = ratings(points[np.ix_(order, order)], n[np.ix_(order, order)])
    elo, se = np.zeros(len(labels)), np.zeros(len(labels))
    elo[order], se[order] = elo_o, se_o
    base = long_name(labels[anchor].rpartition("@")[0] or labels[anchor], agent)

    fig, (ax, ax_map) = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={"width_ratios": [1.2, 1]})
    pts = sorted((s, i) for i, s in enumerate(sims) if s is not None)
    xs, idx = [s for s, _ in pts], [i for _, i in pts]
    ax.errorbar(xs, elo[idx], yerr=se[idx], fmt="o-", color="#257de0", capsize=3, lw=2, ms=8)
    for s, i in pts:
        ax.annotate(f"{elo[i]:+.0f}", (s, elo[i] + se[i]), textcoords="offset points", xytext=(0, 4), ha="center",
                    fontsize=8)
    if len(xs) >= 2:                                   # Elo per doubling: least-squares slope against log2(sims)
        slope = np.polyfit(np.log2(xs), elo[idx], 1)[0]
        ax.text(0.03, 0.95, f"about {slope:+.0f} Elo per doubling of sims (fit over all points)",
                transform=ax.transAxes, fontsize=9, va="top")
    ax.set_xscale("log", base=2)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{s // 1000}k" if s >= 1000 and s % 1000 == 0 else str(s) for s in xs])
    ax.axhline(0, color="black", lw=0.6, alpha=0.4)
    ax.set_xlabel("simulations per move (log scale)")
    ax.set_ylabel(f"Elo (vs {sims[anchor]} sims)")
    ax.set_title(f"{base}: strength against search size (Bradley-Terry, +- 1 SE)", fontsize=10)
    ax.grid(alpha=0.3)

    names = [f"{s} sims" if s is not None else labels[i] for i, s in enumerate(sims)]
    o = sorted(range(len(labels)), key=lambda i: (sims[i] is None, sims[i] or 0))
    score = np.full((len(o), len(o)), np.nan)
    for a, i in enumerate(o):
        for b, j in enumerate(o):
            if i != j and n[i, j]:
                score[a, b] = points[i, j] / n[i, j]
    cmap = matplotlib.colormaps["RdYlGn"].copy()
    cmap.set_bad("#f0f0f0")
    ax_map.imshow(np.ma.masked_invalid(score), cmap=cmap, vmin=0.15, vmax=0.85)
    for a, i in enumerate(o):
        for b, j in enumerate(o):
            if i != j and n[i, j]:
                ax_map.text(b, a, f"{score[a, b]:.2f}\n{int(n[i, j])}", ha="center", va="center", fontsize=8)
    ax_map.set_xticks(range(len(o)))
    ax_map.set_yticks(range(len(o)))
    ax_map.set_xticklabels([names[i] for i in o], rotation=45, ha="right", fontsize=8)
    ax_map.set_yticklabels([names[i] for i in o], fontsize=8)
    ax_map.set_title("Score of row against column (games below)", fontsize=10)
    fig.suptitle(f"Search scaling: {name}  ({int(n.sum() / 2)} games)", fontsize=12)
    fig.tight_layout()
    out = RESULTS_DIR / "plots" / f"{name}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print("saved", out)


def main():
    parser = argparse.ArgumentParser(description="Match between search sizes on the eval positions.")
    parser.add_argument("--players", nargs="+", required=True, help="'<model spec>@<sims>', e.g. avg16_12500@20000")
    parser.add_argument("--agent", default="leela", help="agent for models given without a prefix")
    parser.add_argument("--name", default="sims", help="results in Eval/tournaments/<name>.csv")
    parser.add_argument("--positions", type=int, default=None, help="use a same-mix subset of this many positions")
    parser.add_argument("--workers", type=int, default=WORKERS)
    parser.add_argument("--report", action="store_true", help="only print from the CSV, play nothing")
    parser.add_argument("--plot", action="store_true", help="also save Eval/tournaments/plots/<name>.png")
    args = parser.parse_args()

    players = dict(parse_player(s, args.agent) for s in args.players)
    labels = list(players)
    csv_path = RESULTS_DIR / f"{args.name}.csv"
    games = load_games(csv_path)

    if not args.report:
        from multiprocessing import Pool
        book = load_book(default_positions(importlib.import_module(f"Agents.AIs.{args.agent}").Agent))
        positions, indices = book["openings"], subset_positions(book, args.positions)
        done = set()            # a game is (players, position, which player is White), whichever player is listed first
        for g in games:
            white = g["a"] if int(g["a_white"]) else g["b"]
            done.add((frozenset((g["a"], g["b"])), int(g["position"]), white))
        tasks = [(a, b, i, a_white) for a, b in combinations(labels, 2) for i in indices for a_white in (1, 0)
                 if (frozenset((a, b)), i, a if a_white else b) not in done]
        print(f"{len(tasks)} games to play ({len(games)} already in {csv_path.name})", flush=True)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        new = not csv_path.exists()
        start = time.time()
        with open(csv_path, "a", newline="") as f, Pool(args.workers) as pool:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            if new:
                writer.writeheader()
            work = [(k, players[a], players[b], positions[i]["moves"], bool(w)) for k, (a, b, i, w) in enumerate(tasks)]
            for n, (k, result, plies) in enumerate(pool.imap_unordered(_play, work), 1):
                a, b, i, w = tasks[k]
                row = {"a": a, "b": b, "position": i, "a_white": w, "result": result, "plies": plies}
                writer.writerow(row)
                f.flush()                          # keep every finished game if the job is stopped
                games.append(row)
                if n % 10 == 0 or n == len(tasks):
                    print(f"  {n}/{len(tasks)} games ({time.time() - start:.0f}s)", flush=True)
    summary(games, labels)
    if args.plot:
        plot(args.name, labels, games, args.agent)


if __name__ == "__main__":
    main()
