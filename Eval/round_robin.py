"""
Round robin between any set of agents / checkpoints, on the fixed eval positions (Eval/eval_positions/).

Every pair plays every position twice (each side once), with the same games as the eval suite (Eval/eval_suite.py:
no noise, most-visited move, the agents' own sim counts). Games are deterministic, so a pair never needs replaying:
pairs already in the CSV are skipped and only new pairs are played. Adding a model to a finished tournament plays
just its games.

Models (--models), each one of:
    greedy, random              agents without weights
    gen_8000  or  8000          a training checkpoint:   Training/Checkpoints/<agent>/gen_8000.npz
    avg16_8000                  an averaged checkpoint:  Training/Checkpoints/<agent>_avg/avg16_8000.npz
    release                     the agent's RELEASE_WEIGHTS
    path/to/weights.npz         any weights file
    l2:gen_500                  prefix with another agent (a module in Agents/AIs) to mix agents; default --agent

Results: one row per game in Eval/tournaments/<name>.csv. After playing, prints the crosstable (row's score against
column) and ratings: a Bradley-Terry fit on all games between the listed models (draws as half a point), in Elo,
with the first listed model at 0, +- one standard error relative to it. The table uses short names: avg16_10500 -> a10500,
avgK_N -> aK_N, gen_8000 -> g8000. With --plot it also saves Eval/tournaments/plots/<name>.png: Elo against gen (+- 1 SE)
and the crosstable as a heatmap (score and games per pair; unplayed pairs blank).

Usage (from the repo root):
    python -m Eval.round_robin --models avg16_6500 avg16_7000 avg16_7500 avg16_8000
    python -m Eval.round_robin --name avgs --models avg16_6500 avg16_8000 gen_8000 greedy --positions 50
    python -m Eval.round_robin --name avgs --models avg16_6500 avg16_8000 gen_8000 greedy --report   # no new games
    python -m Eval.round_robin --name avgs --models avg16_6500 avg16_8000 gen_8000 greedy --report --plot
"""

import os
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")    # one thread per worker process
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import csv
import importlib
import re
import time
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from Eval.eval_suite import default_positions, play_matchup, subset_positions
from Eval.opening_book import load_book

RESULTS_DIR = Path(__file__).resolve().parent / "tournaments"
FIELDS = ["a", "b", "position", "a_white", "result", "plies"]     # result: +1 / 0 / -1 from a's view
WORKERS = 7
ELO = 400 / np.log(10)          # Bradley-Terry rating units -> Elo
PRIOR_SD = 5.0                  # weak prior on ratings (BT units, ~870 Elo) so a 100% score doesn't diverge
NO_WEIGHTS = {"greedy": "Agents.greedy_material", "random": "Agents.rand"}


def resolve(spec, default_agent):
    """'[agent:]name[@sims]' -> (label, agent class, weights path or None). '@sims' only names games played by
    Eval/sims_match.py at that search size; the round robin itself plays every agent at its default sims."""
    if "@" in spec:
        model, _, sims = spec.rpartition("@")
        label, cls, path = resolve(model, default_agent)
        return f"{label}@{sims}", cls, path
    if spec in NO_WEIGHTS:
        return spec, importlib.import_module(NO_WEIGHTS[spec]).Agent, None
    agent, _, name = spec.rpartition(":")
    agent = agent or default_agent
    cls = importlib.import_module(f"Agents.AIs.{agent}").Agent
    name = f"gen_{name}" if name.isdigit() else name
    label = name if agent == default_agent else f"{agent}:{name}"
    if name.endswith(".npz"):
        path = Path(name)
    elif name == "release":
        path = cls.RELEASE_WEIGHTS
    else:
        ckpt_dir = cls.CHECKPOINT_DIR
        path = next((p for p in (ckpt_dir / f"{name}.npz", ckpt_dir.parent / f"{ckpt_dir.name}_avg" / f"{name}.npz")
                     if p.exists()), ckpt_dir / f"{name}.npz")
    if not path.exists():
        raise FileNotFoundError(f"{spec}: no weights at {path}")
    return label, cls, path


def play_pair(pool, a, b, positions, indices):
    """All games between models a and b (label, class, path). Returns rows with the result from a's view."""
    flip = a[2] is None                   # play_matchup needs the first model to have weights
    first, second = (b, a) if flip else (a, b)
    rows = play_matchup(pool, first[1], first[2], second[1], second[2], positions, indices)
    return [{"a": a[0], "b": b[0], "position": r["position"],
             "a_white": int(r["model_white"]) ^ int(flip), "result": -r["result"] if flip else r["result"],
             "plies": r["plies"]} for r in rows]


def load_games(csv_path):
    if not csv_path.exists():
        return []
    with open(csv_path, newline="") as f:
        return list(csv.DictReader(f))


def append_games(csv_path, rows):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    new = not csv_path.exists()
    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            writer.writeheader()
        writer.writerows(rows)


def tally(games, labels):
    """points[i][j], n[i][j]: i's points and games against j, over games between the listed labels."""
    idx = {l: i for i, l in enumerate(labels)}
    points, n = np.zeros((len(labels),) * 2), np.zeros((len(labels),) * 2)
    for g in games:
        if g["a"] in idx and g["b"] in idx:
            i, j, s = idx[g["a"]], idx[g["b"]], (int(g["result"]) + 1) / 2
            points[i, j] += s
            points[j, i] += 1 - s
            n[i, j] += 1
            n[j, i] += 1
    return points, n


def ratings(points, n):
    """Bradley-Terry ratings in Elo (model 0 fixed at 0) and their standard errors, by Newton's method."""
    k = len(points)
    r = np.zeros(k)
    for _ in range(100):
        p = 1 / (1 + np.exp(-(r[:, None] - r[None, :])))          # p[i, j]: expected score of i against j
        grad = (points - n * p).sum(axis=1) - r / PRIOR_SD ** 2
        w = n * p * (1 - p)
        hess = w - np.diag(w.sum(axis=1)) - np.eye(k) / PRIOR_SD ** 2
        step = np.linalg.solve(hess[1:, 1:], grad[1:])           # model 0 stays at 0
        r[1:] -= step
        if np.abs(step).max() < 1e-9:
            break
    se = np.sqrt(np.clip(np.diag(np.linalg.inv(-hess[1:, 1:])), 0, None))
    return r * ELO, np.concatenate([[0.0], se * ELO])


LABEL_RE = re.compile(r"(?:(?P<agent>\w+):)?(?:avg(?P<k>\d+)|(?P<gen>gen))_(?P<n>\d+)")


def _sims_tag(label):
    """'avg16_12500@20000' -> ('avg16_12500', '@20k'); labels without @ -> (label, '')."""
    if "@" not in label:
        return label, ""
    base, _, sims = label.rpartition("@")
    n = int(sims)
    return base, "@" + (f"{n // 1000}k" if n >= 1000 and n % 1000 == 0 else str(n))


def short(label):
    """Short name for tables: avg16_10500 -> a10500, avg8_9000 -> a8_9000, gen_8000 -> g8000, l2:gen_500 -> l2:g500,
    avg16_12500@20000 -> a12500@20k."""
    label, tag = _sims_tag(label)
    if tag:
        return short(label) + tag
    m = LABEL_RE.fullmatch(label)
    if not m:
        return label[:-len(":release")] if label.endswith(":release") else label    # l2:release -> l2
    name = f"g{m['n']}" if m["gen"] else (f"a{m['n']}" if m["k"] == "16" else f"a{m['k']}_{m['n']}")
    return f"{m['agent']}:{name}" if m["agent"] else name


def gen_of(label):
    """The training gen a model comes from (an average's last gen), or None (greedy, random, a path, release)."""
    m = LABEL_RE.fullmatch(label)
    return int(m["n"]) if m else None


def long_name(label, agent):
    """Name for mixed-agent plots: gen_8000 -> leela_8000, avg16_8000 -> leela_8000_avg (avg8 -> _avg8), l2:release -> l2,
    avg16_12500@20000 -> leela_12500_avg (20k sims)."""
    if "@" in label:
        base, _, sims = label.rpartition("@")
        n = int(sims)
        return f"{long_name(base, agent)} ({n // 1000 if n % 1000 == 0 else n / 1000:g}k sims)" if n >= 1000 \
            else f"{long_name(base, agent)} ({n} sims)"
    m = LABEL_RE.fullmatch(label)
    if not m:
        return short(label)
    name = f"{m['agent'] or agent}_{m['n']}"
    return name if m["gen"] else name + ("_avg" if m["k"] == "16" else f"_avg{m['k']}")


def report(games, labels):
    """Print the crosstable and ratings; returns (points, n, elo, se), elo / se None if some model has no games."""
    points, n = tally(games, labels)
    names = [short(l) for l in labels]
    width = max(7, max(map(len, names)) + 2)
    print("\nscore of row against column (games per pair: %s)" % ", ".join(sorted({str(int(x)) for x in n[n > 0]})))
    print(" " * width + "".join(f"{l:>{width}}" for l in names) + f"{'total':>{width}}")
    for i, l in enumerate(names):
        cells = ["-" if i == j or n[i, j] == 0 else f"{points[i, j] / n[i, j]:.2f}" for j in range(len(labels))]
        total = points[i].sum() / n[i].sum() if n[i].sum() else float("nan")
        print(f"{l:<{width}}" + "".join(f"{c:>{width}}" for c in cells) + f"{total:>{width}.2f}")
    if (n.sum(axis=1) == 0).any():
        print("(some models have no games yet; ratings skipped)")
        return points, n, None, None
    elo, se = ratings(points, n)
    print(f"\nratings (Elo, {names[0]} = 0, +- 1 SE relative to it)")
    for i in np.argsort(-elo):
        print(f"  {names[i]:<{width}} {elo[i]:+7.0f}  +- {se[i]:.0f}   ({int(n[i].sum())} games)")
    return points, n, elo, se


def plot(name, labels, points, n, elo, se, agent="leela"):
    """Save Eval/tournaments/plots/<name>.png: the ratings (+- 1 SE) and the crosstable as a heatmap.
    Ratings are Elo against gen when every model has one (a single training run), else a bar per model sorted by Elo."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = [short(l) for l in labels]
    k = len(labels)
    fig, (ax_elo, ax_map) = plt.subplots(1, 2, figsize=(8 + 0.9 * k, 4.5 + 0.35 * k),
                                         gridspec_kw={"width_ratios": [1, 1.15]})
    gens = [gen_of(l) for l in labels]
    bars = elo is not None and any(g is None or ":" in l for g, l in zip(gens, labels))   # mixed agents / baselines
    if bars:
        names = [long_name(l, agent) for l in labels]           # say which agent each gen belongs to
        # one bar per model, weakest to strongest, coloured by kind
        kinds = {"baseline": ("#9e9e9e", "baseline (no network)"), "other": ("#f47230", "other agents"),
                 "gen": ("#00b894", "leela checkpoint"), "avg": ("#257de0", "leela averaged"),
                 "search": ("#257de0", "leela averaged, more search (hatched)")}
        def kind(i):
            if "@" in labels[i]:
                return "search"
            if labels[i] in NO_WEIGHTS:
                return "baseline"
            if ":" in labels[i] or gens[i] is None:
                return "other"
            return "avg" if labels[i].startswith("avg") else "gen"
        order = sorted(range(k), key=lambda i: elo[i])
        x = np.arange(k)
        patches = ax_elo.bar(x, [elo[i] for i in order], width=0.7, color=[kinds[kind(i)][0] for i in order],
                             yerr=[se[i] for i in order], capsize=3, error_kw={"lw": 1, "ecolor": "#444444"})
        for patch, i in zip(patches, order):
            if kind(i) == "search":                    # same network, searching more: hatched
                patch.set_hatch("///")
                patch.set_edgecolor("white")
        for xi, i in zip(x, order):
            tip = elo[i] + se[i] if elo[i] >= 0 else elo[i] - se[i]      # label past the error bar
            ax_elo.annotate(f"{elo[i]:+.0f}", (xi, tip), textcoords="offset points", fontsize=7, ha="center",
                            xytext=(0, 3 if elo[i] >= 0 else -10))
        ax_elo.set_xticks(x)
        ax_elo.set_xticklabels([names[i] for i in order], rotation=45, ha="right", fontsize=8)
        for kd in kinds:
            if any(kind(i) == kd for i in range(k)):
                ax_elo.bar([0], [0], color=kinds[kd][0], label=kinds[kd][1], hatch="///" if kd == "search" else None,
                           edgecolor="white" if kd == "search" else None)     # legend entry only
        ax_elo.axhline(0, color="black", lw=0.6, alpha=0.4)
        ax_elo.set_ylabel(f"Elo (vs {names[0]})")
        ax_elo.set_title("Ratings (Bradley-Terry, +- 1 SE)")
        ax_elo.grid(axis="y", alpha=0.3)
        ax_elo.legend(fontsize=8, loc="upper left")
    # Elo against gen; models without a gen in a column to the right
    elif elo is not None:
        with_gen = [i for i in range(k) if gens[i] is not None]
        kinds = {"avg": ("D", "#1565c0", "averaged"), "gen": ("o", "#9e9e9e", "single checkpoint")}
        for kind, (marker, color, legend) in kinds.items():
            idx = [i for i in with_gen if (labels[i].split(":")[-1].startswith("avg")) == (kind == "avg")]
            if idx:
                idx.sort(key=lambda i: gens[i])
                ax_elo.errorbar([gens[i] for i in idx], [elo[i] for i in idx], yerr=[se[i] for i in idx], fmt=marker + "-",
                                color=color, capsize=3, lw=1, ms=6, label=legend)
                for i in idx:
                    ax_elo.annotate(names[i], (gens[i], elo[i]), textcoords="offset points", xytext=(5, 6), fontsize=8)
        others = [i for i in range(k) if gens[i] is None]
        if others:
            x0 = max([gens[i] for i in with_gen], default=0)
            span = (x0 - min([gens[i] for i in with_gen], default=0)) or 1000
            for j, i in enumerate(others):
                x = x0 + span * (0.12 + 0.08 * j)
                ax_elo.errorbar([x], [elo[i]], yerr=[se[i]], fmt="s", color="#e65100", capsize=3, ms=6)
                ax_elo.annotate(names[i], (x, elo[i]), textcoords="offset points", xytext=(5, 6), fontsize=8)
        ax_elo.axhline(0, color="black", lw=0.6, alpha=0.4)
        ax_elo.set_xlabel("Training gen (an average: its last gen)")
        ax_elo.set_ylabel(f"Elo (vs {names[0]})")
        ax_elo.set_title("Ratings (Bradley-Terry, +- 1 SE)")
        ax_elo.grid(alpha=0.3)
        ax_elo.legend(fontsize=8, loc="best")
    else:
        ax_elo.text(0.5, 0.5, "some models have no games yet:\nratings skipped", ha="center", va="center")
        ax_elo.set_axis_off()
    # crosstable heatmap, models in the bar order, or by gen (then as listed)
    if not bars:
        order = sorted(range(k), key=lambda i: (gens[i] is None, gens[i] or 0, i))
    score = np.full((k, k), np.nan)
    for a, i in enumerate(order):
        for b, j in enumerate(order):
            if i != j and n[i, j]:
                score[a, b] = points[i, j] / n[i, j]
    cmap = matplotlib.colormaps["RdYlGn"].copy()
    cmap.set_bad("#f0f0f0")
    ax_map.imshow(np.ma.masked_invalid(score), cmap=cmap, vmin=0.25, vmax=0.75)
    for a, i in enumerate(order):
        for b, j in enumerate(order):
            if i != j and n[i, j]:
                ax_map.text(b, a, f"{score[a, b]:.2f}\n{int(n[i, j])}", ha="center", va="center", fontsize=7)
    ax_map.set_xticks(range(k))
    ax_map.set_yticks(range(k))
    ax_map.set_xticklabels([names[i] for i in order], rotation=45, ha="right", fontsize=8)
    ax_map.set_yticklabels([names[i] for i in order], fontsize=8)
    ax_map.set_title("Score of row against column (games below; blank = not played)")
    fig.suptitle(f"Round robin: {name}  ({int(n.sum() / 2)} games)")
    fig.tight_layout()
    out = RESULTS_DIR / "plots" / f"{name}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"\nsaved {out}")


def main():
    parser = argparse.ArgumentParser(description="Round robin between agents / checkpoints on the eval positions.")
    parser.add_argument("--models", nargs="+", required=True, help="see the module docstring for the forms")
    parser.add_argument("--agent", default="leela", help="agent for models given without a prefix")
    parser.add_argument("--name", default="round_robin", help="tournament name: results in Eval/tournaments/<name>.csv")
    parser.add_argument("--positions", type=int, default=None, help="use a same-mix subset of this many positions")
    parser.add_argument("--book", default=None, help="positions file (default: the agent's eval positions)")
    parser.add_argument("--workers", type=int, default=WORKERS)
    parser.add_argument("--report", action="store_true", help="only print the table from the CSV, play nothing")
    parser.add_argument("--plot", action="store_true", help="also save Eval/tournaments/plots/<name>.png (Elo vs gen, heatmap)")
    args = parser.parse_args()

    models = [resolve(s, args.agent) for s in args.models]
    labels = [m[0] for m in models]
    csv_path = RESULTS_DIR / f"{args.name}.csv"
    games = load_games(csv_path)

    if not args.report and any("@" in m for m in args.models):
        parser.error("models with @sims are played by Eval/sims_match.py; use --report here")
    if not args.report:
        from multiprocessing import Pool
        default_cls = importlib.import_module(f"Agents.AIs.{args.agent}").Agent
        book = load_book(args.book or default_positions(default_cls))
        positions, indices = book["openings"], subset_positions(book, args.positions)
        played = {frozenset((g["a"], g["b"])) for g in games}
        todo = [(a, b) for a, b in combinations(models, 2) if frozenset((a[0], b[0])) not in played]
        print(f"{len(todo)} pairs to play ({len(models) * (len(models) - 1) // 2 - len(todo)} already in {csv_path.name}), "
              f"{2 * len(indices)} games each")
        with Pool(args.workers) as pool:
            for a, b in todo:
                start = time.time()
                rows = play_pair(pool, a, b, positions, indices)
                append_games(csv_path, rows)          # whole pair at once, so a stopped run never leaves half of one
                games += rows
                s = np.mean([(r["result"] + 1) / 2 for r in rows])
                print(f"  {a[0]} vs {b[0]}: {s:.3f}   ({time.time() - start:.0f}s)", flush=True)
    points, n, elo, se = report(games, labels)
    if args.plot:
        plot(args.name, labels, points, n, elo, se, args.agent)


if __name__ == "__main__":
    main()
