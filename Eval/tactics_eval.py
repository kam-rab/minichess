"""
Tactics eval: how often a model finds the answer in reviewed tactic positions, at several search sizes.

Positions come from reviewed candidate files (Eval/eval_positions/candidates_*.json, see Eval/screen_positions.py) and the
hand-picked Eval/eval_positions/test_positions.json. Each position is one test:
    find    the model must play the answer      (review verdicts only_move, deep, missed_win; test positions' best move)
    avoid   the model must not play the blunder  (review verdict avoid_blunder)
Positions reviewed as unclear or drop are skipped.

Each model plays every position at every search size, with no noise and the most-visited move (like the eval suite).
sims 0 means the raw policy (its top prior, no search). Agents without weights (greedy, random) play their own move once.

Results are broken down by
    type    only / deep / missed / avoid / hand (test_positions.json)
    mate    whether the answer forces mate, and how fast (M1, M2, M3+; from the review's material search), or "no mate"
and scored two ways: per position, and per game (positions from one self-play game averaged first, so one game with many
positions doesn't count more than others).

Every result is saved as a row in Eval/tactics/<name>.csv. Searches are deterministic, so rows already there are reused and
only new (model, sims, position) combinations are searched; add a model or a sims value and only its rows are computed.

Usage (from the repo root):
    python -m Eval.tactics_eval --models avg16_9250 gen_10000 greedy
    python -m Eval.tactics_eval --models avg16_8000 avg16_9250 --sims 0 256 800 3000 --name avgs
    python -m Eval.tactics_eval --models avg16_9250 --report        # print from the CSV, search nothing
    python -m Eval.tactics_eval --plot final --models random greedy unregularized:release l2:release gen_1000 avg16_12500
        # plot only: bars per model (in the order given) from every results file, saved to Eval/tactics/plots/final.png
With --plot nothing is searched: each model's rows come from any Eval/tactics/*.csv, and training gens (gen_N) also from
the training run's Eval/training/<agent>/<agent>_tactics.csv.
Model specs are the same as Eval/round_robin.py (gen_N or N, avgK_N, release, a .npz path, greedy, random, agent:name).
"""

import os
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")    # one thread per worker process
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import csv
import importlib
import json
import time
from collections import OrderedDict, defaultdict
from pathlib import Path

import numpy as np

from Eval.round_robin import resolve, long_name, NO_WEIGHTS

POSITIONS_DIR = Path(__file__).resolve().parent / "eval_positions"
RESULTS_DIR = Path(__file__).resolve().parent / "tactics"
FIELDS = ["model", "sims", "file", "name", "type", "mate", "game", "test", "pick", "correct"]
SIMS = [0, 256, 800, 3000]
WORKERS = 7
TYPE_TAGS = {"only_move": "only", "deep": "deep", "missed_win": "missed", "avoid_blunder": "avoid"}
TYPE_ORDER = ["only", "deep", "missed", "avoid", "hand"]
AB_MATE = 100           # review material-search scores >= this are forced mates: 105 = M1, 103 = M2, 101 = M3 (5-ply search)


# ---------------------------------------------------------------- positions

def default_books():
    return [POSITIONS_DIR / "test_positions.json"] + sorted(POSITIONS_DIR.glob("candidates_*.json"))


def _key(move):
    return tuple(tuple(int(x) for x in sq) for sq in move)


def _mate_in_1(moves):
    """True if the side to move has a move that checkmates at once."""
    from Engine.state import State
    from Eval.opening_book import opening_state
    from Model.util import terminal_value
    state = opening_state(moves)
    me = 1 if state.turn == 0 else -1
    for m in state.get_moves():
        child = State(state.state_to_string())
        end = child.play_move(m)
        if end and terminal_value(end) == me:
            return True
    return False


def load_tests(paths):
    """[test dict] from the given books: file, name, moves, type, mate, game, test (find/avoid), move (answer or blunder)."""
    tests = []
    for path in paths:
        path = Path(path)
        book = json.loads(path.read_text())
        for i, o in enumerate(book["openings"]):
            name = o.get("name", str(i))
            r = o.get("review")
            if r:
                if not r.get("test"):
                    continue                    # unclear / drop
                kind = TYPE_TAGS.get(r["verdict"], r["verdict"])
                test = r["test"]
                move = r["answer_move"] if test == "find" else r["avoid_move"]
                ab = None
                if test == "find":
                    ab = r["ab"]["max"] if r["verdict"] == "missed_win" else r["ab"]["best"]
                game = f"{path.stem}:{r['game']}"
            elif "review" not in o and o.get("best_move") and "kinds" not in o:
                kind, test, move, ab, game = "hand", "find", o["best_move"], None, f"{path.stem}:{name}"
            else:
                continue                            # unreviewed candidates, value-only entries
            if test == "find" and ab is not None and ab >= AB_MATE:
                mate = f"M{int((105 - ab) // 2 + 1)}"
            elif test == "find" and _mate_in_1(o["moves"]):
                mate = "M1"
            else:
                mate = "no mate"
            tests.append({"file": path.stem, "name": name, "moves": o["moves"], "type": kind, "mate": mate,
                          "game": game, "test": test, "move": _key(move)})
    return tests


# ---------------------------------------------------------------- searching (worker processes)

_agents = OrderedDict()     # (agent module, weights) -> agent; bounded, since the training pool sees a new checkpoint each time
CACHE_SIZE = 2


def _agent(cls_path, cls_name, weights):
    key = (cls_path, weights)
    if key in _agents:
        _agents.move_to_end(key)
    else:
        cls = getattr(importlib.import_module(cls_path), cls_name)
        if weights:
            agent = cls(load_checkpoint=False)
            agent.model.load(weights)
        else:
            agent = cls()
        _agents[key] = agent
        if len(_agents) > CACHE_SIZE:
            _agents.popitem(last=False)
    return _agents[key]


def _pick(args):
    """One (model, sims, position): returns (task id, picked move)."""
    from Eval.opening_book import opening_state
    from Model.util import encode, decode, create_mask
    task_id, cls_path, cls_name, weights, sims, moves = args
    agent = _agent(cls_path, cls_name, weights)
    state = opening_state(moves)
    if not weights:
        return task_id, _key(agent.get_move(state))
    if sims == 0:
        legal = state.get_moves()
        enc = [encode(m, state.turn) for m in legal]
        out = agent.model.forward(agent.CREATE_BOARD(state).reshape(1, -1), mask=create_mask(enc).reshape(1, -1))
        return task_id, _key(decode(enc[int(np.argmax([out[0][0, e] for e in enc]))], state.turn))
    agent.mcts.reset()
    move = agent.mcts.calculate_move(state, agent.model, False, agent.CREATE_BOARD, num_simulations=sims)
    agent.mcts.reset()
    return task_id, _key(move)


def _label(moves, move):
    from Eval.opening_book import opening_state
    from UI.notation import algebraic
    state = opening_state(moves)
    legal = state.get_moves()
    hit = [m for m in legal if _key(m) == _key(move)]
    return algebraic(state.board, hit[0], legal) if hit else str(move)


# ---------------------------------------------------------------- results

def load_rows(csv_path):
    if not csv_path.exists():
        return []
    with open(csv_path, newline="") as f:
        return list(csv.DictReader(f))


def append_rows(csv_path, rows):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    new = not csv_path.exists()
    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            writer.writeheader()
        writer.writerows(rows)


def _score(rows):
    """(per-position rate, its SE, per-game rate, n positions, n games) for rows with correct in {0, 1}."""
    if not rows:
        return None
    c = np.array([int(r["correct"]) for r in rows])
    by_game = defaultdict(list)
    for r in rows:
        by_game[r["game"]].append(int(r["correct"]))
    return c.mean(), c.std() / np.sqrt(len(c)), np.mean([np.mean(v) for v in by_game.values()]), len(c), len(by_game)


def summarize(rows):
    """One line: solve rate overall and per type, e.g. "0.66  (only 0.59, deep 0.38, missed 0.00, avoid 1.00)"."""
    s = _score(rows)
    types = sorted({r["type"] for r in rows}, key=lambda t: TYPE_ORDER.index(t) if t in TYPE_ORDER else 99)
    parts = [f"{t} {_score([r for r in rows if r['type'] == t])[0]:.2f}" for t in types]
    return f"{s[0]:.2f}  ({', '.join(parts)})"


def report(rows, columns, tests):
    """Tables of solve rates: rows = groups, columns = (model, sims)."""
    current = {(t["file"], t["name"]) for t in tests}
    rows = [r for r in rows if (r["file"], r["name"]) in current]       # only positions still in the books
    by_col = defaultdict(list)
    for r in rows:
        by_col[(r["model"], int(r["sims"]))].append(r)
    columns = [c for c in columns if by_col[c]]
    heads = [f"{m}@{s}" if s or not m.startswith(("greedy", "random")) else m for m, s in columns]
    heads = [h if not h.endswith("@0") else h[:-2] + " policy" for h in heads]
    width = max(12, max(len(h) for h in heads) + 2)

    def table(title, key, groups):
        print(f"\n{title}" + " " * max(1, 22 - len(title)) + "".join(f"{h:>{width}}" for h in heads))
        for g in groups:
            cells = []
            for c in columns:
                s = _score([r for r in by_col[c] if key(r) == g])
                cells.append("-" if s is None else f"{s[0]:.2f} ({s[3]})")
            print(f"  {g:<20}" + "".join(f"{x:>{width}}" for x in cells))

    table("all", lambda r: "all", ["all"])
    print(f"  {'per game':<20}" + "".join(f"{_score(by_col[c])[2]:>{width}.2f}" for c in columns))
    print(f"  {'+- 1 SE':<20}" + "".join(f"{_score(by_col[c])[1]:>{width}.2f}" for c in columns))
    types = sorted({r["type"] for r in rows}, key=lambda t: TYPE_ORDER.index(t) if t in TYPE_ORDER else 99)
    table("by type", lambda r: r["type"], types)
    mates = sorted({r["mate"] for r in rows}, key=lambda m: (m == "no mate", m))
    table("by mate", lambda r: r["mate"], mates)
    print("\n(rate (positions); 'policy' = sims 0, the network's top prior with no search; find tests need the answer, "
          "avoid tests need anything but the blunder)")


def resolve_label(spec, agent):
    """resolve() when the weights exist, else just the label it would give (plotting needs no weights)."""
    try:
        return resolve(spec, agent)
    except FileNotFoundError:
        a, _, name = spec.rpartition(":")
        name = f"gen_{name}" if name.isdigit() else name
        return (name if (a or agent) == agent else f"{a}:{name}"), None, None


TRAINING_DIR = Path(__file__).resolve().parent / "training"
PLOT_SIMS = [0, 256, 800]
SIMS_COLORS = {0: "#9dc8f7", 256: "#519ced", 800: "#1b64be"}     # one hue, light -> dark with search size
BASELINE_COLOR = "#9e9e9e"


def gather_rows(labels, agent):
    """Rows for these model labels from every Eval/tactics/*.csv, plus gen_N from the agent's training tactics CSV."""
    rows, seen = [], set()
    for path in sorted(RESULTS_DIR.glob("*.csv")):
        for r in load_rows(path):
            key = (r["model"], r["sims"], r["file"], r["name"])
            if r["model"] in labels and key not in seen:
                seen.add(key)
                rows.append(r)
    for r in load_rows(TRAINING_DIR / agent / f"{agent}_tactics.csv"):
        label = f"gen_{r['cycle']}"
        key = (label, r["sims"], r["file"], r["name"])
        if label in labels and key not in seen:
            seen.add(key)
            rows.append({**r, "model": label})
    return rows


def plot(name, labels, rows, tests, agent):
    """Save Eval/tactics/plots/<name>.png: solve rate per model (+- 1 SE), overall and per type, bars per search size."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    current = {(t["file"], t["name"]) for t in tests}
    by = defaultdict(list)
    for r in rows:
        if (r["file"], r["name"]) in current:
            by[(r["model"], int(r["sims"]))].append(r)
    missing = [l for l in labels if not any(by[(l, s)] for s in PLOT_SIMS)]
    if missing:
        print("no tactics results for:", ", ".join(missing), "(run them first, without --plot)")
    labels = [l for l in labels if l not in missing]
    names = [long_name(l, agent) for l in labels]
    types = [t for t in TYPE_ORDER if t != "hand" and any(r["type"] == t for r in rows)]
    n_types = {t: sum(1 for x in tests if x["type"] == t) for t in types}

    fig = plt.figure(figsize=(max(12, 1.25 * len(labels) + 3), 12))
    grid = fig.add_gridspec(3, 2, height_ratios=[1.25, 1, 1])
    panels = [("all", None, fig.add_subplot(grid[0, :]))] + \
             [(t, t, fig.add_subplot(grid[1 + i // 2, i % 2])) for i, t in enumerate(types)]
    x = np.arange(len(labels))
    width = 0.8 / len(PLOT_SIMS)
    for title, t, ax in panels:
        for i, label in enumerate(labels):
            if label in NO_WEIGHTS:                    # own move, no search: one wide grey bar
                bars = [(0, 0.8, BASELINE_COLOR)]
            else:
                bars = [(-0.4 + width * (j + 0.5), width, SIMS_COLORS[s]) for j, s in enumerate(PLOT_SIMS)]
            for (dx, w, color), s in zip(bars, PLOT_SIMS):
                sel = [r for r in by[(label, s)] if t is None or r["type"] == t]
                sc = _score(sel)
                if sc is None:
                    continue
                ax.bar(x[i] + dx, sc[0], w * 0.92, color=color, yerr=sc[1], capsize=2,
                       error_kw={"lw": 0.8, "ecolor": "#444444"})
                if t is None:
                    ax.annotate(f"{sc[0]:.2f}", (x[i] + dx, sc[0] + sc[1]), textcoords="offset points", xytext=(0, 2),
                                ha="center", fontsize=6.5)
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=35, ha="right", fontsize=8 if t is None else 7)
        ax.set_ylim(0, 1.08)
        ax.grid(axis="y", alpha=0.3)
        ax.set_ylabel("solve rate")
        ax.set_title(f"All {len(tests)} positions" if t is None else f"{TYPE_NAMES.get(t, t)} ({n_types[t]} positions)",
                     fontsize=11 if t is None else 10)
    ax0 = panels[0][2]
    for s in PLOT_SIMS:
        ax0.bar([0], [0], color=SIMS_COLORS[s], label="policy only (0 sims)" if s == 0 else f"{s} sims")
    ax0.bar([0], [0], color=BASELINE_COLOR, label="no network: its own move")
    ax0.legend(fontsize=8, loc="upper left", ncol=4)
    fig.suptitle(f"Tactics: {name}  (solve rate +- 1 SE)", fontsize=13)
    fig.text(0.5, 0.005, "Positions were picked where avg16_9250's policy missed the move, so policy-only rates are biased "
             "low for models near gen 9250. Find tests need the answer; avoid tests need any move but the blunder.",
             ha="center", fontsize=8, color="#555555")
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    out = RESULTS_DIR / "plots" / f"{name}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print("saved", out)


TYPE_NAMES = {"only": "Only move", "deep": "Deep tactic", "missed": "Missed win", "avoid": "Avoid the blunder"}


def main():
    parser = argparse.ArgumentParser(description="Tactics eval on reviewed tactic positions.")
    parser.add_argument("--models", nargs="+", required=True, help="model specs, as in Eval/round_robin.py")
    parser.add_argument("--sims", nargs="+", type=int, default=SIMS, help="search sizes; 0 = raw policy")
    parser.add_argument("--agent", default="leela", help="agent for models given without a prefix")
    parser.add_argument("--books", nargs="+", default=None, help="position files (default: test_positions + candidates_*)")
    parser.add_argument("--name", default="tactics", help="results in Eval/tactics/<name>.csv")
    parser.add_argument("--workers", type=int, default=WORKERS)
    parser.add_argument("--report", action="store_true", help="only print from the CSV, search nothing")
    parser.add_argument("--plot", metavar="NAME", default=None,
                        help="plot only: bars for --models (in that order) from all results files -> Eval/tactics/plots/NAME.png")
    args = parser.parse_args()

    tests = load_tests(args.books or default_books())
    if args.plot:
        labels = [l for l, _, _ in (resolve_label(s, args.agent) for s in args.models)]
        plot(args.plot, labels, gather_rows(set(labels), args.agent), tests, args.agent)
        return
    models = [resolve(s, args.agent) for s in args.models]
    csv_path = RESULTS_DIR / f"{args.name}.csv"
    rows = load_rows(csv_path)
    columns = []
    for label, cls, path in models:
        for sims in (args.sims if path is not None else [0]):     # agents without weights have no search size
            columns.append((label, sims))
    print(f"{len(tests)} tactic tests from {len({t['file'] for t in tests})} files, "
          f"{len({t['game'] for t in tests})} games")

    if not args.report:
        from multiprocessing import Pool
        done = {(r["model"], int(r["sims"]), r["file"], r["name"]) for r in rows}
        tasks, meta = [], []
        for label, cls, path in models:
            for sims in (args.sims if path is not None else [0]):
                for t in tests:
                    if (label, sims, t["file"], t["name"]) in done:
                        continue
                    meta.append((label, sims, t))
                    tasks.append((len(tasks), cls.__module__, cls.__name__, str(path) if path else None, sims, t["moves"]))
        print(f"{len(tasks)} searches to run ({len(rows)} results already in {csv_path.name})")
        if tasks:
            start = time.time()
            order = sorted(range(len(tasks)), key=lambda i: -tasks[i][4])          # biggest searches first
            new = []
            with Pool(args.workers) as pool:
                for k, (i, pick) in enumerate(pool.imap_unordered(_pick, [tasks[i] for i in order]), 1):
                    label, sims, t = meta[i]
                    ok = (pick == t["move"]) if t["test"] == "find" else (pick != t["move"])
                    new.append({"model": label, "sims": sims, "file": t["file"], "name": t["name"], "type": t["type"],
                                "mate": t["mate"], "game": t["game"], "test": t["test"],
                                "pick": _label(t["moves"], pick), "correct": int(ok)})
                    if k % 100 == 0 or k == len(tasks):
                        print(f"  {k}/{len(tasks)} ({time.time() - start:.0f}s)", flush=True)
            append_rows(csv_path, new)
            rows += new
    report(rows, columns, tests)


if __name__ == "__main__":
    main()
