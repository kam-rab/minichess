"""
Screen self-play games for positions the network misjudges, as candidates for a tactics test set.

Phase 1 (screen): play self-play games (noise + temperature, like training, SELF_PLAY_SIMS per move) with one set of
weights. Half start from the normal position, half from random 4-ply openings. At every position, compare the raw
network (prior and value head, no noise) with the search that was just run, and flag:
    tactic   the search's most-visited move had a low prior (< PRIOR_MAX) and beat the prior's top move by Q >= SCREEN_Q_GAP
    value    the search says the position is about even (|root Q| < DRAW_Q) but the value head sees an advantage
             (|value head - root Q| >= SCREEN_V_GAP): the "drawn, but it thinks someone is better" case
Every position's (value head, root Q) pair also goes into a calibration table printed at the end: mean value head per
root-Q bucket, which shows whether the value head is flat (stays near 0 when the search finds a clear advantage).
Phase 2 (verify): re-search each flagged position from scratch with no noise for DEEP_SIMS and keep it if the deep search
agrees (same tests, stricter: DEEP_Q_GAP, DEEP_V_GAP). Also records what a noise-free search at EVAL_SIMS picks, so you
can tell which ones the model still gets wrong at normal strength (solved_at_eval_sims = false).

Output: Eval/eval_positions/candidates_<name>.json, in the same format as test_positions.json (moves from the start,
best / blunder labels and moves), so the UI can load it for manual review:
    python -m UI --book Eval/eval_positions/candidates_<name>.json
Q and values in the file are White's view. A deep search with the same network is not ground truth: review by hand
before moving a position into test_positions.json.

Usage (from the repo root):
    python -m Eval.screen_positions --weights avg16_9250 --games 300
    python -m Eval.screen_positions --weights avg16_9250 --games 20 --name quick      # small trial
"""

import os
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")    # one thread per worker process
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import importlib
import json
import time
from pathlib import Path

import numpy as np

POSITIONS_DIR = Path(__file__).resolve().parent / "eval_positions"
WORKERS = 7
SELF_PLAY_SIMS = 800
DEEP_SIMS = 20000
EVAL_SIMS = 256             # the agents' normal search budget (mcts.NUM_SIMULATIONS)
PRIOR_MAX = 0.10            # "tactic": the found move's prior is below this
SCREEN_Q_GAP = 0.20         # screen: found move's Q minus the prior's top move's Q
DEEP_Q_GAP = 0.30           # verify: same gap after the deep search
SCREEN_V_GAP = 0.40         # screen: |value head - root Q|
DEEP_V_GAP = 0.50           # verify: |value head - deep root Q|
DRAW_Q = 0.15               # "value": the search's root Q is within this of 0
MIN_VISITS = 10             # the prior's top move needs this many visits for its Q to count
MAX_PLIES = 160

_agents = {}


def _agent(cls_path, weights):
    """This process's agent for (agent module, weights file), loaded once."""
    key = (cls_path, weights)
    if key not in _agents:
        agent = importlib.import_module(cls_path).Agent(load_checkpoint=False)
        agent.model.load(weights)
        _agents[key] = agent
    return _agents[key]


def _raw(agent, state):
    """Noise-free network output for state: ({encoded move: prior}, value head from the side to move's view)."""
    from Model.util import encode, create_mask
    enc = [encode(m, state.turn) for m in state.get_moves()]
    out = agent.model.forward(agent.CREATE_BOARD(state).reshape(1, -1), mask=create_mask(enc).reshape(1, -1))
    return {e: float(out[0][0, e]) for e in enc}, float(out[1][0, 0])


def _root_stats(root):
    """Per root move: (visits, Q from the side to move's view or None). Proven children count as +-1."""
    stats = []
    for i in range(len(root.moves)):
        n = int(root.children_visits[i])
        child = root.children[i]
        if child is not None and child.proven is not None:
            q = float(child.proven * child.color * root.color)      # proven is for the side to move at the child
        else:
            q = float(root.children_values[i] / n) if n else None
        stats.append((n, q))
    return stats


def _judge(agent, state, root, prior, v_net, q_gap, v_gap):
    """Compare the raw network with a finished search at root. Returns a dict of findings (empty if nothing)."""
    from Model.util import decode
    stats = _root_stats(root)
    best = int(np.argmax(root.children_visits))
    top = max(range(len(root.moves)), key=lambda i: prior[root.moves[i]])
    root_q = float(root.children_values.sum() / root.children_visits.sum())
    found = {}
    n_top, q_top = stats[top]
    q_best = stats[best][1]
    if (best != top and prior[root.moves[best]] < PRIOR_MAX and n_top >= MIN_VISITS and q_top is not None
            and q_best - q_top >= q_gap):
        found["tactic"] = {"best": decode(root.moves[best], state.turn), "blunder": decode(root.moves[top], state.turn),
                           "prior_best": prior[root.moves[best]], "prior_blunder": prior[root.moves[top]],
                           "q_best": q_best, "q_blunder": q_top, "n_best": stats[best][0], "n_blunder": n_top}
    if abs(root_q) < DRAW_Q and abs(v_net - root_q) >= v_gap:
        found["value"] = {"v_net": v_net, "root_q": root_q}
    return found


def _screen_game(args):
    """Phase 1, one game. Returns ([(moves from start, ply, state string, findings)] for flagged positions,
    [(value head, root Q)] for every position, both from the side to move's view)."""
    from Engine.state import State
    from Eval.opening_book import random_opening
    from Model.util import terminal_value

    cls_path, weights, seed = args
    agent = _agent(cls_path, weights)
    agent.mcts.reset()
    if seed % 2:
        state, moves = random_opening(1_000_000 + seed)
        moves = [tuple(tuple(int(c) for c in sq) for sq in m) for m in moves]
    else:
        state, moves = State(), []
    flagged, calib = [], []
    for _ in range(MAX_PLIES):
        prior, v_net = _raw(agent, state)
        move, _ = agent.get_move(state, training=True, num_simulations=SELF_PLAY_SIMS)
        root = agent.mcts.root
        found = _judge(agent, state, root, prior, v_net, SCREEN_Q_GAP, SCREEN_V_GAP)
        calib.append((v_net, float(root.children_values.sum() / root.children_visits.sum())))
        if found:
            flagged.append((list(moves), len(moves), state.state_to_string(), found))
        move = tuple(tuple(int(c) for c in sq) for sq in move)
        moves.append(move)
        if terminal_value(state.play_move(move)) is not None:
            break
    agent.mcts.reset()
    return flagged, calib


def _verify(args):
    """Phase 2, one position: deep noise-free search, then a noise-free search at EVAL_SIMS. Returns (index, findings, pick)."""
    from Eval.opening_book import opening_state
    from Model.util import decode
    idx, cls_path, weights, moves = args
    agent = _agent(cls_path, weights)
    state = opening_state(moves)
    prior, v_net = _raw(agent, state)
    agent.mcts.reset()
    agent.mcts.calculate_move(state, agent.model, False, agent.CREATE_BOARD, num_simulations=DEEP_SIMS)
    found = _judge(agent, state, agent.mcts.root, prior, v_net, DEEP_Q_GAP, DEEP_V_GAP)
    agent.mcts.reset()
    pick = agent.mcts.calculate_move(state, agent.model, False, agent.CREATE_BOARD, num_simulations=EVAL_SIMS)
    agent.mcts.reset()
    return idx, found, tuple(tuple(int(c) for c in sq) for sq in pick)


def _label(moves, move):
    from Eval.opening_book import opening_state
    from UI.notation import algebraic
    state = opening_state(moves)
    legal = state.get_moves()
    hit = [m for m in legal if tuple(tuple(int(c) for c in sq) for sq in m) == tuple(tuple(int(c) for c in sq) for sq in move)]
    return algebraic(state.board, hit[0], legal)


def calibration(pairs):
    """Print the mean value head per bucket of the search's root Q (side to move's view, so sign-symmetric buckets).
    A well-calibrated head tracks the bucket; a flat one stays near 0."""
    v, q = np.array(pairs).T
    print(f"\nvalue head calibration over {len(v)} self-play positions (side to move's view, {SELF_PLAY_SIMS}-sim root Q)")
    print("   root Q bucket      n    mean v_net   mean |v_net - Q|")
    edges = [-1.01, -0.75, -0.5, -0.25, -0.1, 0.1, 0.25, 0.5, 0.75, 1.01]
    for lo, hi in zip(edges, edges[1:]):
        m = (q >= lo) & (q < hi)
        if m.any():
            print(f"   [{lo:+.2f}, {hi:+.2f})  {m.sum():6d}    {v[m].mean():+.3f}       {np.abs(v[m] - q[m]).mean():.3f}")


def resolve_weights(spec, cls):
    if spec.endswith(".npz"):
        return Path(spec)
    d = cls.CHECKPOINT_DIR
    name = f"gen_{spec}" if spec.isdigit() else spec
    for p in (d / f"{name}.npz", d.parent / f"{d.name}_avg" / f"{name}.npz"):
        if p.exists():
            return p
    raise FileNotFoundError(f"no weights for {spec}")


def main():
    parser = argparse.ArgumentParser(description="Screen self-play for misjudged positions (tactics test set candidates).")
    parser.add_argument("--agent", default="leela")
    parser.add_argument("--weights", default="avg16_9250", help="gen_N, N, avgK_N, or a .npz path")
    parser.add_argument("--games", type=int, default=300)
    parser.add_argument("--name", default=None, help="output: Eval/eval_positions/candidates_<name>.json (default: weights name)")
    parser.add_argument("--workers", type=int, default=WORKERS)
    parser.add_argument("--seed", type=int, default=0, help="first game seed; use a new one to get different games")
    args = parser.parse_args()

    from multiprocessing import Pool
    cls_path = f"Agents.AIs.{args.agent}"
    weights = resolve_weights(args.weights, importlib.import_module(cls_path).Agent)
    name = args.name or weights.stem
    out = POSITIONS_DIR / f"candidates_{name}.json"

    with Pool(args.workers) as pool:
        start = time.time()
        flagged, seen, calib = [], set(), []
        tasks = [(cls_path, str(weights), args.seed + g) for g in range(args.games)]
        for g, (game, cal) in enumerate(pool.imap_unordered(_screen_game, tasks), 1):
            calib += cal
            for moves, ply, s, found in game:
                if s not in seen:                   # same position reached in two games: keep one
                    seen.add(s)
                    flagged.append((moves, ply, found))
            if g % 25 == 0 or g == args.games:
                print(f"screened {g}/{args.games} games, {len(flagged)} flagged positions ({time.time() - start:.0f}s)", flush=True)

        start = time.time()
        tasks = [(i, cls_path, str(weights), moves) for i, (moves, _, _) in enumerate(flagged)]
        results = {}
        for k, (i, found, pick) in enumerate(pool.imap_unordered(_verify, tasks), 1):
            results[i] = (found, pick)
            if k % 25 == 0 or k == len(tasks):
                print(f"verified {k}/{len(tasks)} ({time.time() - start:.0f}s)", flush=True)

    entries = []
    for i, (moves, ply, screen) in enumerate(flagged):
        found, pick = results[i]
        if not found:
            continue
        col = 1 if ply % 2 == 0 else -1             # White to move at even plies: converts side-to-move values to White's view
        e = {"name": f"cand_{len(entries):03d}", "source": f"screen:{weights.stem}", "ply": ply,
             "moves": [[list(sq) for sq in m] for m in moves], "kinds": sorted(found),
             "to_move": "White" if col == 1 else "Black", "pick_at_eval_sims": _label(moves, pick)}
        if "tactic" in found:
            t = found["tactic"]
            e.update(best=_label(moves, t["best"]), best_move=[list(sq) for sq in t["best"]],
                     blunder=_label(moves, t["blunder"]), blunder_move=[list(sq) for sq in t["blunder"]],
                     prior_best=round(t["prior_best"], 3), prior_blunder=round(t["prior_blunder"], 3),
                     q_best=round(t["q_best"] * col, 3), q_blunder=round(t["q_blunder"] * col, 3),
                     visits_best=t["n_best"], visits_blunder=t["n_blunder"],
                     solved_at_eval_sims=_label(moves, pick) == _label(moves, t["best"]))
        if "value" in found:
            e.update(v_net=round(found["value"]["v_net"] * col, 3), q_deep=round(found["value"]["root_q"] * col, 3))
        entries.append(e)

    book = {"agent": args.agent, "weights": str(weights), "games": args.games, "seed": args.seed,
            "description": f"Candidates from screening self-play ({SELF_PLAY_SIMS} sims) and verified at {DEEP_SIMS} sims. "
                           "Unreviewed. q and v are White's view.", "openings": entries}
    out.write_text(json.dumps(book, indent=1))
    calibration(calib)
    n_t = sum("tactic" in e["kinds"] for e in entries)
    n_v = sum("value" in e["kinds"] for e in entries)
    n_miss = sum(e.get("solved_at_eval_sims") is False for e in entries)
    print(f"\n{len(entries)} of {len(flagged)} flagged positions confirmed: {n_t} tactic ({n_miss} missed at {EVAL_SIMS} sims), "
          f"{n_v} value -> {out}")


if __name__ == "__main__":
    main()
