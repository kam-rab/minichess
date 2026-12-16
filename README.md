# minichess
This repo tells the story of how I built a homemade AlphaZero style neural network to play 5x5 minichess––and got addicted to the project in the process. 

I started like any naïve coder, reading how AlphaZero changed the game in the chess world, and immediately thinking I could reproduce their results. It had been done before, so it can't be that hard, right? So, with limited compute, I decided I would become the world's greatest 5x5 minichess player (a game which is solved to be a draw, with perfect play). 

If you'd like to see the results, just run `python -m UI` to play against my agents! Or comb through the plots in `Eval/` to see how the models performed against each other, and how strong each really is. Be warned, Leela is *really* good, especially on high sims.

If you'd like to hear [my story](LEARNING_CURVE.md), you'll learn countless hurdles I encountered in trying to train a model from scratch (only using Numpy!) and each little improvement I implemented to help solve another problem. It was mindbogglingly captivating––at least to a math nerd like myself––how important each tweak was for the agent's results, and along the way I learned so much that I never would have anticipated from the start. Or, for the briefer version of the docs and training history, check [here](DOCS_BRIEF.md).

Every line of code in this repository that provides functionality to the agents, was ***handwritten*** by myself. I started with the dense layer class defined from completing my Machine Learning class homework; then from scratch I wrote the game engine, the other model layers and gradients, the graph model structure, the MCTS function, the greedy agent with $\alpha \beta$-pruning, and everything else that runs on the backend. I'm not a visuals person, though, so I used Claude to build the front-end code, including the UI and the eval plots.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Playing

Run from the repo root:

```bash
python -m UI
```

<p align="left"><img src="icon.png" alt="Game UI" width="700"></p>

Click a piece to see its legal moves, then click a destination square. Each side's player can be changed at any
time in the side panel. Keys: `N` new game, `U`/Backspace undo, `F` flip board, Space pause/resume agents,
Esc deselect.


## Repo Structure

```
minichess
|
|-Agents/
|  |-mcts.py               # MCTS search: PUCT, Dirichlet noise, temperature, proven-mate propagation
|  |-mcts_agent.py         # base class for network agents: builds the model, loads weights, runs MCTS
|  |-greedy_material.py    # baseline: material alpha-beta search (4 plies)
|  |-rand.py               # baseline: random legal moves
|  |-AIs/
|     |-unregularized.py   # policy + value network, no regularization
|     |-l2.py              # same network with L2 regularization
|     |-leela.py           # l2 + move-number / repetition inputs + moves-left head (the final agent)
|     |-Weights/           # published weights: leela.npz (avg16_12500), l2.npz, unregularized.npz
|
|-Engine/
|  |-state.py              # game state, move generation, rules, network input encodings
|  |-pieces.py             # piece movement
|
|-Model/                   # neural network library, written from scratch in NumPy
|  |-layers.py             # dense layers and activations, with gradients
|  |-loss.py               # loss functions
|  |-model.py              # Model and ModelTree (shared trunk + multiple heads), Adam
|  |-regularization.py     # L2 regularizer
|  |-util.py               # move <-> policy index encoding, masks, terminal values
|
|-Training/
|  |-loop.py               # AlphaZero training loop: self-play -> replay buffer -> train -> evals
|  |-self_play.py          # self-play games, run in worker processes
|  |-ring_buffer.py        # replay buffer
|  |-train.sh              # Slurm job script for training on Quest
|  |-Checkpoints/          # gen_N.npz checkpoints and <agent>_avg/ averaged weights (only gen_1000 is tracked)
|
|-Eval/
|  |-eval_positions.py     # builds the fixed eval positions
|  |-eval_suite.py         # per-checkpoint evals during training: vs fixed / moving / greedy opponents, judge, tactics
|  |-round_robin.py        # round robin between any agents, Bradley-Terry Elo, crosstable plot
|  |-screen_positions.py   # screens self-play games for tactic candidates
|  |-tactics_eval.py       # tactics test suite: solve rate by model, search size, type and mate depth
|  |-plot_results.py       # plots of training evals, loss and self-play games
|  |-opening_book.py       # opening positions for eval games
|  |-sims_match.py         # evaluate the same model at different sim depths
|  |-tourney.py            # parallel eval games between two agents
|  |-openings.json         # old opening book
|  |-eval_positions/       # position sets: eval positions (leela_gen_1000), hand-picked tests, reviewed tactics
|  |-tactics/              # tactics results (CSV) and plots/
|  |-tournaments/          # round robin results (CSV) and plots/ (final.png: the final Elo ladder)
|  |-training/             # per-agent training logs: loss, self-play games, evals (CSV) and plots/
|
|-UI/
|  |-__main__.py           # entry point: python -m UI
|  |-app.py                # window, game control, running agents, opening books
|  |-board_view.py         # drawing the board and pieces
|  |-eval_bar.py           # evaluation bar and engine lines
|  |-notation.py           # algebraic move notation
|  |-widgets.py            # buttons and player selectors
|  |-players.py            # finds playable agents in Agents/
|
|-main.py                  # entry point for training and saving averaged checkpoints
|-Makefile                 # push / pull / submit / status / log / cancel for training on Quest
|-requirements.txt
```