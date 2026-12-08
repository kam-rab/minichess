Probably the only gradient in this project steeper than any of my models' was my own learning curve. As their skill levels progressed, I started to learn intimately where the models excelled, and likewise where they fell short or had blind spots. Trying to address them took me down a fascinatingly long, winding road.

# Phase 1: Game Engine

Naturally, the first step for any AI agent to be at all useful is to give it an environment in which to act. So my first action was to build the game object. Therefore, we need to define the rules for 5x5 minichess:

## Rules

- Normal chess movement rules (each side has a King, Queen, Bishop, Knight, Rook, and 5 Pawns)
- Pawns cannot move forward two spaces
- Pawns always promote to a Queens
- There is no castling

The game can end in one of 4 ways:

- Checkmate (0/1)
- Stalemate (0.5/0.5)
- Threefold repition (0.5/0.5)
- 80 move rule (after both sides have played their 80th move, the game terminates as a draw) (0.5/0.5)

## Tournament Scoring

When playing a series of games, players' scores are accordingly calculated by:  


```math
\text{Score} = 1*(\text{win \%}) + 0.5*(\text{draw \%})
```

For fairness, they play each start position from both sides (since all agents are deterministic, each start position is played only twice––once from each side).

## Challenges

The first question to tackle was how to represent moves in a manner that would be understandable by a model. For this, I used a (from_square, to_square) approach, where each move is represented as a tuple of the two squares involved in the move, and each square is represented as a tuple of (x, y) where x and y can be from {0, 1, 2, 3, 4}. This is unambiguous and gives 625 move options no matter the board state, which lends itself naturally to a 625-logit model output. The model's one-hot output can then be easily converted to the corresponding move (defined in `Model/util.py`).

What turned out to be the largest limiting factor in the cost of training was move generation. The models are trained on self-play games, which required in total millions of game simulations, with several orders of magnitude more of move searches. One task of mine was thus to optimize the speed of the engine's move search, whcih I improved by: 
- Reducing checkmate checks to only searching the squares from which a piece could target the king's square (instead of generating the full set of possible next moves to see if the king could be captured)
- Storing the allowable move set for each piece in memory instead of recalculating it on each move
- Maintaining both the piece list and the board array in a state object for faster search
    - When finding all possible moves, a state object then only needs to find the move list for each piece
    - When checking if terminal, a state object only needs to search outward from the king's square on the board array

Another question I resolved was that of space complexity. MCTS creates hundreds of nodes at once, so compressing each node's state representation is a huge memory saver. Reopening compressed states adds time cost, though. Therefore, my optimal solution was to:
- Create a string generator / parser for any state. Strings are unique for each unique state
- Store MCTS nodes' game states in their string forms
- Traverse branches and only expand the selected leaf into its full game object
    - Then play the chosen move and create the child node with its state stored in compressed string form

This way, the code doesn't try to store hundreds of game objects at once (for each tree), while still keeping time complexity minimal. Compared to move generation, compression/expansion time is orders of magnitude smaller.

## Testing

Thankfully, testing the game engine was the simplest part: after building a UI with Claude's help, I could personally play games and see the allowed squares for each piece to ensure all their movements were implemented accurately. I could also end games against myself in draws and checkmates to ensure all the terminal conditions were calculated properly. Additionally, I could test the to/from string logic just by closing and reloading the same game in the UI.


# Phase 2: Model Creation

## Architecture

My initial architecture design was taken from AlphaZero's 2018 AlphaGo, with a shared trunk which splits into a value head and a policy head. The reason for the shared trunk is that the two heads can learn from a lot of features together, sharing much of the knowledge needed. Therefore, the shared trunk makes the training simpler and more effective.

In total, I create three distinct model architectures for comparison. The base for each architecture is as follows:

The trunk comprises three 256-dim dense layers with ReLU activations (the first layer takes input of size 300, which is a concatenation of 25-logit masks for each of 12 piece types––6 per side). The trunk then splits into the value head and policy head. The value head has a 64-dim dense layer with ReLU activation followed by a 1-dim output head with Tanh activation and Squared Error loss. The policy head is a 625-dim dense layer with Softmax activation and Cross Entropy loss. 

The three architectures then differ as follows. The first, `unregularized`, as the name implies, has no regularization. The second, `l2`, implements l2 regularization on each dense layer. Leela also implements l2 regularization, and it has a 302-dim input instead of 300-dim (the 2 extra inputs represent the state's current move number and a repition flag––whether or not the current state has been seen before, to make informed 3-fold repitition decisions). Leela also has a third head stemming from the same shared trunk, designed to predict the number of moves left in the game, in order to reduce shuffling in won positions. It has the same architecture as the value head except Sigmoid activation instead of Tanh. 

Mathematically, this loss structure follows: $$l = (z - v)^2 - \pi^T\log(p) + c||\theta||^2 + \frac{1}{2}(m - \hat{m})^2$$ where $z$ is the game result, $v$ the predicted value, $\pi$ the search’s move probabilities, $p$ the network’s move probabilities, $c$ the L2 strength if regularization is implemented, and $m$ and $\hat{m}$ the number of moves that remained in the game and the predicted number of moves left, respectively, if a moves-left head is implemented. Additionally I eventually switched Leela's value head to train on $\frac{q + z}{2}$, so it's final full loss function follows

$$l = \Bigl(\frac{z + q}{2} - v \Bigr)^2 - \pi^T\log(p) + c||\theta||^2 + \frac{1}{2}(m - \hat{m})^2$$

where $q$ is the average value of the MCTS root node.

The design is that from the model's perspective, lost positions correspond to -1 on the Tanh value head, and won positions to +1. Draws should be evaluated at 0. The board is always passed in from the perspective of the turn to play, so it doesn't need to worry about white/black signage; it just predicts the value for the side to play. The policy head predicts best move probabilites for each move (illegal moves are masked out). Leela's moves-left head predicts a 0-1 percentage for how many moves are left, out of 80, in the game; i.e., multiply by 80 to see the specific estimated number of moves remaining.

## Layers

Models are defined by their layers. Each layer has a `forward` and `backward` method for prediction and gradient descent, respectively. `forward` takes a Numpy matrix input of shape (Batch size, Input features) and returns a Numpy matrix of shape (Batch size, Output features) after performing the layer's designated operation. `backward` applies the layer's gradient function to the set of gradients passed as the input, a Numpy matrix of shape (Batch size, Output features) and returns a matrix of shape (Batch size, input features) with the gradients to pass to the next layer. In this manner, a model object just takes a list of layers where `model.forward` calls `layer.forward` in order for each layer, and `model.backward` calls `layer.backward` in reverse order.

Activation and loss functions are also implemented as separate layers with `forward` and `backward` functions, that don't store any weights. In total, my project includes layers of type: 
- Dense (feed-forward)
- ReLU
- Tanh
- Softmax
- Cross Entropy  
- Squared Error
- Sigmoid

The only deviation from the single-layer implementation is Softmax / Cross Entropy, which I implemented with the ability to calculate their gradient as a block, because the derivative of the two layers together is far simpler than calculating the derivative of each separately. For this reason, the project includes no derivative for Cross Entropy alone––it will give an error if the `backward` function for only Cross Entropy is called. I had no need to implement the Cross Entropy derivate separately, as my model architectures only used Cross Entropy after Softmax activation. Therefore, my project instead sets a `softmax-ce` flag to true in `Model` objects using Cross Entropy, which calls their combined derivative in the `backward` function.

## Model Graphs

Splitting the shared trunk into three separate heads requries something the ordinary Model object cannot handle: a branched layer order. Instead of simply implementing an object which could make one split for my architecture, I decided to write a class for any acyclical graph of `Model` objects. In `ModelTree`, any number of `Model` objects can be passed in tree form and the `ModelTree` object handles all branching, and forward and backward passes. It takes an input which is a tuple of the matrices to be passed into each input node to the tree, and outputs a tuple of the outputs from each leaf of the tree. Therefore, the order of root and leaf nodes is important, because the orders must match input and output tuples, so the constructor for `ModelTree` takes a tuple of the tree's root nodes and a tuple of its leaf nodes. 

The tree object's `forward` function traverses the graph using a priority queue initially populated with each root node. It runs a loop calling `forward` on each node popped from the queue, storing that node's output matrix in each of its child nodes. Child nodes are then added to the priority queue (their priorities are the percent of total needed inputs currently stored by the node). Seen nodes are deleted lazily. Nodes with no children (i.e., leaves) have their outputs stored in the correct spot in the list of matrices to be returned. This setup enables the class to work for any connected acyclical graph. 

The tree object's `backward` function traverses the graph similarly, starting with leaves in the priority queue. The loop runs analogously, storing gradients in each parent node, with priority values tracking how many of the needed gradients the parent node object currently stores. The only difference this time is that the `ModelTree` object allows for gradient weighting at split nodes. For nodes with multiple children, if no weights are passed during construction, all child gradients are summed by default, and that sum is passed as the gradient for the node's `backward` function. If weights are specified, each child gradient is multiplied by its weight before summation into the node's `backward` input. This enables the constructor to specify how much a shared trunk should respond to the gradients from each branch. For example, Leela's shared trunk weights the value and policy losses at 1 each, but only 0.5 to the moves-left loss.

Implementing the graph class was honestly quite unnecessary for the task at hand, but it was a lot of fun. It did make saving models more difficult, though. Saves are done via a similar traversal procedure: traverse all nodes determinsitically using a stack, for each node traverse all layers of its Model object, and add each layer's weights in order to a .npz file. To load saved weights, repeat the same traversal process to set the weights for each layer in order.

## Adam

In the early stages of training, I noticed that the models losses and evaluations were jumping all over the place. To help resolve this, I implemented Adam optimization for the dense layers' learning rates. It follows the standard Adam formula, where each gradient update runs 
```
self.m *= 0.9 + 0.1*update
self.v *= 0.999 + 0.001*update
self.t += 1
```
Then, for a learning rate $\text{lr}$ the weight update is calculated as

$$ \mathbf{w} = \mathbf{w} - \text{lr} * \frac{{(1 - 0.9^t)}^{-1}\mathbf{m}}{\sqrt{(1 - 0.999^t)^{-1}\mathbf{v}}} $$

This helped the losses stabilize significantly, but then I noticed another issue: they spiked again each time I loaded the model to continue training. For this, I next implemented a save function for the Adam weights. This way, the training could pick up right from where it left off last time, without seeing that spike in loss as the Adam weights settled to their optimal values again each time I resumed training. 

# Phase 3: Monte Carlo Tree Search (MCTS)

## Definition and Initial Form

The MCTS function was the component on which I made the most iterative improvement throughout the course of the project. It started as simple MCTS with move selection following Alpha-Zero's formula:

$$ \arg\max_a \biggl( Q(s,a) + c_eP(s,a)\frac{\sqrt{\sum_b{N(s, b)}}}{1 + N(s, a)} \biggr) $$

where 
- $Q(s, a)$ is the average value of all simulations run through $a$ thus far (exploitation)
- $P(s, a)$ is the network’s prior evaluation of move $a$
- $N(s, a)$ and $\sum_b{N(s, b)}$ are the total prior visits to move $a$, and to the node, respectively
- $c_e$ is the exploration constant, set to $c_e = 1.5$
- Each move runs 256 simulations

The base structure of MCTS is as follows: first, create a root node. Then, starting from the root node, loop through the tree, continuously selecting the action that maximizing the above formula, until a leaf node is reached. Then expand the leaf node and calculate its value and move probabilities using the model. Lastly update the visit count to each node on the path taken. Repeat this process for the desired number of simulations (in my architecture, 256). At the end, select the root node's most-visited action.

## Memory

The first improvement I made on the base structure was tree memory: since self-play games often call a move that has already been explored by the previous move's MCTS simulations, I turned the MCTS function into an object that remembers its tree. If the new state was visited by the previous search, MCTS begins searching from the subtree that already exists, rather than starting from scratch. The function checks if the current state was in the last-used root, children, or grandchildren (i.e. if the new state is ≤ 1 move away from the previous one). This saved a huge amount of time during training. 

## Moves Left

The next improvement I added was the effect of the moves-left head for Leela. It only kicks into effect when the node's Q is above a certain threshold; then it adds a bonus based on the difference in moves left after performing the action $a$:

$$
\begin{cases}
\arg\max_a \biggl( Q(s,a) + c_eP(s,a)\frac{\sqrt{\sum_b{N(s, b)}}}{1 + N(s, a)} + c_M * \mathrm{clip}\bigl(M(s) - M(s, a), ~~(-c_c, c_c)\bigr)  \biggr) & \text{if } Q(s) ≥ c_T \\
\arg\max_a \biggl( Q(s,a) + c_eP(s,a)\frac{\sqrt{\sum_b{N(s, b)}}}{1 + N(s, a)} \biggr) & \text{otherwise}
\end{cases}
$$

where $M(s, a)$ is the predicted moves left after action $a$, $M(s)$ is the predicted moves left of the current node, $c_T$ is the moves-left threshold, $c_c$ is the moves-left bonus clip, and $c_M$ is the moves-left scale. Essentially, if the node's $Q$ is above a threshold, add a moves-left bonus for moves predicted to lead to a faster win, with a clip to protect against drastic effects on the move values. In my implementation,
- $c_T = 0.8$
- $c_M = 0.3$
- $c_c = 0.2$

## Temperature

The third improvement I added was temperature-sampling moves from visit counts. Alpha-Zero sampled moves by visit count for the first few moves of the game but stopped by the middlegame. I found that my models still had some blind spots in the middlegame even after much training, so I decided to use temperature to give less visited moves a probability of being chosen in the middlegame and even endgame, like KataGo. Thus, at move $k$, the probability of choosing move $i$ with visit count $v_i$ is givin by:

$$ p_i = \begin{cases}
\Bigl(\frac{v_i}{v_\text{max}} \Bigr)^ {\bigl( \max\bigl[ T_\text{min}, ~~T_0 *(\frac{1}{2})^{k/T_\text{half}} \bigr] \bigr) ^{-1}}  & \text{if } ~~ v_i > V_\text{cutoff} * v_\text{max} \\
\\
0 & \text{otherwise}
\end{cases}
$$

where $v_\text{max}$ is the visit count of the highest-visited action from the node. $V_\text{cutoff}$ is the minimum sampleable visit count (as a fraction of the highest visit count), such that the move sampling avoids clear blunders. Temperature hyperparameters are $T_0$: the initial temperature; $T_\text{min}$: the minimum temperature; $T_\text{half}$: the temperature halflife. Temperature thus halves every $T_\text{half}$ plies from $T_0$ until it reaches $T_\text{min}$ (1 ply is 1 side's turn, i.e. 1/2 a move). In my implementation,
- $T_0$ = 1
- $T_\text{half} = 40~$ (it was $20$ up until around `leela` generation 9000)
- $T_\text{min} = 0.15$

Temperature-based visit-sampling is only enabled during training in self play. In the UI and in evaluation games, temperature is turned off and the move with the single highest visit count is always returned, so model performance is optimal. This also renders games deterministic. 

## Proof-based Checkmate Propagation

The final and most complex MCTS improvement I added was checkmate proofs. I found that during training, the models sometimes had challenges seeing clear quick checkmates, so I added checkmate propagation in an effort to help them find forced checkmates when available. The proving algorithm works in two steps:
- If MCTS encounters a checkmated state during expansion, set that node's mate flag to -1.
- Then, when backing up the tree after expansion:
    - If a node is a proven checkmate loss (-1), set its parent's mate flag to 1.
    - If a node is a proven checkmate win (1), check all other children of its parent node. If all children are expanded and all are proven wins, set the parent's mate flag to -1. 

Then, when simulating through the tree, if it lands on a node that's a proven checkmate, it stop simulation and return Q = the terminal value (+/- 1), just as is normally done for terminal states.

This algorithm finds proven mates without altering the MCTS move choices at all––the only change is that when choosing the root node, before sampling visit count probabilities, first it now checks to see if there are any proven wins. If so, it returns the winning move. 

However, this wasn't enough for me. I stepped up the proof architecture a notch and added proof-based checkmate depth. I wanted the models to be able to see how far away mate was, and I also really liked the idea of having it for the evaluation bar in the UI. So I added a second flag to each node alongside the proven mate flag: proven plies until mate. Every time a node's mate flag is updated, MCTS also updates the proven plies to be the minimum possible proven plies until checkmate. This was actually comparatively simple: 

- Set proven plies to 0 when expanding a checkmated node. 
- When backing up the path after expansion:
    - If a child node is a proven checkmate loss, set its parent's plies to the minimum of the child's proven plies + 1 and the parent's proven plies (if any).
    - If each of a node's children are proven checkmate wins, set its proven plies to 1 + the proven plies of the minimum-plies child.

For training time efficiency, once MCTS finds a proven mate in self play, it stops looking for faster mates and simply plays out the forced checkmate to end the game. In the UI, however, the evaluation model continues to look for faster mates even if it has already found a proven mate. It continues to run MCTS simulations, and just ends each simulation if it reaches a depth greater than the minimum proven plies. Becuase they are still MCTS simulations, it's not guaranteed to find the fastest mate, but it fares fairly well in practice. 

# Phase 4: Training Setup

Certainly the highest variance aspect of this project for me was model training. It's important to keep in mind I had limited compute––the current results stem from about 2 weeks (~336 hours) of training. I had Claude split up self play game generation into workers, so more CPU cores could be used in parallel to generate self play data, but the process was nonetheless quite slow. If I had more compute, I would have fully developed other versions of the models (in the future, I'd like to try training a model created using the Torch library just as I trained Leela, and also I'd like to try a version of the homemade model architecture with dropout as well. If I had more compute, I'd also generate many more games per training cycle so as to reduce the correlation between states on which the models are trained). 

In a perfect world, I would have had the time and compute to train each version of the models under the same specifications (i.e. `unregularized`, `l2`, and `leela` would all get the same training hyperparameters). However, after it took me ~1 day to train `unregularized` to gen 1000, I realized I was going to have to make the improvements I thought would be most helpful and just move forward with what we had. For that reason, the three models have incredibly different training histories, but doing my best add comparability, I added `leela`'s gen 1000 and gen 2000 versions to the final evaluation as well. 

## Baselines

First, I built two agents as baselines: a random agent (`rand` )and a 4-ply material minimax agent (`greedy`). To speed up `greedy`, I also added $\alpha \beta$-pruning to its material search. `rand` was absolutely terrible (as it turns out, most moves in any given chess position are quite bad), but `greedy` was a very different story. `greedy` runs orders of magnitude faster than the MCTS simulations, so it's an excellent cheap baseline for evaluations. I expected the models to be able to exploit it when they were well trained, but I must admit `greedy` turned out to be a surprisingly strong opponent in many cases. Playing it myself on the UI, I could see that it was at risk of making blunders sometimes, especially in the endgame, but particularly in the beginning and middlegames it is a tough foe. It also doesn't let up when it is already up material, since it targets only maximizing its material advantage, so starting from won positions it can be a challenging opponent. When my friends that are less experienced at chess played on the UI, `greedy` enjoyed a successful run 😅.

## Positions Buffer

Before I could start trianing any model-based agent, I needed a way to store self-play game data. Again copying from AlphaZero, I created a ring buffer that holds the needed game data and returns batches to the training loop in `fit`-ready form. Initially it only stored game states and value and policy targets, but as the project progressed I added functionality to hold position masks (for faster training), store moves-left targets, save data so I didn't have to restart from an empty buffer each time I resumed training, and even update the size of the buffer without losing previous data.

## Unregularized

Finally I was ready to train my first model-based agent: `unregularized`. I trained it using 100 sims for MCTS, a buffer capacity of 40k positions, 50 games played before training, and 200 training steps at each training cycle, with a learning rate of 1e-3 (no Adam). I had losses printed in terminal so I could see if they were dropping, and only saved periodic evaluations against `greedy` from random 2-move openings ([`unregularized` vs `greedy`](Eval/training/unregularized/plots/unregularized_vs_greedy.png)). I watched the training loss drop somewhat, but the logs show the model was not particularly effective: it consistently scored less than 0.5 against greedy, and seemed to plateau after about 300 cycles (generations). I needed to step up my game. 

## L2

I knew AlphaZero used l2 regularization, so I was confident it would help. So I gave up on `unregularized` and started training a new model with the same architecture and learning rate, but including `l2` regularization as well. It performed slightly better, nearly tying against `greedy` after 1000 cycles (generations), and plateauing for another 1000 cycles up to generation 2000. ([`l2` vs `greedy`](Eval/training/l2/plots/l2_vs_greedy.png), [`l2` loss](Eval/training/l2/plots/l2_loss.png)). Playing against it on the UI, though, I was quite unsatisfied and knew it could do a lot better. I played it on the UI and saw some issues myself: it could find winning positions but would shuffle around for a while, with no clear direction toward checkmate. Therefore, I tried to help out its endgame knowledge by inflating the number of endgame positions that it trained on (using material counts to determine what was an endgame and sampling more of them from the buffer).

## Leela

I wanted to keep trying more solutions to the shuffling issue, so I created `Leela`. Named after the real Leela, it improves on the AlphaZero architecture by adding a head for the number of moves left, and I also gave it a repetition flag in the hope that it would stop three-fold repeating games. I also increased the MCTS search to 256 sims so that it might be able to find farther out wins. Lastly, I changed the architecture for the value head, giving it the extra 64-dim hidden layer after the shared trunk. These modifications seemed to help a little bit, because generation 1000, `leela` was already beeting `greedy` scoring ~0.60. It started plateauing around generations 2000-3000, and it still wasn't getting nearly where I wanted it to be, so out of ideas, I realized I needed to step up my evaluation game so I could pinpoint the issues it was facing.

# Phase 5: Evaluation Purgatory

Many aspects of this project were difficult, but none moreso than creating objective evaluations to test if the agents were, in fact, getting better. Loss graphs were a good start, becuase I could see them dip at the beginning of training, but then I faced an issue: they stayed fairly stable for a long time after. The issue with self-play training is that the models are chasing a moving target, so it's very difficult to tell if, when the loss barely curves drop, meant that the agents were truly plateauing or that they were improving but only slowly, because they needed to keep generating self-play games to find better strategies.

Evaluating against `greedy` was helpful because it `greedy` never changes. However, the positions over which the models and greedy played were changing during each evaluation, which introduced even more noise into the already-noisy game set. I started with random 2-move openings for variety, but most of these moves are pretty bad, and choosing 4 random moves in total also leads to fairly unrealistic positions. I was looking for a way to stabilize the positions on which they were playing, but I didn't trust the models' opinions yet and I couldn't tell myself exactly what was good or not. So, after training leela to generation 1000 (my best performing model at the time), I had it run MCTS simulations on hundreds of random openings and kept 50 that it thought were relatively balanced. I knew that these positions might favor Leela, because I sorted them based on the model's opinion, but at least they wouldn't change between each evaluation cycle so I could measure objective progress. 

I had also been seeing this issue that the MCTS agents could have trouble figure out how to convert completely winning positions, so I started tracking material counts in self play games and outcomes of the games. ([`leela` material plot](Eval/training/leela/plots/leela_games_material.png), [`l2` material plot](Eval/training/l2/plots/l2_games_material.png)). There were games where one side would be up +30 points of material (> 3 queens) and still draw by threefold repetition. I had ideas about adding checkmate propagation and updating the self play data they trained on, and I wanted to ensure I would be able to see if these ideas were effective, so I added material plots. 

From here on out, I spent all my compute training Leela as I knew more trianing data was needed for continued improvement and I didn't have the time to train every model equally. 

# Phase 6: Optimizing Leela

Those improvements helped, but I had not even considered the biggest problem I had been facing until about generation 3000: the learning rate was too high. I kept training the model but it was focusing too much on what it just saw, and forgetting the past. It's evident on Leela's loss graph (below) that this change affected its training, but even more impactful was my update at generation 4000: implementing Adam (and dropping the learning rate to 1e-3 accordingly). Especially the value loss went from being relatively constant from generations 0-3000 and seeing a dip after 3000, and then showing clear steady decreases from generations 4000-5000. This was a direct consequence of dropping the learning rate and adding Adam. In hindsight, I probably should have considered the learning rate sooner before all the other udpates I added 😂.

![Leela training loss](Eval/training/leela/plots/leela_loss.png)

With my volatile gradients all the sudden turned to smooth descent, and I started seeing the agent get significantly better. At this point I realized I again needed to upgrade my evaluation game, so I added another fixed opponent (leela gen 1000, because it was the one who rated the initial positions). Then, I reworked the openings book on the new model's evaluations: this time, I didn't restrict it to only balanced openings, but I wanted more of a set of openings resembling a gaussian mixture. I kept openings categorized by value, with many more balanced but some signficantly favoring white and others black. I realized that as I kept training, the model's opinions change, and having more of a mix makes the set of openings less prone to bias. Also, being more confident in the model's strength at this point, I was fairly sure its evaluations were along the right direction for the opening positions, even if they weren't perfect. This time, I could trust that its estimation would be relatively accurate for most of the positions, which gave me stability and relief. Knowing now about how much it changed its mind on the opening positions, I also started plotting [`judge`](Eval/training/leela/plots/leela_judge_gen_1000.png), which showed how the model's opinion changed on these positions as it trained. 

After training to generation 5000, `leela` was strong enough that it could beat me. Putting my faith in it, I had Claude add an evaluation bar to the UI so I could watch what it thought of positions as it played. Once I saw this, though, I realized it still wasn't where I wanted it to be: watching it play games against other models, I could see positions where there was one winning move and one that led to a draw, and seeing the difference between the two (as a human) was quite difficult, but at 20,000 simulations leela's MCTS could identify which one was winning. At 256 simulations, however, it would miss the optimal move. Essentially, I was seeing its blind spots.

There's a steep dip in Leela's value loss at generation 5000, when I changed the value loss to target on $(q+z)/2$. I was seeing it's value head swing rapidly in the evaluation bar, and I hoped this update would help smooth out the value volatility. It's also what the real Leela engine does for the same reason. There's another dip around generation 7000, when I decided to double the size of the buffer to hopefully get it to train on the same positions less. Based on the average game length of ~40 plies, I hadn't adjusted the training hyperparaters at all up to this point, and it was seeing each position ~7 times. I could see the value head swinging, which I thought might be a problem of training too much on the same positions and therefore swinging too far. 

I tested it the generations from 5000-8000 on the same tactical position I had seen earlier, and it was flipflopping every few hundred training cycles: it would get it right, then wrong, and noisily repeat. To try and address this, I dropped the learning rate down to 1e-4 for the same reason: I was seeing it flipflop on its evaluation of a tactical position and I wanted it to stabilize. At this point, I also had the idea to average the model weights from the previous 8 or 16 checkpoints to try and help reduce volatility. The averaged versions performed slightly better than the non-averaged single genereations, but still weren't getting my tactic right.

Thinking that seeing more moves with better targets might help, I increased temperature halflife to 40 plies (up from 20 plies) so that it might sample more tactical middlegame moves, and trained it to generation 10,500. Playing against the UI, I happend to find another example of a tactic where it missed the best move at low sim count. Testing these two tactics on the previous generations, after not seeing Leela consistently recognize the tactic, I decided I needed to ramp up my evaluation game once more.

I used Claude to look through the saved buffer of recent Leela games and run four versions of Leela's MCTS on the saved positions: just the value head, 256 sim MCTS, 800 sim MCTS, and 20000 sim MCTS. I was looking for tactical positions: ones in which the model initially missed the tactic and the <1000 sim MCTS search missed it, but the 20000 sim search found a clear best move. After reviewing some manually, Claude reviewed each individually and filtered them into 4 types (the final models' results on them are below). Then, I backfilled the older leela generations on this tactics set to see if it was improving on its tactical vision. The tactics, and opening positions, can also be seen on the UI under "Book" so anyone can see the model's performance visually. Again this dataset suffers from the issue that it is derived directly from positions that Leela itself cannot find, so it is naturally going to perform worse on them. I expected that just via regression to the mean, it would get better on this dataset as I kept training.

![Tactics results for the final models](Eval/tactics/plots/final.png)

With the idea that higher sim searches would provide better $q$ targets, $z$ outcomes, and $pi$ probabilities, I  increased the self play MCTS sim count to 800 and trained it another 1000 generations. Seeing no improvement on the tactics eval suite and fairly equal performance when playing against the previous versions of itself, I trained 1000 more generations after dropping $V_min$ to 0.004 in the MCTS search. It seemed possible that some of these moves it couldn't even sample due to the blunder cutoff in the temperature sampling mechanism, so dropping $V_min$ so low essentially only prevents sampling unvisited moves. In fairness, it was already performing over 75% on the tactics eval suite at 256 sims. After another 1000 generations I saw very slight improvement on the tactics evaluation suite, which concludes the training story and takes us to the present.

# Phase 7: Results and Evaluation

## Model Versions

The old problem of evaluating these models has not gone away. However, having final versions of several models now, with a relative idea of the strength of each, I had them perform a big round-robin style tournament against each other where every pair plays on the set of openings. The results are below ([`Eval/tournaments/plots/final.png`](Eval/tournaments/plots/final.png)). An ELO system rates the models relative to each other (though the scale is partly misleading due to the random agent). In the end, Leela averaged at generation 12500 was the best model, only slightly better than Leela averaged at generation 8000. Leela generation 8000 (nonaveraged) is a little behind, followed by the other versions of Leela in order. `L2` did slightly better than `greedy`, and `unregularized` actually underperformed relative to `greedy`. 

![Final round robin](Eval/tournaments/plots/final.png)

The bottom rows are the most telling: the later versions of Leela, especially 8,000 and 12,500, dominated against the earlier model versions (`unregularized`, `greedy`, `l2`, early Leelas). It's certainly a sign of strength that they were able to score so highly against the weaker opponents. Playing Leela (12,500 avg) myself on the UI makes it clear to me that it definitely knows what it is doing it unbelievably strong. Without the eval bar on showing me the best lines, I get destroyed by Leela every time.

## Sim Count

AlphaZero trained on 800 sims in self-play, but the evaluation model runs millions of sims per move. I don't have the compute budget for that, so I ran the round robin tournament at 256 sims. Since Leela 12500 averaged was the best model, I then ran an evaluation against itself at different sim depths ([`Eval/tournaments/plots/sims.png`](Eval/tournaments/plots/sims.png), below). The models ran 150 games––75 per side on the same set of openings, and the extra sim depth evidently provides a clear edge. The model at 20,000 simulations per MCTS move search dominates the 256 move search, scoring 0.77 against it. Since it played against the 256-sim version, I added the 20,000 sims agent (the best one) to the final round robin evaluation as well to compare its ELO at higher depth with the other versions of the agents.

![Search scaling](Eval/tournaments/plots/sims.png)

In the future, I would like to test these models at higher sim depths, to see if there is a ceiling to their performance. My hypothesis is that eventually they should reach a perfoamnce ceiling where their score levels out around 0.5 against previous versions of the model with half the sims, but I'd like to find out at what depth it actually reaches that point. It seems, based on the graph currently at least, that it is likely above 20,000 sims.

I'd also like to train a Torch model with the same specifications as Leela to see how the two differ. I'd like to find a tactics set from that model and see if there is truly significant bias in the creation of the tactics set, which is why the models don't perform perfectly, or if there is some other optimization that can be made in training––or if the tactical opportunities are only created because the model is at low sim depth. One of the other things I'd like to try is to train on surprising positions––to actively favor tactical positions in self-play data and see if it helps the model. 

# Thank you

If you made it this far, I'm very impressed. And thank you for coming along this journey with me! I hope you enjoyed, and maybe got something small out of it... I love talking about this stuff, so contact me at any time––I'd be really happy to connect.