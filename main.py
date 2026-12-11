# for self play workers, needs to be set before numpy is imported
import os
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from Training.loop import *
from Agents.AIs.unregularized import Agent as unregularized
from Agents.AIs.l2 import Agent as l2
from Agents.AIs.leela import Agent as leela

if __name__=="__main__":
    # train(leela, resume_training=True, num_cycles=10501)
    for gen in range(12500, 12501, 250):
        save_avg(leela, gen, 16)
    


"""
To watch evals in real time, run:
python -m Eval.plot_results --agent AGENT_NAME --suite --watch;  OPTIONAL ARGS: --buckets --smooth --since

To watch loss in real time, run:
python -m Eval.plot_results --agent AGENT_NAME --loss --watch 

To watch game log stats in real time, run:
python -m Eval.plot_results --agent AGENT_NAME --games --watch

To watch conversion scatters in real time, run:
python -m Eval.plot_results --agent AGENT_NAME --material --watch --last 100

To see performance on tactics, run:
python -m Eval.plot_results  --agent AGENT_NAME --tactics --watch --since 8000

To plot results by sim count, run:
python -m Eval.sims_match --players [avg16_12500@64 avg16_12500@256 avg16_12500@1000 avg16_12500@4000 avg16_12500@20000] --name sims --report --plot
"""


"""
To backfill results with new avgs:
python -m Eval.tactics_eval --models [avg16_9500 avg16_9750 avg16_10000 avg16_10250 avg16_10500] --sims 0 256 800 --name avgs
python -m Eval.round_robin --name avgs --models [avg16_9500 avg16_9750 avg16_10000 avg16_10250 avg16_10500]
"""

