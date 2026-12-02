# for self play workers, needs to be set before numpy is imported
import os
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from Training.loop import *
from Agents.AIs.unregularized import Agent as unregularized
from Agents.AIs.l2 import Agent as l2
from Agents.AIs.leela import Agent as leela

if __name__=="__main__":
    train(leela, resume_training=True, num_cycles=10501)
    # for gen in range(8500, 9500, 250):
    #     save_avg(leela, gen, 16)
    

"""
To watch evals in real time, run:
python -m Eval.plot_results --agent [leela] --suite --watch OPTIONAL: --buckets 3 --smooth 2 --since 500

To watch loss in real time, run:
python -m Eval.plot_results --agent AGENT_NAME --loss --watch 

To watch game log stats in real time, run:
python -m Eval.plot_results --agent AGENT_NAME --games --watch

To watch conversion scatters in real time, run:
python -m Eval.plot_results --agent AGENT_NAME --material --watch --last 100 

To see performance on tactics, run:
python -m Eval.plot_results  --agent AGENT_NAME --tactics --watch --since 8000

To get eval round_robin results, run:
python -m Eval.round_robin --name avgs --models avg16_6500 avg16_7000 avg16_7500 avg16_8000
"""

