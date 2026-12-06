QUEST = quest
REMOTE = ~/minichess

.PHONY: push pull submit status log cancel

push:     # code + state to Quest
	rsync -avz --exclude .venv --exclude .git --exclude __pycache__ ./ $(QUEST):$(REMOTE)/
CKPTS = Training/Checkpoints/leela
FROM ?=   # first gen to pull; default: the oldest local gen_*.npz other than gen_1000 (the eval opponent). make pull FROM=9000

pull:     # results back from Quest: every non-gen file, plus gen_N.npz for N >= FROM (old gens deleted locally stay deleted)
	@from='$(strip $(FROM))'; \
	[ -n "$$from" ] || from=$$(ls $(CKPTS) | sed -n 's/^gen_\([0-9]*\)\.npz$$/\1/p' | grep -vx 1000 | sort -n | head -1); \
	from=$${from:-0}; echo "pulling $(CKPTS) from gen $$from"; \
	ssh $(QUEST) 'ls $(REMOTE)/$(CKPTS)' \
	| awk -v f=$$from '/^gen_[0-9]+\.npz$$/ { if (substr($$0, 5) + 0 < f) next } { print }' \
	| rsync -avz --files-from=- $(QUEST):$(REMOTE)/$(CKPTS)/ $(CKPTS)/
	rsync -avz --exclude '*.png' $(QUEST):$(REMOTE)/Eval/training/leela/ Eval/training/leela/   # plots are made locally (plots/)
submit:
	ssh $(QUEST) 'cd $(REMOTE) && sbatch Training/train.sh'
status:
	ssh $(QUEST) 'squeue --me'
JOB ?=    # job id to cancel; default: all of your jobs. make cancel JOB=123456
cancel:
	ssh $(QUEST) 'scancel $(if $(strip $(JOB)),$(strip $(JOB)),-u $$USER) && squeue --me'
log:
	ssh $(QUEST) 'tail -f $$(ls -t $(REMOTE)/logs/*.out | head -1)'