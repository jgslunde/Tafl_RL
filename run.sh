#!/bin/bash
# Training run from configs/<rule set>/<run>.json, writing to checkpoints/<rule set>/<run>/.
# The rule sets and their configs are listed in RULESETS.md; within a rule set the configs share
# all settings except the network, apart from the v2_ configs, which have their own training recipe.
# Start one per free node inside screen:
#   screen -S sim1 ./run.sh copenhagen line_10x64_gpool
#   screen -S sim2 ./run.sh sami_tablut line_6x48_gpool
# Resume after an interruption (replace N by the last saved iteration):
#   screen -S sim1 ./run.sh copenhagen line_10x64_gpool --resume checkpoints/copenhagen/line_10x64_gpool/checkpoint_iter_N.pth
# Further arguments go to run_training.py, e.g. --set self_play.num_iterations=300
#
# 64 self-play workers, one per physical core: 128 (all hardware threads) give 11-18 % more
# simulations per second, but with 256 games per iteration twice as many long games are still
# running at the cut-off and are thrown away, so an iteration takes as long and its games are
# shorter on average. TRAIN_THREADS: threads of the training step; in the real pipeline 64 was
# faster than 32 (hyades10: 0.71 against 1.19 s per batch) and 128 was far slower.
# The processes show up as "run_sims" in top and ps; the output also goes to output.txt.
#
# The Python installation and .venv are copied to /dev/shm/<user>_tafl_env on the node, and the
# run uses that copy. Run from /mn/stornext, processes were killed with SIGBUS whenever a piece of a
# program or library file could not be read from there (December 2026), and every killed worker
# hung the run. rsync replaces a changed file by a new one, so runs that already use the copy keep
# their files; the lock stops two runs starting on one node from copying at the same time.
TRAIN_THREADS=64
ruleset=$1
name=$2
shift 2
cd "$(dirname "$0")"
run_dir=checkpoints/$ruleset/$name
mkdir -p $run_dir
python_exe=$(readlink -f .venv/bin/python)  # .../cpython-3.13.18-linux-x86_64-gnu/bin/python3.13
local_env=/dev/shm/${USER}_tafl_env
(
    set -e
    flock 9
    mkdir -p $local_env
    rsync -a --delete "$(dirname "$(dirname "$python_exe")")/" $local_env/python/
    rsync -a --delete .venv/ $local_env/venv/
    ln -sfn $local_env/python/bin/$(basename "$python_exe") $local_env/venv/bin/python
    sed -i "s|^home = .*|home = $local_env/python/bin|" $local_env/venv/pyvenv.cfg
) 9> $local_env.lock || exit 1
OMP_NUM_THREADS=$TRAIN_THREADS MKL_NUM_THREADS=$TRAIN_THREADS exec $local_env/venv/bin/python -u \
    run_training.py configs/$ruleset/$name.json --num-workers $TRAIN_THREADS \
    --log $run_dir/output.txt "$@"
