#!/bin/bash
# Train and score every network for the given seeds, one short GPU job at a time, then rebuild the page's data.
#   ./train_all.sh 0 1
# Safe to stop and start again: runs resume from their checkpoint and finished ones are skipped.
cd "$(dirname "$0")"
GPU="$HOME/work/personal/mflashkv-mac/tools/gpurun"
gpu() { if [ -f "$GPU" ]; then python3 "$GPU" "$@"; else "$@"; fi; }
job() { # one turn on the GPU: some training and, once that is finished, the scoring
  .venv/bin/python -m dream.train "${@:2}" --name "$1" >> "runs/$1.log" 2>&1 || return $?
  .venv/bin/python -m dream.evaluate "$1" >> runs/eval.log 2>&1
}
export -f job
for seed in "$@"; do
  for net in "loop1 --loops 1" "loop4 --loops 4" "layers4 --loops 0 --layers 4 --d 32" "loop8 --loops 8" "loop2 --loops 2" \
             "layers8 --loops 0 --layers 8 --d 24 --hidden 80"; do
    name="${net%% *}-s$seed"
    until [ -f "runs/$name/eval.json" ]; do
      gpu /bin/bash -c 'job "$@"' _ "$name" ${net#* } --seed "$seed"
      code=$?
      [ $code -eq 0 ] || [ $code -eq 3 ] || { echo "$name failed ($code), see runs/$name.log and runs/eval.log"; exit 1; }
      sleep 20   # let other jobs have the GPU
    done
  done
  .venv/bin/python -m dream.report > runs/table.md
done
