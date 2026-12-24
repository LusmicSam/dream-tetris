#!/bin/bash
# Train players inside the dream and, as a control, in the real game; then score them all in both worlds.
#   ./train_agents.sh loop8-s0 0 1 2
# Runs on mains power only (hours of GPU work) and checks before every turn of about 6 minutes. Exit code 4 = on battery:
# plug in and run the same command again, finished agents are skipped and a half-trained one continues.
cd "$(dirname "$0")"
GPU="$HOME/work/personal/mflashkv-mac/tools/gpurun"
power() { pmset -g batt | grep -q "'AC Power'" || { echo "$(date +%H:%M) on battery, stopped; run the same command again on mains power"; exit 4; }; }
gpu() {
  if [ -f "$GPU" ]; then python3 "$GPU" "$@"; else "$@"; fi
}
dreamer="$1"; shift
all=()
for seed in "$@"; do
  for world in dream real; do
    name="agent-$world-s$seed"; [ "$world" = dream ] && [ "$dreamer" != loop8-s0 ] && name="agent-$dreamer-s$seed"
    all+=("$name")
    until [ -f "runs/$name/player.safetensors" ]; do
      power
      gpu .venv/bin/python -m dream.agent --world $world --dreamer "$dreamer" --seed "$seed" --name "$name" >> "runs/$name.log" 2>&1
      code=$?
      [ $code -eq 0 ] || [ $code -eq 3 ] || { echo "$name failed ($code), see runs/$name.log"; exit 1; }
      sleep 10   # let other jobs have the GPU
    done
    echo "$(date +%H:%M) $name trained"
  done
done
power
gpu .venv/bin/python -m dream.agent_score "$dreamer" "${all[@]}"
