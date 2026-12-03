#!/data/data/com.termux/files/usr/bin/bash
# Wait for a Kaggle GPU slot, then run the training jobs in order and collect
# their outputs.  Runs detached; safe to re-run (state file makes it resumable).
#
#   kaggle-pipeline.sh            # run the pipeline
#   kaggle-pipeline.sh --status   # print the state file
#
# Two GPU sessions may run at once on this account.  Both are already occupied
# by the smoke kernels, so the pipeline waits for a slot to free rather than
# deleting anything.
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

export KAGGLE_API_V1_TOKEN="$(tr -d '\n' < "$HOME/.kaggle/access_token" 2>/dev/null)"
STATE="$ROOT/results/kaggle_pipeline.state"
LOGDIR="${KAGGLE_OUTDIR:-$HOME/tmp/kaggle-out}"
POLL="${KAGGLE_POLL_INTERVAL:-60}"
DEADLINE=$(( $(date +%s) + ${KAGGLE_PIPELINE_MAX_SECONDS:-14400} ))

SLOTS=(nndec-smoke nndec-gpu-smoke)
JOBS=(kaggle/phase4_cnn)

status_of() {
  timeout 60 kaggle kernels status "mahithpaulin/$1" 2>/dev/null | python3 -c "
import re, sys
raw = sys.stdin.read()
m = re.search(r'has status \"KernelWorkerStatus\.([A-Z]+)\"', raw)
print(m.group(1) if m else 'UNKNOWN')
"
}

if [ "${1:-}" = "--status" ]; then
  [ -f "$STATE" ] && cat "$STATE"
  exit 0
fi

# state: "<job_index_done> <busy_slot_a:0|1> <busy_slot_b:0|1>"
if [ -f "$STATE" ]; then
  read -r JOB_DONE BUSY_A BUSY_B < "$STATE"
else
  JOB_DONE=0; BUSY_A=1; BUSY_B=1
fi

echo "$(date +%H:%M:%S) pipeline start: job_done=$JOB_DONE busy=($BUSY_A,$BUSY_B)"

while [ "$JOB_DONE" -lt "${#JOBS[@]}" ]; do
  if [ "$(date +%s)" -gt "$DEADLINE" ]; then
    echo "$(date +%H:%M:%S) deadline reached with $JOB_DONE job(s) done"
    break
  fi
  FREE=""
  i=0
  for slot in "${SLOTS[@]}"; do
    st="$(status_of "$slot")"
    echo "$(date +%H:%M:%S) $slot -> $st"
    if [ "$st" = "COMPLETE" ] || [ "$st" = "ERROR" ] || [ "$st" = "CANCELLED" ]; then
      if [ "$i" = "0" ]; then BUSY_A=0; else BUSY_B=0; fi
      FREE="$slot"
    fi
    i=$((i+1))
  done

  if [ -n "$FREE" ]; then
    JOB="${JOBS[$JOB_DONE]}"
    echo "$(date +%H:%M:%S) pushing $JOB into slot $FREE"
    python3 tools/build_notebook.py "$JOB"/*.py "$JOB"/*.ipynb >/dev/null 2>&1
    # The slot's kernel slug is what Kaggle actually keys on, so the job's
    # metadata id is rewritten to the slot before pushing.
    python3 - "$JOB/kernel-metadata.json" "$FREE" <<'PY'
import json, sys
path, slot = sys.argv[1], sys.argv[2]
d = json.load(open(path))
d["id"] = f"mahithpaulin/{slot}"
d["title"] = slot.replace("-", " ").title()
json.dump(d, open(path, "w"), indent=2)
PY
    out="$(cd "$JOB" && timeout 900 kaggle kernels push -p . --accelerator NvidiaTeslaT4 2>&1 | tail -3)"
    printf '%s\n' "$out"
    case "$out" in
      *successfully\ pushed*)
        JOB_DONE=$((JOB_DONE+1))
        case "$FREE" in
          "${SLOTS[0]}") BUSY_A=1 ;;
          "${SLOTS[1]}") BUSY_B=1 ;;
        esac
        echo "$JOB_DONE $BUSY_A $BUSY_B" > "$STATE"
        ;;
      *)
        echo "$(date +%H:%M:%S) push rejected; will retry"
        ;;
    esac
  fi
  sleep "$POLL"
done

echo "$(date +%H:%M:%S) collecting outputs"
# The smoke kernels double as the GPU proof: their logs record the device the
# session actually got, which is the evidence the registry asks for.
for slot in "${SLOTS[@]}"; do
  mkdir -p "$LOGDIR/$slot"
  (cd "$LOGDIR/$slot" && timeout 900 kaggle kernels output "mahithpaulin/$slot" -p . --force) >/dev/null 2>&1
  echo "$slot -> $(ls "$LOGDIR/$slot" 2>/dev/null | tr '\n' ' ')"
done
echo "$(date +%H:%M:%S) pipeline done"
