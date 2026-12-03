#!/data/data/com.termux/files/usr/bin/bash
# Push a Kaggle kernel, wait for it, and collect its outputs.
#
#   kaggle-run-job.sh <job-dir> [--gpu] [--interval N] [--maxwait N] [--dest DIR]
#
# Runs detached: the phone only polls.  Output files (checkpoints, reports)
# are copied into --dest so the phone-side analysis can pick them up.
set -uo pipefail

JOB="${1:?usage: kaggle-run-job.sh <job-dir> [--gpu]}"
GPU=0
INTERVAL="${KAGGLE_POLL_INTERVAL:-60}"
MAXWAIT="${KAGGLE_MAXWAIT:-43200}"
DEST=""
while [ $# -gt 0 ]; do
  case "$1" in
    --gpu) GPU=1; shift ;;
    --interval) INTERVAL="$2"; shift 2 ;;
    --maxwait) MAXWAIT="$2"; shift 2 ;;
    --dest) DEST="$2"; shift 2 ;;
    *) shift ;;
  esac
done

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
JOB_ABS="$(cd "$JOB" && pwd)"
export KAGGLE_API_V1_TOKEN="$(tr -d '\n' < "$HOME/.kaggle/access_token" 2>/dev/null)"
OUTDIR="${KAGGLE_OUTDIR:-$HOME/tmp/kaggle-out}"

KERNEL_ID="$(python3 -c "
import json
print(json.load(open('$JOB_ABS/kernel-metadata.json'))['id'])
")"
SLUG="${KERNEL_ID##*/}"

st() {
  timeout 60 kaggle kernels status "$KERNEL_ID" 2>/dev/null | python3 -c "
import re, sys
raw = sys.stdin.read()
m = re.search(r'has status \"KernelWorkerStatus\.([A-Z]+)\"', raw)
print(m.group(1) if m else 'UNKNOWN')
"
}

python3 "$ROOT/tools/build_notebook.py" "$JOB_ABS"/*.py "$JOB_ABS"/*.ipynb >/dev/null 2>&1

if [ "$GPU" = "1" ]; then
  ACC=(--accelerator "${KAGGLE_ACCEL:-NvidiaTeslaT4}")
else
  ACC=()
fi

out="$(cd "$JOB_ABS" && timeout 900 kaggle kernels push -p . "${ACC[@]}" 2>&1 | tail -3)"
printf '%s\n' "$out"
case "$out" in
  *successfully\ pushed*) echo "pushed $KERNEL_ID" ;;
  *) echo "push rejected"; exit 1 ;;
esac

waited=0
while [ "$waited" -lt "$MAXWAIT" ]; do
  s="$(st)"
  echo "$(date +%H:%M:%S) $s"
  case "$s" in
    COMPLETE) echo "COMPLETE after ${waited}s"; break ;;
    ERROR|CANCEL|FAIL*|UNPARSEABLE) echo "FAILED: $s"; exit 1 ;;
  esac
  sleep "$INTERVAL"; waited=$((waited + INTERVAL))
done

mkdir -p "$OUTDIR/$SLUG"
(cd "$OUTDIR/$SLUG" && timeout 900 kaggle kernels output "$KERNEL_ID" -p . --force) >/dev/null 2>&1
echo "collected: $(ls "$OUTDIR/$SLUG" 2>/dev/null | tr '\n' ' ')"

if [ -n "$DEST" ]; then
  mkdir -p "$DEST"
  for f in "$OUTDIR/$SLUG"/*; do
    [ -f "$f" ] || continue
    case "$f" in
      *.npz|*.pt|*.json|*.txt|*.log) cp "$f" "$DEST/" && echo "copied $(basename "$f")" ;;
    esac
  done
fi
echo "$(date +%H:%M:%S) done"
