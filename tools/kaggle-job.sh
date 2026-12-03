#!/data/data/com.termux/files/usr/bin/bash
# Push a Kaggle kernel and follow it to completion.
#
#   kaggle-job.sh <job-dir> [--status] [--wait] [--interval N] [--maxwait N]
#
# Runs on the phone: curl + the kaggle CLI only. Never starts a Codespace.
# Auth is the ACCESS_TOKEN at ~/.kaggle/access_token; export KAGGLE_API_V1_TOKEN
# from it. The GPU is a Tesla T4 with 14.6 GiB VRAM. Never ask for P100: the
# cu128 image has no sm_60 kernels, so cuda_available=True then a hard crash.
set -uo pipefail

JOB="${1:?usage: kaggle-job.sh <job-dir> [--status|--wait]}"
MODE="${2:-run}"
INTERVAL="${KAGGLE_POLL_INTERVAL:-60}"
MAXWAIT="${KAGGLE_MAXWAIT:-43200}"
while [ $# -gt 0 ]; do
  case "$1" in
    --interval) INTERVAL="$2"; shift 2 ;;
    --maxwait) MAXWAIT="$2"; shift 2 ;;
    *) shift ;;
  esac
done

TOKEN_FILE="$HOME/.kaggle/access_token"
OUTDIR="${KAGGLE_OUTDIR:-$HOME/tmp/kaggle-out}"
KAGGLE="kaggle"

export KAGGLE_API_V1_TOKEN="$(tr -d '\n' < "$TOKEN_FILE" 2>/dev/null)"

api_status() {
  local slug="$1"
  curl -s --max-time 30 -X POST \
    -H "Authorization: Bearer $KAGGLE_API_V1_TOKEN" \
    -H "Content-Type: application/json" \
    -d "{\"userName\":\"mahithpaulin\",\"kernelSlug\":\"$slug\",\"versionLabel\":\"\"}" \
    "https://api.kaggle.com/v1/kernels.KernelsApiService/GetKernelSessionStatus"
}

# The raw session-status endpoint returns {} with an ACCESS_TOKEN, so the CLI is
# the reliable source. It prints: <id> has status "KernelWorkerStatus.QUEUED"
st() {
  timeout 60 $KAGGLE kernels status "$KERNEL_ID" 2>/dev/null | python3 -c "
import re, sys
raw = sys.stdin.read()
m = re.search(r'has status \"KernelWorkerStatus\.([A-Z]+)\"', raw)
if m:
    print(m.group(1))
elif re.search(r'has status \"([A-Za-z]+)\"', raw):
    print(re.search(r'has status \"([A-Za-z]+)\"', raw).group(1).upper())
else:
    print('UNPARSEABLE')
"
}

JOB_ABS="$(cd "$JOB" 2>/dev/null && pwd)" || { echo >&2 "no such job dir: $JOB"; exit 1; }
KERNEL_ID="$(python3 -c "
import json
try:
    print(json.load(open('$JOB_ABS/kernel-metadata.json'))['id'])
except Exception:
    pass
")"
SLUG="${KERNEL_ID##*/}"
[ -n "${SLUG:-}" ] || { echo >&2 "could not read kernel id"; exit 1; }

case "$MODE" in
  --status) st; exit 0 ;;
  --wait)
    echo "polling $SLUG every ${INTERVAL}s"
    waited=0
    while [ "$waited" -lt "$MAXWAIT" ]; do
      s="$(st)"; echo "$(date +%H:%M:%S) $s"
      case "$s" in
        COMPLETE) echo "COMPLETE after ${waited}s"; exit 0 ;;
        ERROR|CANCEL|FAIL*|UNPARSEABLE) echo "FAILED: $s"; exit 1 ;;
      esac
      sleep "$INTERVAL"; waited=$((waited + INTERVAL))
    done
    echo "gave up after ${MAXWAIT}s"; exit 1 ;;
esac

python3 "$(dirname "$0")/build_notebook.py" "$JOB_ABS"/*.py "$JOB_ABS"/*.ipynb >/dev/null 2>&1 || true

out="$(cd "$JOB_ABS" && timeout 900 $KAGGLE kernels push -p . \
        --accelerator "${KAGGLE_ACCEL:-NvidiaTeslaT4}" 2>&1 | tail -4)"
printf '%s\n' "$out"
case "$out" in
  *successfully\ pushed*) echo "pushed: https://www.kaggle.com/code/$KERNEL_ID" ;;
  *) echo >&2 "push was rejected; see above"; exit 1 ;;
esac

echo "polling every ${INTERVAL}s"
waited=0
while [ "$waited" -lt "$MAXWAIT" ]; do
  s="$(st)"; echo "$(date +%H:%M:%S) $s"
  case "$s" in
    COMPLETE) echo "COMPLETE after ${waited}s"; break ;;
    ERROR|CANCEL|FAIL*|UNPARSEABLE) echo "FAILED: $s"; exit 1 ;;
  esac
  sleep "$INTERVAL"; waited=$((waited + INTERVAL))
done

mkdir -p "$OUTDIR/$SLUG"
(cd "$OUTDIR/$SLUG" && timeout 900 $KAGGLE kernels output "$KERNEL_ID" -p . --force) >/dev/null 2>&1
for f in "$OUTDIR/$SLUG"/*.log; do
  [ -f "$f" ] || continue
  python3 - "$f" > "${f%.log}.txt" <<'PY' 2>/dev/null || cp "$f" "${f%.log}.txt"
import json, sys
raw = open(sys.argv[1]).read()
try:
    data = json.loads(raw)
except Exception:
    print(raw)
    raise SystemExit(0)
if isinstance(data, list):
    for chunk in data:
        d = chunk.get("data", "") if isinstance(chunk, dict) else str(chunk)
        print(d if isinstance(d, str) else json.dumps(d))
else:
    print(json.dumps(data, indent=1))
PY
  echo "log: ${f%.log}.txt"
done
ls "$OUTDIR/$SLUG"/*.json 2>/dev/null
