#!/bin/bash
# Judge driver v2: 45-call segments gated by a 1-call probe.
# Measured 2026-11-14: the provider returns HTTP 429 in sustained windows;
# burning a 45-call segment into a 429 wall wastes quota and extends the
# limit. So: probe with ONE cheap call; only run a segment when the probe
# succeeds. Failed probes wait 180s (gentle: 1 call / 3 min).
cd "$(cd "$(dirname "$0")/../.." && pwd)" || exit 1
PROC="training/data/processed"
LOG="$PROC/judge_driver.log"

state() {
  python3 - <<'EOF'
import json
try:
    r = json.load(open("training/data/processed/judge_report.json"))
    print(f"{r['n_judged']}/{r['n_trajectories']} cov={r['coverage']} "
          f"s3={r['stage3_accepted']} s4={r['stage4_retained']} "
          f"status={r['status']}")
except Exception as e:
    print("ERR", e)
EOF
}

probe_ok() {
  rm -f /tmp/judge_probe.json
  timeout 100 z-ai chat -p "Reply with exactly: OK" -s "probe" \
    -o /tmp/judge_probe.json >/dev/null 2>&1
  [ -s /tmp/judge_probe.json ] && python3 -c "
import json,sys
d=json.load(open('/tmp/judge_probe.json'))
sys.exit(0 if d.get('choices') else 1)" 2>/dev/null
}

echo "[driver $(date -u '+%m-%d %H:%M:%S')] v2 START state=[$(state)]" >> "$LOG"
for seg in $(seq 1 400); do
  st=$(state)
  case "$st" in
    ERR*) echo "[driver $(date -u '+%m-%d %H:%M:%S')] state error: $st" >> "$LOG"; sleep 30; continue;;
  esac
  nj=$(echo "$st" | cut -d/ -f1)
  nt=$(echo "$st" | cut -d/ -f2 | cut -d' ' -f1)
  if [ "$nj" -ge "$nt" ] 2>/dev/null; then
    echo "[driver $(date -u '+%m-%d %H:%M:%S')] DONE seg=$seg state=[$st]" >> "$LOG"
    break
  fi
  # probe gate — never start a segment into a 429 wall
  tries=0
  until probe_ok; do
    tries=$((tries+1))
    echo "[driver $(date -u '+%m-%d %H:%M:%S')] seg=$seg probe FAIL #$tries state=[$st] — wait 180s" >> "$LOG"
    sleep 180
  done
  echo "[driver $(date -u '+%m-%d %H:%M:%S')] seg=$seg probe ok — running segment state=[$st]" >> "$LOG"
  timeout 590 python3 -m training.pipeline.judge --max-calls 45 >> "$LOG" 2>&1
  rc=$?
  before=$nj
  after=$(state | cut -d/ -f1)
  echo "[driver $(date -u '+%m-%d %H:%M:%S')] seg=$seg exit=$rc $before->$after" >> "$LOG"
  if [ "$rc" -eq 0 ]; then
    nj2=$(state | cut -d/ -f1); nt2=$(state | cut -d/ -f2 | cut -d' ' -f1)
    if [ "$nj2" -ge "$nt2" ] 2>/dev/null; then
      echo "[driver $(date -u '+%m-%d %H:%M:%S')] DONE (full pass) state=[$(state)]" >> "$LOG"
      break
    fi
    sleep 120
  elif [ "$rc" -eq 3 ]; then
    if [ "$after" -gt "$before" ] 2>/dev/null; then sleep 45; else sleep 240; fi
  elif [ "$rc" -eq 2 ]; then
    echo "[driver] NO BACKEND — aborting" >> "$LOG"; break
  else
    sleep 120
  fi
done
echo "[driver $(date -u '+%m-%d %H:%M:%S')] EXIT state=[$(state)]" >> "$LOG"
