#!/bin/bash
# chain_contact_aware.sh — contact-channel-aware attribution chain (serial protocol).
# Waits for board headroom (busy:false AND >= 2.6 GiB MemAvailable) before each heavy
# phase; runs delta -> sensitivity -> select; all output under contact_aware/.
set -u
cd ~/ardy || exit 1
VENV=~/ardy-venv/bin/python
MODEL=ARDY-Core-RP-20FPS-Horizon40
OUT=~/ort_trial_calib/$MODEL/contact_aware
mkdir -p "$OUT"
log() { echo "$(date -u '+%F %T') $*" >> "$OUT/chain.log"; }

wait_headroom() {
  # Per-phase MemAvailable bar (MiB) + busy:false (serial protocol). Diagnostic
  # phases are untimed and self-limit to ~1.5 GiB RSS; timed gate runs keep the
  # standard 3 GiB preflight inside gate_ort_calibrated.py.
  NEED=$1
  while true; do
    BUSY=$(curl -s --max-time 5 http://127.0.0.1:9560/health | grep -c '"busy": false')
    AV_MB=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
    log "wait_headroom: need=${NEED}MiB busy_false_lines=$BUSY avail=${AV_MB}MiB"
    if [ "$BUSY" -ge 1 ] && [ "$AV_MB" -ge "$NEED" ]; then
      break
    fi
    sleep 120
  done
}

log "chain start (pid $$)"
wait_headroom 2000
for attempt in 1 2 3 4 5; do
  wait_headroom 2000
  log "delta phase attempt $attempt starting"
  $VENV scripts/experiments/attrib_contact_sensitivity.py delta --model $MODEL --out-dir "$OUT" \
    >> "$OUT/delta.log" 2>&1
  RC=$?
  log "delta exit=$RC"
  [ "$RC" -eq 0 ] && break
  sleep 60
done

for attempt in 1 2 3 4 5; do
  wait_headroom 2300
  log "sensitivity phase attempt $attempt starting"
  $VENV scripts/experiments/attrib_contact_sensitivity.py sensitivity --model $MODEL --out-dir "$OUT" \
    >> "$OUT/sensitivity.log" 2>&1
  RC=$?
  log "sensitivity exit=$RC"
  [ "$RC" -eq 0 ] && break
  sleep 60
done

if [ -f "$OUT/delta_per_channel.npz" ] && [ -f "$OUT/contact_sensitivity.npz" ]; then
  $VENV scripts/experiments/attrib_contact_sensitivity.py select --model $MODEL --out-dir "$OUT" \
    >> "$OUT/select.log" 2>&1
  log "select exit=$?"
else
  log "select skipped (missing inputs)"
fi
log "CHAIN-DONE"
