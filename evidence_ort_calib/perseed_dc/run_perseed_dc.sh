#!/bin/bash
# Per-seed DC calibration hygiene: one calibration set PER GATE SEED (feeds + fold
# absmax from that seed alone), then V7-like (alpha .7 all-Gemm) and V9-like
# (alpha .8 qkv+linear1+linear2) variants per seed, each seed gated against its
# own model. Strict gates: cos>=0.995, fc>=0.95, jit<=1.5 (gate_ort_calibrated.py).
set -u
M=ARDY-Core-RP-20FPS-Horizon40
CP=~/ardy-checkpoints
BASE=~/ort_trial_calib/contact_aware/perseed_dc
PY=~/ardy-venv/bin/python
SEEDS="1234 7 99 2025"
wait_ram () {
  local need=$1
  while true; do
    a=$(awk "/MemAvailable/ {print int(\$2/1024)}" /proc/meminfo)
    if [ "$a" -ge "$need" ]; then break; fi
    sleep 45
  done
}

for S in $SEEDS; do
  wait_ram 2500
  echo "[$(date +%H:%M:%S)] calibrate seed $S (single-seed feeds)"
  cd ~/ardy && $PY scripts/experiments/export_denoiser_ort_calibrated.py calibrate \
    --model $M --checkpoints-dir $CP --seeds $S --duration 2.0 \
    --out-dir $BASE/calib_s$S > $BASE/calib_s$S.log 2>&1
  echo "[$(date +%H:%M:%S)] calibrate seed $S exit=$?"
  for V in v7 v9; do
    A=0.7; EXTRA=""
    if [ $V = v9 ]; then A=0.8; EXTRA="--include-only-sites qkv|linear1|linear2"; fi
    mkdir -p $BASE/${V}_s$S
    cp $BASE/calib_s$S/calib_stats.json $BASE/calib_s$S/calib_channel_absmax.npz $BASE/${V}_s$S/
    cp -r $BASE/calib_s$S/calib_feeds $BASE/${V}_s$S/calib_feeds
    wait_ram 2500
    echo "[$(date +%H:%M:%S)] quantize $V seed $S (alpha $A)"
    cd ~/ardy && $PY scripts/experiments/export_denoiser_ort_calibrated.py quantize \
      --model $M --checkpoints-dir $CP --alpha $A --act uint8 $EXTRA \
      --out-dir $BASE/${V}_s$S --suffix denoiser_${V}dc.onnx \
      > $BASE/quant_${V}_s$S.log 2>&1
    echo "[$(date +%H:%M:%S)] quantize $V seed $S exit=$?"
  done
done
for S in $SEEDS; do
  for V in v7 v9; do
    wait_ram 3000
    echo "[$(date +%H:%M:%S)] gate $V seed $S"
    cd ~/ardy && $PY scripts/experiments/gate_ort_calibrated.py \
      --model $M --checkpoints-dir $CP \
      --onnx $BASE/${V}_s$S/denoiser_${V}dc.onnx \
      --out-dir $BASE/gate_${V}_s$S --label ${V}dc --seeds $S \
      --skip-fp32-refresh > $BASE/gate_${V}_s$S.log 2>&1
    echo "[$(date +%H:%M:%S)] gate $V seed $S exit=$?"
  done
done
$PY - <<PYEOF
import glob, json, os, re
rows = []
for p in sorted(glob.glob(os.path.expanduser("~/ort_trial_calib/contact_aware/perseed_dc/gate_*/gate_s*.json"))):
    r = json.load(open(p))
    m = r.get("metrics", {})
    mm = re.search(r"gate_(v[0-9]+)_s([0-9]+)/gate_s[0-9]+\.json", p)
    rows.append({"variant": mm.group(1) if mm else "?", "seed": int(mm.group(2)) if mm else -1,
                 "motion_cosine": m.get("motion_cosine"),
                 "foot_contact_agreement": m.get("foot_contact_agreement"),
                 "relative_temporal_jitter_increase": m.get("relative_temporal_jitter_increase"),
                 "passed": bool(r.get("gate", {}).get("passed"))})
out = os.path.expanduser("~/ort_trial_calib/contact_aware/perseed_dc/perseed_dc_summary.json")
json.dump({"rows": rows}, open(out, "w"), indent=2)
print("summary ->", out)
print(json.dumps(rows, indent=2))
PYEOF
echo "[$(date +%H:%M:%S)] ALL DONE"
