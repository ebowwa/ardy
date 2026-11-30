#!/usr/bin/env python
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gate + timing driver for the calibrated static int8 denoiser (board-side).

Protocol (identical gates to the int8-dynamic trial, unchanged):
  - preflight: bc250-ardy-generate systemd unit active AND /health shows busy:false
    before every timed run (serial runs only, resident services untouched).
  - per seed: torch fp32 reference NPZ via scripts/experiments/bench_ort_board.py
    (--mode torch, 2 rounds: round 0 warmup + round 1 saved), then the candidate
    ONNX (--mode ort --onnx <q>, 3 rounds: round 0 discarded, median of rounds 1-2
    is the s/round number; round-1 output saved as NPZ).
  - identity: scripts/compare_motions.py <torch npz> <ort npz>
        --min-motion-cosine 0.995 --min-foot-contact-agreement 0.95
        --max-relative-jitter-increase 1.5
    ALL seeds must pass.
  - plus one ORT fp32 timing refresh (3 rounds) for a same-conditions baseline.

Everything is invoked through the UNCHANGED prior trial scripts; this driver only
orchestrates and summarizes.  Writes gate_summary.json into --out-dir.

Example:
    python scripts/experiments/gate_ort_calibrated.py \
        --model ARDY-Core-RP-20FPS-Horizon40 \
        --onnx ~/ort_trial_calib/ARDY-Core-RP-20FPS-Horizon40/denoiser_int8static.onnx \
        --label int8static_calib_u8a8
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.request

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BENCH = os.path.join(REPO, "scripts", "experiments", "bench_ort_board.py")
COMPARE = os.path.join(REPO, "scripts", "compare_motions.py")

GENERATE_UNIT = "bc250-ardy-generate"
HEALTH_URL = "http://127.0.0.1:9560/health"


def preflight(timeout_s: float = 180.0, min_avail_gib: float = 3.0) -> dict:
    unit = subprocess.run(
        ["systemctl", "is-active", GENERATE_UNIT], capture_output=True, text=True
    ).stdout.strip()
    deadline = time.time() + timeout_s
    health = {}
    busy = True
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(HEALTH_URL, timeout=5) as r:
                health = json.loads(r.read().decode())
            busy = bool(health.get("busy", False))
            if not busy:
                break
        except Exception as e:  # noqa: BLE001
            health = {"error": str(e)}
        time.sleep(5)
    avail = None
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                avail = int(line.split()[1]) / 1024 / 1024
                break
    state = {"unit_active": unit == "active", "busy": busy, "health": health,
             "mem_available_gib": round(avail, 2) if avail else None}
    if state["unit_active"] and busy:
        raise SystemExit(f"preflight FAILED: /generate busy for >{timeout_s}s: {health}")
    # unit inactive is also fine (nothing can collide with our timed runs; e.g. the
    # generate service may be deliberately stopped to free RAM during experiments)
    # 50 MiB grace: MemAvailable fluctuates ~50 MiB between the health poll and this
    # check; the intent (never stack on another agent's load) is preserved.
    if avail is not None and avail < min_avail_gib - 0.05:
        raise SystemExit(
            f"preflight FAILED: MemAvailable {avail:.1f} GiB < {min_avail_gib} GiB — serial "
            "experiments protocol: another agent's load is probably still running; retry later."
        )
    unit_note = "generate active+idle" if state["unit_active"] else "generate stopped (no collision possible)"
    print(f"preflight OK: {unit_note}, MemAvailable={avail:.1f}GiB "
          f"(generations_served={health.get('generations_served', 'n/a')})")
    return state


def run_bench(model, seed, rounds, mode, onnx, npz_path, label, min_avail_gib=3.0):
    preflight(min_avail_gib=min_avail_gib)
    cmd = [
        sys.executable, BENCH,
        "--model", model, "--mode", mode, "--seed", str(seed),
        "--rounds", str(rounds), "--save-npz", npz_path, "--label", label,
    ]
    if onnx:
        cmd += ["--onnx", onnx]
    print(f"\n$ {' '.join(cmd)}", flush=True)
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    sys.stdout.write(proc.stdout)
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr)
        raise SystemExit(f"bench failed (exit {proc.returncode}) for seed {seed} mode {mode}")
    m = re.search(r"s/round median=([0-9.]+) min=([0-9.]+) max=([0-9.]+)", proc.stdout)
    md5 = re.search(r"joints_md5=([0-9a-f]+)", proc.stdout)
    timing = None
    if m:
        timing = {"median": float(m.group(1)), "min": float(m.group(2)), "max": float(m.group(3))}
    return {
        "wall": round(time.time() - t0, 1),
        "timing": timing,
        "joints_md5": md5.group(1) if md5 else None,
        "npz": npz_path if os.path.exists(npz_path) else None,
    }


def squeeze_batch(npz_path):
    """compare_motions.py expects per-sample arrays (no batch dim); bench NPZs carry
    a leading singleton batch dim (1, T, ...). Squeeze axis 0 losslessly -> *_sq.npz."""
    sq_path = str(npz_path).replace(".npz", "_sq.npz")
    with np.load(npz_path, allow_pickle=False) as z:
        arrays = {}
        for k in z.files:
            a = np.asarray(z[k])
            if a.ndim >= 2 and a.shape[0] == 1:
                a = a[0]
            arrays[k] = a
    np.savez(sq_path, **arrays)
    return sq_path


def run_compare(ref_npz, cand_npz, out_json):
    ref_sq = squeeze_batch(ref_npz)
    cand_sq = squeeze_batch(cand_npz)
    cmd = [
        sys.executable, COMPARE, ref_sq, cand_sq,
        "--min-motion-cosine", "0.995",
        "--min-foot-contact-agreement", "0.95",
        "--max-relative-jitter-increase", "1.5",
        "--output", out_json,
    ]
    print(f"$ {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.stdout:
        sys.stdout.write(proc.stdout)
    if proc.stderr:
        sys.stderr.write(proc.stderr)
    if not os.path.exists(out_json):
        raise SystemExit(f"compare_motions produced no JSON (exit {proc.returncode})")
    with open(out_json) as f:
        result = json.load(f)
    result["exit_code"] = proc.returncode
    result["passed"] = bool(result.get("gate", {}).get("passed")) and proc.returncode == 0
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", required=True)
    p.add_argument("--onnx", required=True, help="candidate int8 ONNX path")
    p.add_argument("--seeds", default="1234,7,99,2025")
    p.add_argument("--prompt", default="benchmark stub prompt")
    p.add_argument("--duration", type=float, default=2.0)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--label", default="int8static")
    p.add_argument("--skip-fp32-refresh", action="store_true")
    p.add_argument("--min-avail-gib", type=float, default=3.0,
                   help="preflight MemAvailable floor GiB (default 3.0; lower ONLY when a "
                        "coordinated quiet-window guarantees no other agent will launch)")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",")]
    summary = {"model": args.model, "onnx": args.onnx, "label": args.label, "seeds": seeds,
               "duration": args.duration, "thresholds": {
                   "min_motion_cosine": 0.995,
                   "min_foot_contact_agreement": 0.95,
                   "max_relative_jitter_increase": 1.5,
               }}

    preflight_min = args.min_avail_gib
    # fp32 baseline timing refresh (same conditions, 3 rounds, round 0 discarded).
    # The folded fp32 graph is mathematically identical to the unfolded one, so
    # either file works as the baseline.
    if not args.skip_fp32_refresh:
        fp32_timing_path = os.path.join(args.out_dir, "ort_fp32_timing.json")
        here = os.path.dirname(args.onnx)
        fp32_onnx = None
        for name in ("denoiser_fp32_folded.onnx", "denoiser_fp32.onnx"):
            cand = os.path.join(here, name)
            if os.path.exists(cand):
                fp32_onnx = cand
                break
        if fp32_onnx:
            res = run_bench(args.model, seeds[0], 3, "ort", fp32_onnx,
                            os.path.join(args.out_dir, "ort_fp32_throwaway.npz"),
                            "ort_fp32_baseline", min_avail_gib=preflight_min)
            summary["ort_fp32_baseline"] = res
            with open(fp32_timing_path, "w") as f:
                json.dump(res, f, indent=2)

    per_seed = {}
    all_pass = True
    for seed in seeds:
        ref_npz = os.path.join(args.out_dir, f"torch_s{seed}.npz")
        cand_npz = os.path.join(args.out_dir, f"{args.label}_s{seed}.npz")
        torch_res = run_bench(args.model, seed, 2, "torch", None, ref_npz, "torch_fp32",
                              min_avail_gib=preflight_min)
        ort_res = run_bench(args.model, seed, 3, "ort", args.onnx, cand_npz, args.label,
                            min_avail_gib=preflight_min)
        cmp_json = os.path.join(args.out_dir, f"gate_s{seed}.json")
        cmp_res = run_compare(ref_npz, cand_npz, cmp_json)
        passed = bool(cmp_res["passed"])
        all_pass &= passed
        per_seed[seed] = {
            "torch": torch_res, "ort": ort_res, "compare": cmp_res, "gate_passed": passed,
        }
        met = cmp_res.get("metrics", {})
        print(
            f"\n== seed {seed}: gate {'PASS' if passed else 'FAIL'} | "
            f"cosine={met.get('motion_cosine')} fc_agree={met.get('foot_contact_agreement')} "
            f"jitter_ratio={met.get('relative_temporal_jitter_increase')} | "
            f"int8 s/round={ort_res['timing']['median'] if ort_res['timing'] else '?'}\n",
            flush=True,
        )

    summary["per_seed"] = per_seed
    summary["all_pass"] = all_pass
    int8_timings = [v["ort"]["timing"]["median"] for v in per_seed.values() if v["ort"]["timing"]]
    summary["int8_s_per_round_median"] = sorted(int8_timings)[len(int8_timings) // 2] if int8_timings else None
    out_path = os.path.join(args.out_dir, "gate_summary.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n{'=' * 70}\nGATE VERDICT: {'PASS' if all_pass else 'FAIL'}  "
          f"int8 median s/round={summary['int8_s_per_round_median']}  summary -> {out_path}\n{'=' * 70}")
    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
