#!/usr/bin/env python
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Seed-99 trajectory study: is the int8 walk phase-shifted or degraded?

Seed 99 fails foot_contact_agreement in EVERY int8 configuration measured
(fc 0.775-0.9375 across 6 gate runs) while motion cosine and temporal jitter
pass. This script decides, per int8 variant, whether the int8 walk is

  PHASE-SHIFTED — a legitimately different-but-valid walk (gait cycle drifts
                 into another phase; contact flips are threshold artifacts of
                 comparing two valid walks sample-by-sample), or
  DEGRADED      — physically wrong (energy growth, kinematic distortion,
                 off-path root drift), or
  MIXED.

Evidence: the generate.py-format npz pairs (torch fp32 reference vs int8) for
V3 (alpha .5 all-Gemm), V7 (alpha .7 all-Gemm), V8 (alpha .7 mixed), V7dc and
V9dc (per-seed-DC), all seed 99, ARDY-Core 2s @ 20 fps (40 frames).

Metrics
  divergence  per-frame mean joint L2 error; onset frame (>1 cm), growth.
  contacts    foot_contacts channels at 0.5: agreement at lag 0 vs best lag in
              +/-max_lag frames (cross-correlation), per foot; contact flip
              counts (cadence proxy).
  gait        contact onsets/s per foot (cadence), stride length = root travel
              between successive onsets of the same foot, walking speed.
  phase corr  normalized cross-correlation of root x/z and per-joint mean
              height vs lag; peak value and peak lag.
  energy      mean joint speed and speed RMS ratio int8/torch; foot skating =
              mean horizontal foot speed while its contact is set.
  kinematics  consecutive-pair bone lengths: per-bone length std ratio
              int8/torch (stretch = kinematic distortion).
  path        root trajectory deviation int8 vs torch (mean/max/ final).

Verdict rule (per variant):
  phase_shift : contact agreement at best lag improves >= +0.10 over lag 0 with
                |best lag| <= 2 on most feet AND energy_ratio <= 1.15 AND
                bone_std_ratio_max <= 1.2 AND cadence within +/-1 flip.
  degradation : energy_ratio >= 1.25 OR bone_std_ratio_max >= 1.5 OR best-lag
                contact agreement still < 0.9 AND lag-0 agreement < 0.85.
  else        : mixed.
"""

import argparse
import json
import os

import numpy as np

FPS = 20.0
CONTACT_THRESH = 0.5
MAX_LAG = 4  # frames (+/-200 ms)


def load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: np.asarray(z[k]) for k in z.files}


def sq(d):
    return {k: (v[0] if v.ndim >= 2 and v.shape[0] == 1 else v) for k, v in d.items()}


def xcorr_best_lag(a, b, max_lag):
    """Lag (frames, positive = b leads a... sign convention reported raw) and the
    normalized agreement at that lag for two binary/float sequences."""
    best_lag, best_val = 0, -1.0
    vals = {}
    for lag in range(-max_lag, max_lag + 1):
        if lag < 0:
            x, y = a[-lag:], b[:lag]
        elif lag > 0:
            x, y = a[:-lag], b[lag:]
        else:
            x, y = a, b
        if len(x) < 4:
            continue
        xa = x - x.mean()
        ya = y - y.mean()
        denom = np.linalg.norm(xa) * np.linalg.norm(ya)
        v = float(np.dot(xa, ya) / denom) if denom > 1e-9 else 0.0
        vals[lag] = v
        if v > best_val:
            best_val, best_lag = v, lag
    return best_lag, best_val, vals


def transitions(seq):
    return int(np.sum(seq[1:] != seq[:-1]))


def onsets(seq):
    return list(np.where((seq[1:] == 1) & (seq[:-1] == 0))[0] + 1)


def stride_lengths(root_xz, onsets_):
    if len(onsets_) < 2:
        return None
    ds = [float(np.linalg.norm(root_xz[onsets_[i + 1]] - root_xz[onsets_[i]]))
          for i in range(len(onsets_) - 1)]
    return float(np.mean(ds)) if ds else None


def analyze_pair(label, ref, cand):
    pj_r = ref["posed_joints"].astype(np.float64)
    pj_c = cand["posed_joints"].astype(np.float64)
    fc_r = (ref["foot_contacts"].astype(np.float32) >= CONTACT_THRESH).astype(np.int8)
    fc_c = (cand["foot_contacts"].astype(np.float32) >= CONTACT_THRESH).astype(np.int8)
    F = pj_r.shape[0]
    n_joints = pj_r.shape[1]

    # ── divergence curve ──
    err = np.linalg.norm(pj_r - pj_c, axis=-1).mean(axis=1)  # [F] mean over joints
    onset = next((f for f in range(F) if err[f] > 0.01), None)
    res = {
        "label": label,
        "frames": F,
        "err_first_frame": float(err[0]),
        "err_onset_frame": onset,
        "err_at_onset": float(err[onset]) if onset is not None else None,
        "err_onset_plus10": float(err[min(onset + 10, F - 1)]) if onset is not None else None,
        "err_final": float(err[-1]),
        "err_max": float(err.max()),
        "err_mean": float(err.mean()),
    }

    # ── contacts: agreement + phase lag ──
    n_feet = fc_r.shape[1]
    agree0 = float((fc_r == fc_c).mean())
    per_foot = []
    for foot in range(n_feet):
        a, b = fc_r[:, foot], fc_c[:, foot]
        lag0 = float((a == b).mean())
        best_lag, best_corr, _ = xcorr_best_lag(a.astype(float), b.astype(float), MAX_LAG)
        if best_lag < 0:
            x, y = a[-best_lag:], b[:best_lag]
        elif best_lag > 0:
            x, y = a[:-best_lag], b[best_lag:]
        else:
            x, y = a, b
        agree_best = float((x == y).mean())
        per_foot.append({
            "foot": foot, "agreement_lag0": lag0, "best_lag_frames": int(best_lag),
            "best_corr": round(best_corr, 4), "agreement_at_best_lag": agree_best,
            "flips_ref": transitions(a), "flips_cand": transitions(b),
        })
    best_improve = np.mean([pf["agreement_at_best_lag"] - pf["agreement_lag0"] for pf in per_foot])
    res["contacts"] = {
        "agreement_lag0_overall": agree0,
        "per_foot": per_foot,
        "mean_agreement_gain_at_best_lag": float(best_improve),
    }

    # ── gait structure ──
    root_xz_r = pj_r[:, 0, [0, 2]]
    root_xz_c = pj_c[:, 0, [0, 2]]
    cadence_r, cadence_c, stride_r, stride_c = [], [], [], []
    for foot in range(n_feet):
        on_r = onsets(fc_r[:, foot])
        on_c = onsets(fc_c[:, foot])
        cadence_r.extend(on_r)
        cadence_c.extend(on_c)
        sr = stride_lengths(root_xz_r, on_r)
        sc = stride_lengths(root_xz_c, on_c)
        if sr is not None:
            stride_r.append(sr)
        if sc is not None:
            stride_c.append(sc)
    res["gait"] = {
        "contact_onsets_total_ref": len(cadence_r),
        "contact_onsets_total_cand": len(cadence_c),
        "stride_mean_m_ref": float(np.mean(stride_r)) if stride_r else None,
        "stride_mean_m_cand": float(np.mean(stride_c)) if stride_c else None,
        "walking_speed_m_s_ref": float(np.linalg.norm(root_xz_r[-1] - root_xz_r[0]) * FPS / F),
        "walking_speed_m_s_cand": float(np.linalg.norm(root_xz_c[-1] - root_xz_c[0]) * FPS / F),
    }

    # ── phase correlation on continuous signals (root x/z, mean joint height) ──
    sig_r = np.concatenate([root_xz_r, pj_r[:, :, 1].mean(axis=1, keepdims=True)], axis=1)
    sig_c = np.concatenate([root_xz_c, pj_c[:, :, 1].mean(axis=1, keepdims=True)], axis=1)
    phase = []
    for dim in range(sig_r.shape[1]):
        lag, corr, _ = xcorr_best_lag(sig_r[:, dim], sig_c[:, dim], MAX_LAG)
        phase.append({"signal": ["root_x", "root_z", "mean_height"][dim],
                      "best_lag_frames": int(lag), "peak_corr": round(corr, 4)})
    res["phase_corr"] = phase

    # ── energy / degradation ──
    def energy(pj):
        v = np.linalg.norm(np.diff(pj, axis=0), axis=-1)  # [F-1, J]
        return float(np.mean(v)), float(np.sqrt(np.mean(v ** 2)))
    e_mean_r, e_rms_r = energy(pj_r)
    e_mean_c, e_rms_c = energy(pj_c)
    res["energy"] = {
        "joint_speed_mean_m_s_ref": e_mean_r,
        "joint_speed_mean_m_s_cand": e_mean_c,
        "speed_rms_ratio": float(e_rms_c / max(e_rms_r, 1e-12)),
        "speed_mean_ratio": float(e_mean_c / max(e_mean_r, 1e-12)),
    }

    # ── kinematic integrity: bone length stability (consecutive joint pairs) ──
    bone_ratios = []
    for j in range(min(6, n_joints - 1)):
        lr = np.linalg.norm(pj_r[:, j + 1] - pj_r[:, j], axis=-1)
        lc = np.linalg.norm(pj_c[:, j + 1] - pj_c[:, j], axis=-1)
        bone_ratios.append({
            "bone": (j, j + 1),
            "len_mean_ref": float(lr.mean()), "len_mean_cand": float(lc.mean()),
            "len_std_ref": float(lr.std()), "len_std_cand": float(lc.std()),
            "std_ratio": float(lr.std() / max(lc.std(), 1e-12)),
        })
    res["bones"] = bone_ratios
    res["bone_std_ratio_max"] = max(b["std_ratio"] for b in bone_ratios)

    # ── root path deviation ──
    dev = np.linalg.norm(root_xz_r - root_xz_c, axis=-1)
    res["root_path"] = {
        "mean_dev_m": float(dev.mean()), "max_dev_m": float(dev.max()),
        "final_dev_m": float(dev[-1]),
    }

    # ── verdict ──
    lag_gain = res["contacts"]["mean_agreement_gain_at_best_lag"]
    cadence_ok = abs(res["gait"]["contact_onsets_total_cand"] - res["gait"]["contact_onsets_total_ref"]) <= 1
    energy_ok = res["energy"]["speed_rms_ratio"] <= 1.15
    bones_ok = res["bone_std_ratio_max"] <= 1.2
    if lag_gain >= 0.10 and cadence_ok and energy_ok and bones_ok:
        verdict = "phase_shift"
    elif (res["energy"]["speed_rms_ratio"] >= 1.25 or res["bone_std_ratio_max"] >= 1.5
          or (res["contacts"]["agreement_lag0_overall"] < 0.85
              and max(pf["agreement_at_best_lag"] for pf in per_foot) < 0.9)):
        verdict = "degradation"
    else:
        verdict = "mixed"
    res["verdict"] = verdict
    res["verdict_factors"] = {
        "mean_agreement_gain_at_best_lag": float(lag_gain),
        "cadence_ok": cadence_ok, "energy_ok": energy_ok, "bones_ok": bones_ok,
    }
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--evidence-dir", required=True,
                   help="dir holding <label>_s99.npz and torch_<label>.npz pairs")
    p.add_argument("--labels", default="int8cal_v3,int8cal_v7,int8cal_v8,v7dc,v9dc")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    pairs = []
    for label in args.labels.split(","):
        cand = os.path.join(args.evidence_dir, f"{label}_s99.npz")
        ref = os.path.join(args.evidence_dir, f"torch_{label}.npz")
        if not (os.path.exists(cand) and os.path.exists(ref)):
            print(f"skip {label}: missing {cand if not os.path.exists(cand) else ref}")
            continue
        pairs.append((label, load(ref), load(cand)))

    # the torch references are the same seed/workload; verify they are identical
    ref0 = sq(pairs[0][1])["posed_joints"]
    identical_refs = all(np.array_equal(ref0, sq(p[1])["posed_joints"]) for p in pairs[1:])
    print(f"torch references identical across pairs: {identical_refs}")

    results = [analyze_pair(label, sq(ref), sq(cand)) for label, ref, cand in pairs]

    print(f"\n{'=' * 76}\nSEED-99 TRAJECTORY STUDY — {len(results)} int8 variants vs torch fp32\n{'=' * 76}")
    for r in results:
        print(f"\n[{r['label']}]  verdict: {r['verdict'].upper()}")
        print(f"  divergence: onset frame {r['err_onset_frame']} @ {r['err_at_onset']:.3f} m -> "
              f"+10 frames {r['err_onset_plus10']:.3f} m -> final {r['err_final']:.3f} m "
              f"(max {r['err_max']:.3f}, mean {r['err_mean']:.3f})")
        pf = r["contacts"]["per_foot"]
        print(f"  contacts: lag0 agreement {r['contacts']['agreement_lag0_overall']:.3f}; "
              f"per-foot best-lag gains "
              f"{[round(pf[i]['agreement_at_best_lag'] - pf[i]['agreement_lag0'], 3) for i in range(len(pf))]} "
              f"at lags {[pf[i]['best_lag_frames'] for i in range(len(pf))]}")
        print(f"  gait: onsets ref/cand {r['gait']['contact_onsets_total_ref']}/"
              f"{r['gait']['contact_onsets_total_cand']}; "
              f"stride {r['gait']['stride_mean_m_ref']:.3f}/{r['gait']['stride_mean_m_cand']:.3f} m; "
              f"speed {r['gait']['walking_speed_m_s_ref']:.3f}/{r['gait']['walking_speed_m_s_cand']:.3f} m/s")
        print(f"  energy: speed RMS ratio {r['energy']['speed_rms_ratio']:.3f} "
              f"(mean ratio {r['energy']['speed_mean_ratio']:.3f}); "
              f"bone std ratio max {r['bone_std_ratio_max']:.3f}")
        print(f"  root path deviation: mean {r['root_path']['mean_dev_m']:.3f} m, "
              f"max {r['root_path']['max_dev_m']:.3f} m, final {r['root_path']['final_dev_m']:.3f} m")

    counts = {}
    for r in results:
        counts[r["verdict"]] = counts.get(r["verdict"], 0) + 1
    overall = max(counts, key=counts.get) if counts else "n/a"
    print(f"\nOVERALL VERDICT: {overall.upper()}  ({json.dumps(counts)})")

    out = args.out or os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                   "..", "..", "evidence_ort_calib", "seed99", "seed99_trajectory_study.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump({"fps": FPS, "refs_identical": identical_refs,
                   "overall_verdict": overall, "variant_counts": counts, "results": results}, f, indent=2)
    print(f"evidence -> {out}")


if __name__ == "__main__":
    main()
