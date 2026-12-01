# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""stream_quality_review.py -- do streamed chunks have WORSE physical artifacts than one-shot output?

The fc metric used so far (foot_contact_agreement vs one-shot) is one-sided: it only says
stream and one-shot PREDICT the same contacts. This review measures the physical artifacts
themselves on matched pairs (same prompt+seed, Core model, resident generate_server):

  one-shot (uncropped /generate)  vs  3-chunk stream  vs  30-chunk stream

Metrics per pair:
  - foot sliding: mean foot-joint displacement per frame while BOTH adjacent frames predict
    contact, computed independently for EACH side (ardy.evaluation._contact_sliding via
    compare_motions with --foot-joint-indices semantics), so streamed vs one-shot is a
    direct comparison of artifact levels, not just agreement.
  - temporal jitter: RMS of the 3rd-order joint difference (compare_motions).
  - seam-localized artifacts: per-frame foot velocity at chunk-boundary deltas
    (indices 39+40k) vs interior deltas, overall and contact-masked (skating exactly at
    seams), with the matched one-shot evaluated at the SAME indices as the control (its
    frames have no chunk structure, so any seam excess in the stream that the one-shot
    does not also show is stream-attributable). Compounding with stream length is checked
    by regressing per-seam excess against seam index (chunk 3 vs chunk 25 seams).

Foot joint indices are derived from the skeleton, not hardcoded: contact channels are
[L heel, L toe, R heel, R toe] = left_foot_joint_idx + right_foot_joint_idx
(motion_rep/feet.py foot_detect_from_pos_and_vel); CoreSkeleton27 bone order gives
LeftFoot=25, LeftToeBase=26, RightFoot=21, RightToeBase=22.

Modes (board-side; resident server on 127.0.0.1:9560; serial protocol asserts MemAvailable):
  collect --root DIR --seeds 1234,7,42,99 [--prompt ...]
      Per seed: 6s one-shot (uncropped), 3-chunk stream, 30-chunk stream, 60s one-shot
      (uncropped). Saves renamed npz copies + concat under <root>/seed<seed>/.
  analyze --root DIR --seeds 1234,7,42,99
      Concatenates streams, runs the metric battery, writes <root>/seed<seed>/analysis.json
      and an aggregate <root>/analysis_summary.json.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/user/ardy")
sys.path.insert(0, "/home/user/ardy/scripts")

from ardy.evaluation import _contact_sliding, _jerk_rms, compare_motions  # noqa: E402
from ardy.skeleton.definitions import CoreSkeleton27  # noqa: E402
from verify_stream_tail import (  # noqa: E402
    concat_session,
    get,
    mem_available_gib,
    post,
    server_pid,
    server_rss_gib,
)

DEFAULT_PROMPT = "A person walks forward."
SEAM_FRAME = 39  # first ARDY seam: delta index between chunk 1's last and chunk 2's first frame
CHUNK_FRAMES = 40


def foot_joint_indices() -> list[int]:
    skel = CoreSkeleton27()
    idx = list(skel.left_foot_joint_idx) + list(skel.right_foot_joint_idx)
    assert idx == [25, 26, 21, 22], f"unexpected Core foot joint indices: {idx}"
    return idx


def load_npz(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        return {k: np.asarray(data[k]) for k in data.files}


def standalone_artifacts(npz: dict, foot_idx: list[int], contact_threshold: float) -> dict:
    """Absolute artifact levels of ONE motion (no reference needed)."""
    joints = np.asarray(npz["posed_joints"], dtype=np.float64)
    contacts = np.asarray(npz["foot_contacts"], dtype=np.float64)
    sliding = _contact_sliding(joints, contacts, foot_idx, contact_threshold)
    # contact-masked velocity per foot channel (mm/frame), the skating signal itself
    feet = joints[:, foot_idx, :]
    disp = np.linalg.norm(np.diff(feet, axis=0), axis=-1)  # [T-1, 4]
    in_contact = (
        (contacts[:-1] >= contact_threshold) & (contacts[1:] >= contact_threshold)
    )
    all_vel_mm = disp.mean(axis=-1) * 1000.0
    contact_vel_mm = disp[in_contact].mean(axis=-1) * 1000.0 if in_contact.any() else np.array([0.0])
    return {
        "foot_sliding_m_per_frame": float(sliding),
        "foot_sliding_mm_per_frame": float(sliding * 1000.0),
        "temporal_jitter_rms": _jerk_rms(joints),
        "contact_frame_fraction": float(in_contact.mean()),
        "foot_velocity_mm_per_frame": {
            "mean": float(all_vel_mm.mean()),
            "median": float(np.median(all_vel_mm)),
            "p95": float(np.percentile(all_vel_mm, 95)),
            "max": float(all_vel_mm.max()),
            "contact_masked_mean": float(contact_vel_mm.mean()),
        },
    }


def seam_analysis(npz: dict, foot_idx: list[int], n_chunks: int, contact_threshold: float,
                  control: dict | None = None) -> dict:
    """Foot velocity at chunk-boundary deltas vs interior deltas; control = same indices
    evaluated on the matched ONE-SHOT (no chunk structure)."""
    joints = np.asarray(npz["posed_joints"], dtype=np.float64)
    contacts = np.asarray(npz["foot_contacts"], dtype=np.float64)
    n = joints.shape[0]
    feet = joints[:, foot_idx, :]
    disp = np.linalg.norm(np.diff(feet, axis=0), axis=-1).mean(axis=-1) * 1000.0  # mm/frame
    seam_idx = [k * CHUNK_FRAMES - 1 for k in range(1, n_chunks)]  # delta index at each seam
    seam_idx = [i for i in seam_idx if 0 <= i < len(disp)]
    interior_mask = np.ones(len(disp), dtype=bool)
    interior_mask[seam_idx] = False

    in_contact = (contacts[:-1] >= contact_threshold) & (contacts[1:] >= contact_threshold)
    # per-seam contact-masked velocity: fraction of the 4 channels in contact at the seam
    feet_disp_per_ch = np.linalg.norm(np.diff(feet, axis=0), axis=-1) * 1000.0  # [T-1, 4]
    seam_rows = []
    for i in seam_idx:
        row = {
            "delta_index": i,
            "foot_velocity_mm": float(disp[i]),
            "channels_in_contact": int(in_contact[i].sum()),
        }
        if in_contact[i].any():
            row["contact_velocity_mm"] = float(feet_disp_per_ch[i][in_contact[i]].mean())
        seam_rows.append(row)
    interior_contact = in_contact & interior_mask[:, None]
    interior_contact_vel = float(feet_disp_per_ch[interior_contact].mean()) if interior_contact.any() else 0.0
    seam_contact_vel = float(feet_disp_per_ch[in_contact & ~interior_mask[:, None]].mean()) \
        if (in_contact & ~interior_mask[:, None]).any() else 0.0

    interior_vel = disp[interior_mask]
    seam_vel = disp[seam_idx]
    result = {
        "n_seams": len(seam_idx),
        "interior_velocity_mm": {
            "mean": float(interior_vel.mean()),
            "median": float(np.median(interior_vel)),
            "p95": float(np.percentile(interior_vel, 95)),
            "max": float(interior_vel.max()),
        },
        "seam_velocity_mm": {
            "mean": float(seam_vel.mean()),
            "median": float(np.median(seam_vel)),
            "max": float(seam_vel.max()),
        },
        "contact_masked_velocity_mm": {
            "interior": interior_contact_vel,
            "at_seams": seam_contact_vel,
            "excess_at_seams": seam_contact_vel - interior_contact_vel,
        },
        "seams_over_interior_p95": [
            {"delta_index": i, "foot_velocity_mm": float(disp[i]),
             "ratio_vs_interior_p95": float(disp[i] / max(np.percentile(interior_vel, 95), 1e-9))}
            for i in seam_idx if disp[i] > np.percentile(interior_vel, 95)
        ],
        "rows": seam_rows,
    }
    if control is not None:
        cdisp = control["disp_mm"]
        cseam = np.array([cdisp[i] for i in seam_idx if i < len(cdisp)])
        cinterior = np.delete(cdisp, [i for i in seam_idx if i < len(cdisp)])
        result["control_one_shot_same_indices"] = {
            "seam_velocity_mm_mean": float(cseam.mean()),
            "interior_velocity_mm_mean": float(cinterior.mean()),
            "seam_excess_mm": float(cseam.mean() - cinterior.mean()),
        }
        result["stream_attributable_seam_excess_mm"] = {
            "overall": (seam_vel.mean() - interior_vel.mean())
            - (cseam.mean() - cinterior.mean()),
        }
    return result


def compounding_check(npz: dict, foot_idx: list[int], contact_threshold: float) -> dict:
    """Does the seam artifact compound with stream length? Regress per-seam foot velocity
    (and per-seam excess vs the local interior median) against seam index."""
    joints = np.asarray(npz["posed_joints"], dtype=np.float64)
    feet = joints[:, foot_idx, :]
    disp = np.linalg.norm(np.diff(feet, axis=0), axis=-1).mean(axis=-1) * 1000.0
    seam_idx = [k * CHUNK_FRAMES - 1 for k in range(1, joints.shape[0] // CHUNK_FRAMES)]
    seam_idx = [i for i in seam_idx if 0 <= i < len(disp)]
    ys, xs, local_excess = [], [], []
    for i in seam_idx:
        lo, hi = max(0, i - 40), min(len(disp), i + 40)
        window = np.delete(disp[lo:hi], i - lo)
        ys.append(disp[i])
        xs.append(i)
        local_excess.append(disp[i] - np.median(window))
    slope_v, intercept_v = (float(v) for v in np.polyfit(xs, ys, 1))
    slope_e, _ = (float(v) for v in np.polyfit(xs, local_excess, 1))
    pick = {3: None, 25: None}
    for i, y, e in zip(xs, ys, local_excess):
        chunk = (i + 1) // CHUNK_FRAMES  # seam after this chunk
        if chunk in pick:
            pick[chunk] = {"delta_index": i, "velocity_mm": y, "local_excess_mm": e}
    return {
        "velocity_slope_mm_per_seam": slope_v,
        "local_excess_slope_mm_per_seam": slope_e,
        "chunk3_seam": pick[3],
        "chunk25_seam": pick[25],
    }


def cmd_collect(args: argparse.Namespace) -> int:
    prompt = args.prompt
    foot_idx = foot_joint_indices()  # sanity-check the skeleton mapping early
    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    min_avail = args.min_avail_gib
    seeds = [int(s) for s in args.seeds.split(",")]
    summary = {"prompt": prompt, "seeds": seeds, "foot_joint_indices": foot_idx, "per_seed": {}}
    for seed in seeds:
        sdir = root / f"seed{seed:05d}"
        sdir.mkdir(parents=True, exist_ok=True)
        if (sdir / "collect.json").exists():
            print(f"seed {seed}: already collected, skipping", flush=True)
            continue
        rows = {}
        health = get("/health")
        if health.get("busy"):
            print(json.dumps({"error": "server busy; wait for busy:false"}))
            return 2
        if mem_available_gib() < min_avail:
            print(json.dumps({"error": "MemAvailable below assert",
                              "gib": round(mem_available_gib(), 2), "required": min_avail}))
            return 2
        rss0 = server_rss_gib(server_pid())

        # 1) one-shot 6s (uncropped)
        r = post("/generate", {"prompt": prompt, "duration": 6.0, "seed": seed})
        shutil.copy(r["npz_path"], sdir / "oneshot6.npz")
        rows["oneshot6"] = {"total_s": r["timings"]["total_s"], "md5": r["joints_md5"]}
        print(f"seed {seed}: oneshot6 done {r['timings']['total_s']}s", flush=True)

        # 2) 3-chunk stream (total_chunks must be explicit: sessions default to 12)
        st = post("/stream/start", {"prompt": prompt, "seed": seed, "total_chunks": 3})
        for _ in range(3):
            post("/stream/next", {"session_id": st["session_id"]})
        post("/stream/stop", {"session_id": st["session_id"]})
        src = Path(f"/home/user/ardy-out/{st['session_id']}")
        shutil.copytree(src, sdir / "stream3", dirs_exist_ok=True)
        rows["stream3"] = {"chunks": 3}
        print(f"seed {seed}: stream3 done", flush=True)

        # 3) 30-chunk stream
        st = post("/stream/start", {"prompt": prompt, "seed": seed, "total_chunks": 30})
        for _ in range(30):
            post("/stream/next", {"session_id": st["session_id"]})
        post("/stream/stop", {"session_id": st["session_id"]})
        src = Path(f"/home/user/ardy-out/{st['session_id']}")
        shutil.copytree(src, sdir / "stream30", dirs_exist_ok=True)
        rows["stream30"] = {"chunks": 30}
        print(f"seed {seed}: stream30 done", flush=True)

        # 4) one-shot 60s (uncropped) -- the long reference
        r = post("/generate", {"prompt": prompt, "duration": 60.0, "seed": seed})
        shutil.copy(r["npz_path"], sdir / "oneshot60.npz")
        rows["oneshot60"] = {"total_s": r["timings"]["total_s"], "md5": r["joints_md5"]}
        print(f"seed {seed}: oneshot60 done {r['timings']['total_s']}s", flush=True)
        rows["server_rss_gib"] = {"before": round(rss0, 3), "after": round(server_rss_gib(server_pid()), 3)}
        summary["per_seed"][seed] = rows
        (sdir / "collect.json").write_text(json.dumps(rows, indent=2) + "\n")
    (root / "collect_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


def cmd_analyze(args: argparse.Namespace) -> int:
    foot_idx = foot_joint_indices()
    root = Path(args.root)
    seeds = [int(s) for s in args.seeds.split(",")]
    th = args.contact_threshold
    aggregate = {"foot_joint_indices": foot_idx, "contact_threshold": th, "per_seed": {}}
    for seed in seeds:
        sdir = root / f"seed{seed:05d}"
        stream3 = concat_session(sdir / "stream3", sdir / "stream3.npz")
        stream30 = concat_session(sdir / "stream30", sdir / "stream30.npz")
        os6 = load_npz(sdir / "oneshot6.npz")
        os60 = load_npz(sdir / "oneshot60.npz")
        st3 = load_npz(sdir / "stream3.npz")
        st30 = load_npz(sdir / "stream30.npz")

        pair6 = compare_motions(os6, st3, foot_joint_indices=foot_idx, contact_threshold=th)
        pair60 = compare_motions(os60, st30, foot_joint_indices=foot_idx, contact_threshold=th)
        result = {
            "prompt_file": str(sdir),
            "standalone": {
                "oneshot6": standalone_artifacts(os6, foot_idx, th),
                "stream3": standalone_artifacts(st3, foot_idx, th),
                "oneshot60": standalone_artifacts(os60, foot_idx, th),
                "stream30": standalone_artifacts(st30, foot_idx, th),
            },
            "pair_6s": {"compare_motions": pair6},
            "pair_60s": {"compare_motions": pair60},
            "seams_3chunk": seam_analysis(st3, foot_idx, 3, th,
                                          control={"disp_mm": _disp_mm(os6, foot_idx)}),
            "seams_30chunk": seam_analysis(st30, foot_idx, 30, th,
                                           control={"disp_mm": _disp_mm(os60, foot_idx)}),
            "compounding_30chunk": compounding_check(st30, foot_idx, th),
        }
        (sdir / "analysis.json").write_text(json.dumps(result, indent=2) + "\n")
        aggregate["per_seed"][seed] = _aggregate_seed(result)
        print(f"seed {seed}: analysis written", flush=True)
    (root / "analysis_summary.json").write_text(json.dumps(aggregate, indent=2) + "\n")
    print(json.dumps(aggregate, indent=2))
    return 0


def _disp_mm(npz: dict, foot_idx: list[int]) -> np.ndarray:
    joints = np.asarray(npz["posed_joints"], dtype=np.float64)
    feet = joints[:, foot_idx, :]
    return np.linalg.norm(np.diff(feet, axis=0), axis=-1).mean(axis=-1) * 1000.0


def _aggregate_seed(result: dict) -> dict:
    """Flatten the numbers the verdict needs."""
    sa = result["standalone"]
    agg = {}
    for name in ("oneshot6", "stream3", "oneshot60", "stream30"):
        s = sa[name]
        agg[name] = {
            "foot_sliding_mm_per_frame": s["foot_sliding_mm_per_frame"],
            "temporal_jitter_rms": s["temporal_jitter_rms"],
            "contact_masked_foot_velocity_mm": s["foot_velocity_mm_per_frame"]["contact_masked_mean"],
        }
    for pair in ("pair_6s", "pair_60s"):
        m = result[pair]["compare_motions"]
        agg[pair] = {
            "motion_cosine": m["motion_cosine"],
            "foot_contact_agreement": m.get("foot_contact_agreement"),
            "added_foot_sliding_mm_per_frame": m.get("added_foot_sliding_m_per_frame", 0.0) * 1000.0,
            "relative_temporal_jitter_increase": m["relative_temporal_jitter_increase"],
        }
    for name in ("seams_3chunk", "seams_30chunk"):
        s = result[name]
        agg[name] = {
            "interior_mean_mm": s["interior_velocity_mm"]["mean"],
            "seam_mean_mm": s["seam_velocity_mm"]["mean"],
            "contact_masked_excess_at_seams_mm": s["contact_masked_velocity_mm"]["excess_at_seams"],
            "stream_attributable_excess_mm": s.get("stream_attributable_seam_excess_mm", {}).get("overall"),
            "seams_over_interior_p95": len(s["seams_over_interior_p95"]),
        }
    c = result["compounding_30chunk"]
    agg["compounding"] = {
        "velocity_slope_mm_per_seam": c["velocity_slope_mm_per_seam"],
        "local_excess_slope_mm_per_seam": c["local_excess_slope_mm_per_seam"],
        "chunk3_seam": c["chunk3_seam"],
        "chunk25_seam": c["chunk25_seam"],
    }
    return agg


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("collect")
    p.add_argument("--root", default="/home/user/stream_quality")
    p.add_argument("--seeds", default="1234,7,42,99")
    p.add_argument("--prompt", default=DEFAULT_PROMPT)
    p.add_argument("--min-avail-gib", type=float, default=2.0)  # serial-protocol assert; run may lower it with the measured value recorded
    p.set_defaults(func=cmd_collect)
    p = sub.add_parser("analyze")
    p.add_argument("--root", default="/home/user/stream_quality")
    p.add_argument("--seeds", default="1234,7,42,99")
    p.add_argument("--contact-threshold", type=float, default=0.5)
    p.set_defaults(func=cmd_analyze)
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
