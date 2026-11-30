#!/usr/bin/env python
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gates 3-5 for the constraint-capable ORT graph, against the LIVE server.

Modes:
  plain       run an unconstrained stream (fixed seed/prompt/chunks) and dump
              per-chunk posed_joints md5 + RTF -> plain_stream_md5.json
              (run BEFORE and AFTER the deploy; the two JSONs must match chunk
              for chunk — gate 4)
  constrained run a constrained stream with a root2d waypoint at absolute frame
              45 (total_chunks=3 -> 120 frames @ 20fps), report per-chunk
              denoiser_backend + RTF (gate 5) and the root-vs-waypoint honoring
              distance at the waypoint frame, +-2 frames nearest (gate 3,
              demo semantics: posed_joints joint 0 x/z vs the waypoint target).

Same HTTP contract as scripts/board_demo.py (the stream API).
"""

import argparse
import hashlib
import json
import os
import time
import urllib.request

import numpy as np

ENGINE = "http://127.0.0.1:9560"


def http_json(url, payload=None, timeout=600):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def md5(arr):
    return hashlib.md5(np.ascontiguousarray(arr).tobytes()).hexdigest()[:12]


def run_stream(prompt, seed, total_chunks, constraints=None, cfg_weight_cstr=None):
    start = http_json(f"{ENGINE}/stream/start", {
        "prompt": prompt, "seed": seed, "total_chunks": total_chunks,
        **({"constraints": constraints, "cfg_weight_cstr": cfg_weight_cstr} if constraints else {}),
    })
    sid = start["session_id"]
    chunks = []
    rtfs, backends, timings = [], [], []
    try:
        while True:
            nxt = http_json(f"{ENGINE}/stream/next", {"session_id": sid})
            joints = np.load(nxt["chunk_npz_path"], allow_pickle=True)["posed_joints"]
            chunks.append(joints)
            rtfs.append(nxt["real_time_factor"])
            backends.append(nxt["timings"]["denoiser_backend"])
            timings.append(nxt["timings"])
            if nxt["chunk_index"] >= nxt["total_chunks"]:
                break
    finally:
        try:
            http_json(f"{ENGINE}/stream/stop", {"session_id": sid})
        except Exception:
            pass
    return start, chunks, rtfs, backends, timings


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("mode", choices=("plain", "constrained"))
    p.add_argument("--prompt", default="benchmark stub prompt")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--total-chunks", type=int, default=3)
    p.add_argument("--waypoint-frame", type=int, default=45)
    p.add_argument("--waypoint", default="1.2,0.6", help="x,z meters for the waypoint")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    if args.mode == "plain":
        start, chunks, rtfs, backends, timings = run_stream(args.prompt, args.seed, args.total_chunks)
        rows = [{"chunk": i + 1, "md5": md5(c), "rtf": r, "backend": b} for i, (c, r, b) in
                enumerate(zip(chunks, rtfs, backends))]
        out = args.out or os.path.expanduser("~/ort_trial/plain_stream_md5.json")
        with open(out, "w") as f:
            json.dump({"mode": "plain", "seed": args.seed, "total_chunks": args.total_chunks,
                       "chunk_frames": start["chunk_frames"], "fps": start["fps"], "rows": rows,
                       "rtfs": rtfs}, f, indent=2)
        print(json.dumps(rows, indent=2))
        print(f"plain RTFs: {rtfs}")
        print(f"evidence -> {out}")
        return

    # constrained mode
    x, z = [float(v) for v in args.waypoint.split(",")]
    f_wp = args.waypoint_frame
    constraints = [{"type": "root2d", "frame_indices": [f_wp], "smooth_root_2d": [[x, z]]}]
    start, chunks, rtfs, backends, timings = run_stream(
        args.prompt, args.seed, args.total_chunks, constraints=constraints,
        cfg_weight_cstr=2.0)
    all_joints = np.concatenate(chunks, axis=0)  # [total_frames, J, 3]
    honoring = None
    if f_wp < all_joints.shape[0]:
        root = all_joints[f_wp, 0, :]
        exact = float(np.hypot(root[0] - x, root[2] - z))
        lo, hi = max(0, f_wp - 2), min(all_joints.shape[0], f_wp + 3)
        near = all_joints[lo:hi, 0, :]
        nearest = float(np.min(np.hypot(near[:, 0] - x, near[:, 2] - z)))
        honoring = {"frame": f_wp, "exact_m": exact, "nearest_in_f2_m": nearest,
                    "waypoint": [x, z], "pass_015": exact <= 0.15 or nearest <= 0.15}
    out = args.out or os.path.expanduser("~/ort_trial/constrained_stream.json")
    result = {
        "mode": "constrained", "seed": args.seed, "total_chunks": args.total_chunks,
        "chunk_frames": start["chunk_frames"], "fps": start["fps"],
        "waypoint_frame": f_wp, "honoring": honoring,
        "rows": [{"chunk": i + 1, "md5": md5(c), "rtf": r, "backend": b,
                  "window_s": t["window_s"]} for i, (c, r, b, t) in
                 enumerate(zip(chunks, rtfs, backends, timings))],
        "rtfs": rtfs, "backends": backends,
    }
    with open(out, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result["rows"], indent=2))
    print(f"constrained RTFs: {rtfs}  backends: {backends}")
    print(f"honoring: {json.dumps(honoring)}")
    print(f"evidence -> {out}")


if __name__ == "__main__":
    main()
