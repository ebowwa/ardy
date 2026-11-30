# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""verify_stream_tail.py -- board-side verification driver for tail-only stream decode.

Runs against the resident generate_server (127.0.0.1:9560) and provides the
measurements the tail-decode gate needs:

  stream <chunks> <seed> <prompt...> [--crop N] [--steps N] [--tag TAG]
      Chunk-boundary serial stream: per-chunk RTF / decode_s / decode window,
      server RSS before/mid/after, MemAvailable assert (>= --min-avail-gib,
      default 3) before the first chunk, JSON summary at --summary PATH.
      Determinism: rerunning with the same seed must reproduce chunk md5s.
  oneshot <duration_s> <seed> <prompt...> [--crop N] [--steps N] [--out PATH]
      One POST /generate (crop_history_frames forwarded when --crop given).
  concat <session_dir> <out.npz>
      Concatenate chunk_XXXX.npz files into one generate.py-style motion npz
      (frame arrays joined on axis 0; scalars copied).
  compare <reference.npz> <candidate.npz>
      ardy.evaluation.compare_motions metrics as JSON.
  continuity <session_dir> [--seam-frame N]
      Chunk-boundary continuity on the concatenated stream: frame-to-frame
      delta at each chunk boundary vs the median intra-frame delta
      (gate: <= ~2x except the known ARDY seam at --seam-frame, default 39).

Serial protocol honored: the stream mode refuses to run when MemAvailable is
below the assert, and prints free/RSS context with every summary.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

HOST = "127.0.0.1"
PORT = 9560
BASE = f"http://{HOST}:{PORT}"
GIB = 1024**3


def post(path: str, payload: dict) -> dict:
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=1800) as resp:
        return json.loads(resp.read())


def get(path: str) -> dict:
    with urllib.request.urlopen(BASE + path, timeout=30) as resp:
        return json.loads(resp.read())


def mem_available_gib() -> float:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024 / GIB
    return -1.0


def server_pid() -> int:
    out = subprocess.run(
        ["pgrep", "-f", "scripts/generate_server.py"], capture_output=True, text=True
    ).stdout.split()
    pids = [int(p) for p in out]
    if not pids:
        raise RuntimeError("generate_server.py process not found")
    return pids[0]


def server_rss_gib(pid: int) -> float:
    with open(f"/proc/{pid}/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024 / GIB
    return -1.0


def cmd_stream(args: argparse.Namespace) -> int:
    prompt = " ".join(args.prompt)
    health = get("/health")
    if health.get("busy"):
        print(json.dumps({"error": "generate server busy; serial protocol says wait"}))
        return 2
    avail = mem_available_gib()
    if avail < args.min_avail_gib:
        print(json.dumps({
            "error": "MemAvailable below assert",
            "mem_available_gib": round(avail, 2),
            "required_gib": args.min_avail_gib,
        }))
        return 2
    pid = server_pid()
    rss_before = server_rss_gib(pid)

    start = post("/stream/start", {
        "prompt": prompt,
        "seed": args.seed,
        "diffusion_steps": args.steps,
        **({"crop_history_frames": args.crop} if args.crop is not None else {}),
    })
    sid = start["session_id"]
    rows = []
    t_all = time.perf_counter()
    for _ in range(args.chunks):
        t0 = time.perf_counter()
        r = post("/stream/next", {"session_id": sid})
        wall = time.perf_counter() - t0
        rss_now = server_rss_gib(pid)
        rows.append({
            "chunk_index": r["chunk_index"],
            "wall_s": round(wall, 3),
            "rtf": r["real_time_factor"],
            "decode_s": r["timings"]["decode_s"],
            "window_s": r["timings"]["window_s"],
            "total_s": r["timings"]["total_s"],
            "decode_window_frames": r.get("decode_window_frames"),
            "cumulative_frames": r["cumulative_frames"],
            "server_rss_gib": round(rss_now, 3),
        })
        print(json.dumps(rows[-1]), flush=True)
    stream_s = time.perf_counter() - t_all
    post("/stream/stop", {"session_id": sid})
    avail_after = mem_available_gib()
    summary = {
        "mode": "stream",
        "session_id": sid,
        "session_dir": str(Path(os.environ.get("ARDY_OUT_DIR", "/home/user/ardy-out")) / sid),
        "prompt": prompt,
        "seed": args.seed,
        "chunks": args.chunks,
        "fps": start["fps"],
        "chunk_frames": start["chunk_frames"],
        "crop_history_frames": start["crop_history_frames"],
        "denoising_steps": start["denoising_steps"],
        "denoiser_backend": health.get("denoiser_backend"),
        "mem_available_gib_before": round(avail, 2),
        "mem_available_gib_after": round(avail_after, 2),
        "server_rss_gib_before": round(rss_before, 3),
        "server_rss_gib_after": round(server_rss_gib(pid), 3),
        "server_rss_gib_peak_seen": round(max(r["server_rss_gib"] for r in rows), 3),
        "stream_wall_s": round(stream_s, 2),
        "rtf_min": min(r["rtf"] for r in rows),
        "rtf_median": round(float(np.median([r["rtf"] for r in rows])), 3),
        "rtf_max": max(r["rtf"] for r in rows),
        "decode_s_first": rows[0]["decode_s"],
        "decode_s_last": rows[-1]["decode_s"],
        "rows": rows,
    }
    rendered = json.dumps(summary, indent=2)
    if args.summary:
        Path(args.summary).write_text(rendered + "\n")
    print(rendered)
    return 0


def cmd_oneshot(args: argparse.Namespace) -> int:
    prompt = " ".join(args.prompt)
    health = get("/health")
    if health.get("busy"):
        print(json.dumps({"error": "generate server busy; serial protocol says wait"}))
        return 2
    avail = mem_available_gib()
    if avail < args.min_avail_gib:
        print(json.dumps({
            "error": "MemAvailable below assert",
            "mem_available_gib": round(avail, 2),
            "required_gib": args.min_avail_gib,
        }))
        return 2
    payload = {
        "prompt": prompt,
        "duration": args.duration,
        "seed": args.seed,
        "diffusion_steps": args.steps,
        **({"crop_history_frames": args.crop} if args.crop is not None else {}),
    }
    r = post("/generate", payload)
    print(json.dumps(r, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(r, indent=2) + "\n")
    return 0


def concat_session(session_dir: Path, out_path: Path) -> dict:
    chunks = sorted(session_dir.glob("chunk_*.npz"))
    if not chunks:
        raise SystemExit(f"no chunk_*.npz under {session_dir}")
    arrays: dict[str, np.ndarray] = {}
    n_frames = None
    for i, path in enumerate(chunks):
        with np.load(path, allow_pickle=False) as data:
            data = {k: np.asarray(data[k]) for k in data.files}
        frames = data["posed_joints"].shape[0]
        if n_frames is None:
            n_frames = frames
            arrays = {k: v for k, v in data.items()}
        else:
            if frames != n_frames:
                raise SystemExit(f"{path.name}: {frames} frames != first chunk {n_frames}")
            for k, v in data.items():
                if v.ndim == 0:
                    continue  # scalars (fps, text): keep chunk 1's
                if v.shape[0] != n_frames:
                    raise SystemExit(f"{path.name}: key {k} shape {v.shape} is not frame-indexed")
                arrays[k] = np.concatenate([arrays[k], v], axis=0)
    n_chunks = len(chunks)
    arrays["fps"] = np.asarray(float(arrays["fps"]))
    arrays["text"] = arrays.get("text", np.asarray("concat"))
    np.savez(out_path, **arrays)
    return {
        "chunks": n_chunks,
        "frames": n_chunks * n_frames,
        "out": str(out_path),
        "keys": sorted(arrays.keys()),
    }


def cmd_concat(args: argparse.Namespace) -> int:
    print(json.dumps(concat_session(Path(args.session_dir), Path(args.out)), indent=2))
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    sys.path.insert(0, "/home/user/ardy")
    from ardy.evaluation import compare_motions

    def load(path):
        with np.load(path, allow_pickle=False) as data:
            return {k: np.asarray(data[k]) for k in data.files}

    metrics = compare_motions(load(args.reference), load(args.candidate))
    print(json.dumps(metrics, indent=2))
    return 0


def cmd_continuity(args: argparse.Namespace) -> int:
    session_dir = Path(args.session_dir)
    chunks = sorted(session_dir.glob("chunk_*.npz"))
    with np.load(chunks[0], allow_pickle=False) as data:
        joints = [np.asarray(data["posed_joints"])]
    for path in chunks[1:]:
        with np.load(path, allow_pickle=False) as data:
            joints.append(np.asarray(data["posed_joints"]))
    motion = np.concatenate(joints, axis=0)
    deltas = np.linalg.norm(np.diff(motion, axis=0), axis=-1).mean(axis=-1)  # per frame gap
    n = len(joints[0])
    boundaries = [i * n - 1 for i in range(1, len(joints))]  # index into deltas
    median = float(np.median(deltas))
    rows = []
    for b in boundaries:
        frame_index = b + 1  # first frame of the new chunk in the concatenated motion
        rows.append({
            "boundary_frame": frame_index,
            "delta_index": b,
            "delta": float(deltas[b]),
            "ratio_vs_median": float(deltas[b] / median),
            "seam": b == args.seam_frame,  # known ARDY seam: anomalous delta at this index
        })
    non_seam = [r for r in rows if not r["seam"]]
    summary = {
        "median_intra_frame_delta": median,
        "max_boundary_ratio_excl_seam": max(r["ratio_vs_median"] for r in non_seam),
        "max_boundary_ratio_incl_seam": max(r["ratio_vs_median"] for r in rows),
        "boundaries_over_2x_excl_seam": [
            r for r in non_seam if r["ratio_vs_median"] > 2.0
        ],
        "rows": rows,
    }
    print(json.dumps(summary, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("stream")
    p.add_argument("chunks", type=int)
    p.add_argument("seed", type=int)
    p.add_argument("prompt", nargs="+")
    p.add_argument("--crop", type=int, default=None)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--min-avail-gib", type=float, default=3.0)
    p.add_argument("--summary", default=None)
    p.set_defaults(func=cmd_stream)

    p = sub.add_parser("oneshot")
    p.add_argument("duration", type=float)
    p.add_argument("seed", type=int)
    p.add_argument("prompt", nargs="+")
    p.add_argument("--crop", type=int, default=None)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--min-avail-gib", type=float, default=3.0)
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_oneshot)

    p = sub.add_parser("concat")
    p.add_argument("session_dir")
    p.add_argument("out")
    p.set_defaults(func=cmd_concat)

    p = sub.add_parser("compare")
    p.add_argument("reference")
    p.add_argument("candidate")
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("continuity")
    p.add_argument("session_dir")
    p.add_argument("--seam-frame", type=int, default=39)
    p.set_defaults(func=cmd_continuity)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
