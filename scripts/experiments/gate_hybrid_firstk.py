#!/usr/bin/env python
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""fp32-first-K-steps hybrid denoising sweep (strict-gate frontier).

The seed-99 trajectory study showed int8 divergence injects at the FIRST
denoising step (~0.02-0.04 m) and amplifies ~12-20x through the closed loop.
Hypothesis: anchoring the first K denoising steps on the torch fp32 CFG wrapper
and running steps K+1..end on the pooled-V9 int8 ORT session passes the strict
gate at near-int8 speed.

Sweep K in {0, 1, 2, 3, 5} x seeds {1234, 7, 99, 2025}, 2.0s single-window,
10 denoising steps, batch routing:
  K = 0  -> int8-all         (known control: V9 gate FAIL 2/4)
  K = 10 -> fp32-all         (known control: torch PASS, 0.75-0.93 s/round)

Per (K, seed): 3 hybrid rounds (round 0 discarded), strict compare_motions gate
(cos>=0.995, fc>=0.95, jit<=1.5), and for seed 99 the divergence curve vs the
torch reference (mean joint error at frames 0 / onset+10 / final / max).
"""

import argparse
import hashlib
import json
import os
import statistics
import sys
import time

import numpy as np
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))

from bench_board import seed_everything_local, stub_text_encoder  # noqa: E402


class HybridDenoiser:
    """model.denoiser replacement: first k denoiser calls on torch, the rest on ORT."""

    def __init__(self, torch_denoiser, ort_fn, k):
        self.torch_denoiser = torch_denoiser
        self.ort_fn = ort_fn
        self.k = int(k)
        self.count = 0
        self.torch_calls = 0
        self.ort_calls = 0

    def reset(self):
        self.count = 0
        self.torch_calls = 0
        self.ort_calls = 0

    def __getattr__(self, name):
        return getattr(self.torch_denoiser, name)

    def __call__(self, *args):
        if self.count < self.k:
            out = self.torch_denoiser(*args)
            self.torch_calls += 1
        else:
            out = self.ort_fn(*args)
            self.ort_calls += 1
        self.count += 1
        return out


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", default="ARDY-Core-RP-20FPS-Horizon40")
    p.add_argument("--checkpoints-dir", default=None)
    p.add_argument("--onnx", required=True, help="pooled-V9 int8 ORT graph")
    p.add_argument("--prompt", default="benchmark stub prompt")
    p.add_argument("--duration", type=float, default=2.0)
    p.add_argument("--seeds", default="1234,7,99,2025")
    p.add_argument("--ks", default="0,1,2,3,5")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--out-dir", default=os.path.expanduser("~/ort_trial_calib/hybrid_k"))
    args = p.parse_args()
    torch.set_num_threads(8)
    os.makedirs(args.out_dir, exist_ok=True)

    import onnxruntime as ort
    from ardy.model.load_model import load_model
    from ardy.model.loading import get_env_var
    from ardy.model.registry import resolve_model_name
    from ardy.motion_rep.tools import length_to_mask
    from ardy.evaluation import compare_motions

    checkpoints_dir = args.checkpoints_dir or get_env_var("CHECKPOINTS_DIR")
    resolved = resolve_model_name(args.model, checkpoints_dir=checkpoints_dir)
    print(f"loading {resolved} ...", flush=True)
    model = load_model(resolved, device="cpu", checkpoints_dir=checkpoints_dir, text_encoder=False)
    model.text_encoder = stub_text_encoder
    model.eval()
    torch_denoiser = model.denoiser  # keep the fp32 CFG wrapper for the torch steps

    so = ort.SessionOptions()
    so.intra_op_num_threads = 8
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(args.onnx, so, providers=["CPUExecutionProvider"])
    ort_names = [i.name for i in session.get_inputs()]

    def ort_fn(*args18):
        # args18 follow the wrapper's positional order (WRAPPER_ARG_ORDER)
        names = ("cfg_weight_text", "cfg_weight_cstr", "x", "history_len", "generation_len",
                 "future_len", "history_mask", "generation_mask", "future_mask",
                 "history_token_mask", "generation_token_mask", "future_token_mask",
                 "text_feat", "text_pad_mask", "timesteps", "first_heading_angle",
                 "motion_mask", "observed_motion")
        values = dict(zip(names, args18))
        feed = {}
        for n in ort_names:
            t = values[n]
            if t is None:
                raise ValueError(f"session input {n} got None")
            if t.dtype == torch.bfloat16:
                t = t.to(torch.float32)
            feed[n] = t.numpy()
        return torch.from_numpy(session.run(None, feed)[0])

    fps = model.motion_rep.fps
    num_frames = int(args.duration * fps)
    steps = int(model.diffusion.num_base_steps)
    texts = [args.prompt]
    lengths = torch.tensor([num_frames] * len(texts))
    pad_mask = length_to_mask(lengths)
    first_heading = torch.zeros(len(texts))

    def sq(d):
        return {k: (v[0] if v.ndim >= 2 and v.shape[0] == 1 else v) for k, v in d.items()}

    def md5(arr):
        import hashlib
        return hashlib.md5(np.ascontiguousarray(arr).tobytes()).hexdigest()[:12]

    def sq_np(d):
        return {k: (v[0] if v.ndim >= 2 and v.shape[0] == 1 else v) for k, v in d.items()}

    seeds = [int(s) for s in args.seeds.split(",")]
    ks = [int(k) for k in args.ks.split(",")]

    # torch fp32 references (once per seed, reused across K)
    refs = {}
    for seed in seeds:
        seed_everything_local(seed)
        with torch.no_grad():
            motion = model(
                texts, num_frames, num_denoising_steps=steps, pad_mask=pad_mask,
                first_heading_angle=first_heading, motion_mask=None, observed_motion=None,
                cfg_weight=2.0, progress_bar=lambda it: it,
            )
            output = model.motion_rep.inverse(motion, is_normalized=True)
        refs[seed] = {k: v.detach().cpu().numpy() for k, v in output.items()}
        print(f"torch ref seed {seed}: md5 {md5(refs[seed]['posed_joints'])}", flush=True)

    def sq_np(d):  # noqa: F811  (alias kept for clarity)
        return sq(d)

    frontier = []
    div_curves = []
    for K in ks:
        for seed in seeds:
            rounds, last_out = [], None
            for rnd in range(args.rounds):
                seed_everything_local(seed)
                shim = HybridDenoiser(torch_denoiser, ort_fn, K)
                model._modules["denoiser"] = shim
                t0 = time.perf_counter()
                with torch.no_grad():
                    motion = model(
                        texts, num_frames, num_denoising_steps=steps, pad_mask=pad_mask,
                        first_heading_angle=first_heading, motion_mask=None, observed_motion=None,
                        cfg_weight=2.0, progress_bar=lambda it: it,
                    )
                    output = model.motion_rep.inverse(motion, is_normalized=True)
                dt = time.perf_counter() - t0
                model._modules["denoiser"] = torch_denoiser
                rounds.append(dt)
                if rnd == 1:
                    last_out = {k: v.detach().cpu().numpy() for k, v in output.items()}
            s_per_round = statistics.median(rounds[1:]) if len(rounds) > 1 else rounds[0]
            metrics = compare_motions(sq_np(refs[seed]), sq_np(last_out))
            cos = metrics["motion_cosine"]
            fc = metrics["foot_contact_agreement"]
            jit = metrics["relative_temporal_jitter_increase"]
            passed = bool(cos >= 0.995 and fc >= 0.95 and jit <= 1.5)
            row = {"K": K, "seed": seed, "s_per_round": round(s_per_round, 3),
                   "motion_cosine": round(float(cos), 6), "foot_contact_agreement": round(float(fc), 4),
                   "relative_temporal_jitter_increase": round(float(jit), 4),
                   "torch_md5": md5(refs[seed]["posed_joints"]),
                   "hybrid_md5": md5(last_out["posed_joints"]),
                   "passed": passed}
            frontier.append(row)
            print(f"K={K} seed={seed}: {s_per_round:.3f}s/round cos={cos:.5f} fc={fc:.4f} "
                  f"jit={jit:.3f} -> {'PASS' if passed else 'FAIL'}", flush=True)

            if seed == 99:
                pj_r = refs[seed]["posed_joints"].astype(np.float64).squeeze()
                pj_c = last_out["posed_joints"].astype(np.float64).squeeze()
                err = np.linalg.norm(pj_r - pj_c, axis=-1).mean(axis=1)
                div_curves.append({
                    "K": K, "err_frame0": float(err[0]),
                    "err_frame10": float(err[min(10, len(err) - 1)]),
                    "err_final": float(err[-1]), "err_max": float(err.max()),
                    "onset_frame_gt1cm": next((f for f in range(len(err)) if err[f] > 0.01), None),
                })

        n_pass = sum(r["passed"] for r in frontier if r["K"] == K)
        print(f"-- K={K}: {n_pass}/4 seeds strict-pass; median s/round "
              f"{statistics.median([r['s_per_round'] for r in frontier if r['K'] == K]):.3f}", flush=True)

    summary = {
        "model": resolved, "onnx": args.onnx, "duration": args.duration,
        "frontier": frontier, "seed99_divergence": div_curves,
        "per_K": {
            str(K): {
                "pass_count": sum(r["passed"] for r in frontier if r["K"] == K),
                "median_s_per_round": statistics.median([r["s_per_round"] for r in frontier if r["K"] == K]),
                "seeds_passed": [r["seed"] for r in frontier if r["K"] == K and r["passed"]],
            } for K in ks
        },
    }
    out = os.path.join(args.out_dir, "hybrid_k_results.json")
    with open(out, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nFRONTIER:\n" + json.dumps(summary["per_K"], indent=2))
    print(f"evidence -> {out}")


if __name__ == "__main__":
    main()
