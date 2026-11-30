#!/usr/bin/env python
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gate 2 for the constraint-capable ORT graph: constrained full-generation parity.

Runs the SAME constrained generation (root2d waypoints, cfg_weight=(2.0, 2.0),
same seed) twice through the torch CFG path and twice through the
constraint-capable ORT session (denoiser_fp32_constraintcap.onnx), then checks:

  - motion cosine >= 0.995 and the compare_motions metric set vs the torch path
  - ORT determinism: two ORT runs must produce identical posed_joints md5
  - per-seed report for 2+ seeds

Only the per-step CFG-wrapped denoiser forward runs in ORT; the sampler, mask
construction, constraint conditioning and decode stay in torch — identical to
how the server's ORTDenoiser shim works.
"""

import argparse
import hashlib
import json
import os
import sys

import numpy as np
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))

from bench_board import seed_everything_local, stub_text_encoder  # noqa: E402

WAYPOINTS = [(15, 0.8, 0.4), (30, 1.6, 0.9)]


class ConstraintCapORT:
    """Minimal model.denoiser replacement routing to the constraint-capable session."""

    def __init__(self, onnx_path, inner, threads=8):
        import onnxruntime as ort

        self._inner = inner
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(onnx_path, so, providers=["CPUExecutionProvider"])
        self.input_names = [i.name for i in self.session.get_inputs()]
        self.calls = 0

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def __call__(
        self,
        cfg_weight_text, cfg_weight_cstr, x, history_len, generation_len, future_len,
        history_mask, generation_mask, future_mask, history_token_mask,
        generation_token_mask, future_token_mask, text_feat, text_feat_pad_mask,
        timesteps, first_heading_angle, motion_mask=None, observed_motion=None,
    ):
        values = {
            "cfg_weight_text": cfg_weight_text, "cfg_weight_cstr": cfg_weight_cstr,
            "x": x, "history_len": history_len, "generation_len": generation_len,
            "future_len": future_len, "history_mask": history_mask,
            "generation_mask": generation_mask, "future_mask": future_mask,
            "history_token_mask": history_token_mask, "generation_token_mask": generation_token_mask,
            "future_token_mask": future_token_mask, "text_feat": text_feat,
            "text_pad_mask": text_feat_pad_mask, "timesteps": timesteps,
            "first_heading_angle": first_heading_angle, "motion_mask": motion_mask,
            "observed_motion": observed_motion,
        }
        feed = {}
        for name in self.input_names:
            t = values[name]
            if t is None:
                raise ValueError(f"session input {name} got None at runtime")
            if t.dtype == torch.bfloat16:
                t = t.to(torch.float32)
            feed[name] = t.numpy()
        out = self.session.run(None, feed)[0]
        self.calls += 1
        return torch.from_numpy(out)


def md5(arr):
    return hashlib.md5(np.ascontiguousarray(arr).tobytes()).hexdigest()[:12]


def run_generation(model, seed, texts, num_frames, steps, pad_mask, first_heading, motion_mask, observed_motion, cfg_weight):
    seed_everything_local(seed)
    with torch.no_grad():
        motion = model(
            texts, num_frames, num_denoising_steps=steps, pad_mask=pad_mask,
            first_heading_angle=first_heading, motion_mask=motion_mask,
            observed_motion=observed_motion, cfg_weight=cfg_weight,
            progress_bar=lambda it: it,
        )
        output = model.motion_rep.inverse(motion, is_normalized=True)
    return {k: v.detach().cpu().numpy() for k, v in output.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", default="ARDY-Core-RP-20FPS-Horizon40")
    p.add_argument("--checkpoints-dir", default=None)
    p.add_argument("--prompt", default="benchmark stub prompt")
    p.add_argument("--duration", type=float, default=2.0)
    p.add_argument("--seeds", default="1234,7")
    p.add_argument("--onnx", default=None)
    p.add_argument("--min-motion-cosine", type=float, default=0.995)
    args = p.parse_args()
    torch.set_num_threads(8)

    from ardy.model.load_model import load_model
    from ardy.model.loading import get_env_var
    from ardy.model.registry import resolve_model_name

    checkpoints_dir = args.checkpoints_dir or get_env_var("CHECKPOINTS_DIR")
    resolved = resolve_model_name(args.model, checkpoints_dir=checkpoints_dir)
    onnx_path = args.onnx or os.path.expanduser(f"~/ort_trial/{resolved}/denoiser_fp32_constraintcap.onnx")
    print(f"loading {resolved} ...", flush=True)
    model = load_model(resolved, device="cpu", checkpoints_dir=checkpoints_dir, text_encoder=False)
    model.text_encoder = stub_text_encoder
    model.eval()

    from ardy.constraints import load_constraints_lst
    from ardy.motion_rep.tools import length_to_mask
    from ardy.evaluation import compare_motions

    fps = model.motion_rep.fps
    num_frames = int(args.duration * fps)
    steps = int(model.diffusion.num_base_steps)
    constraint_dicts = [{
        "type": "root2d",
        "frame_indices": [f for f, _, _ in WAYPOINTS],
        "root_2d": [[x, z] for _, x, z in WAYPOINTS],
    }]
    constraint_lst = load_constraints_lst(constraint_dicts, model.skeleton)
    lengths = torch.tensor([num_frames])
    pad_mask = length_to_mask(lengths)
    first_heading = torch.zeros(1)
    observed_motion, motion_mask = model.motion_rep.create_conditions_from_constraints_batched(
        constraint_lst, lengths, to_normalize=True, device="cpu",
    )
    cfg_weight = (2.0, 2.0)
    texts = [args.prompt]

    shim_holder = {}
    orig_denoiser = model.denoiser
    seeds = [int(s) for s in args.seeds.split(",")]
    rows = []
    all_pass = True
    for seed in seeds:
        # torch path (twice: determinism of the reference)
        out_t1 = run_generation(model, seed, texts, num_frames, steps, pad_mask, first_heading, motion_mask, observed_motion, cfg_weight)
        out_t2 = run_generation(model, seed, texts, num_frames, steps, pad_mask, first_heading, motion_mask, observed_motion, cfg_weight)
        torch_deterministic = md5(out_t1["posed_joints"]) == md5(out_t2["posed_joints"])
        # ORT path (twice)
        model._modules["denoiser"] = ConstraintCapORT(onnx_path, orig_denoiser)
        out_o1 = run_generation(model, seed, texts, num_frames, steps, pad_mask, first_heading, motion_mask, observed_motion, cfg_weight)
        ort_calls = model.denoiser.calls
        out_o2 = run_generation(model, seed, texts, num_frames, steps, pad_mask, first_heading, motion_mask, observed_motion, cfg_weight)
        model._modules["denoiser"] = orig_denoiser
        ort_deterministic = md5(out_o1["posed_joints"]) == md5(out_o2["posed_joints"])

        def sq(d):  # compare_motions expects per-sample arrays (no batch dim)
            return {k: (v[0] if v.ndim >= 2 and v.shape[0] == 1 else v) for k, v in d.items()}

        metrics = compare_motions(sq(out_t1), sq(out_o1))
        cos = metrics["motion_cosine"]
        row = {
            "seed": seed, "motion_cosine": cos,
            "torch_md5": md5(out_t1["posed_joints"]), "ort_md5": md5(out_o1["posed_joints"]),
            "torch_deterministic": torch_deterministic, "ort_deterministic": ort_deterministic,
            "ort_calls": ort_calls, "metrics": metrics,
            "pass": bool(cos >= args.min_motion_cosine and torch_deterministic and ort_deterministic),
        }
        all_pass &= row["pass"]
        rows.append(row)
        print(f"seed={seed}: cosine={cos:.6f} torch_md5={row['torch_md5']} ort_md5={row['ort_md5']} "
              f"torch_det={torch_deterministic} ort_det={ort_deterministic} calls={ort_calls} "
              f"{'PASS' if row['pass'] else 'FAIL'}", flush=True)

    verdict = {"model": resolved, "onnx": onnx_path, "min_motion_cosine": args.min_motion_cosine,
               "all_pass": all_pass, "rows": rows}
    out = os.path.expanduser("~/ort_trial/gate2_constrained_parity.json")
    with open(out, "w") as f:
        json.dump(verdict, f, indent=2)
    print(f"\nGATE 2 VERDICT: {'PASS — constrained ORT matches torch path' if all_pass else 'FAIL'}")
    print(f"evidence -> {out}")
    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
