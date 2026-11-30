#!/usr/bin/env python
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Export a CONSTRAINT-CAPABLE dynamic-shape fp32 ORT graph of the CFG-wrapped denoiser.

The resident ORT graphs (export_denoiser_ort.py) bake motion_mask/observed_motion
out of the graph, so the generate server swaps constraint requests to the torch
CFG path (a ~0.3-0.4s per-request penalty). This tool exports the SAME CFG
wrapper with motion_mask/observed_motion traced as RUNTIME inputs, from a real
CONSTRAINED capture (root2d waypoints via load_constraints_lst +
create_conditions_from_constraints_batched, mirroring scripts/generate.py's
constraint branch and the server's flow exactly).

Prereq (gate 0, scripts/experiments/gate0_zeros_vs_none.py): feeding zero masks
instead of None must be bit-identical in torch for the plain workload — that is
what makes this ONE graph safe for unconstrained requests too (plain requests
feed zero masks; constrained requests feed the real masks).

Export recipe mirrors export_denoiser_ort.py --dynamic: token axis symbolic
(num_tokens), frame axes derived, fp32, static batch. The output graph accepts
ALL 18 wrapper inputs, so the server can route constrained AND plain requests
to it without the torch swap.

Examples:
    python scripts/experiments/export_denoiser_ort_constraintcap.py \
        --model ARDY-Core-RP-20FPS-Horizon40
    # ship as ~/ort_trial/<model>/denoiser_fp32_constraintcap.onnx (default)
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))

from bench_board import seed_everything_local, stub_text_encoder  # noqa: E402

WRAPPER_ARG_ORDER = [
    "cfg_weight_text", "cfg_weight_cstr", "x", "history_len", "generation_len", "future_len",
    "history_mask", "generation_mask", "future_mask", "history_token_mask",
    "generation_token_mask", "future_token_mask", "text_feat", "text_pad_mask",
    "timesteps", "first_heading_angle", "motion_mask", "observed_motion",
]

DEFAULT_WAYPOINTS = [  # (frame, x_m, z_m) — root2d waypoints inside a 2s window
    (15, 0.8, 0.4),
    (30, 1.6, 0.9),
]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", required=True)
    p.add_argument("--checkpoints-dir", default=None)
    p.add_argument("--prompt", default="benchmark stub prompt")
    p.add_argument("--duration", type=float, default=2.0)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--cfg-weight-text", type=float, default=2.0)
    p.add_argument("--cfg-weight-cstr", type=float, default=2.0)
    p.add_argument("--waypoints", default=None,
                   help="comma list frame:x:z triples, e.g. '15:0.8:0.4,30:1.6:0.9' "
                        "(default: " + "; ".join(f"{f}:{x}:{z}" for f, x, z in DEFAULT_WAYPOINTS) + ")")
    p.add_argument("--opset", type=int, default=17)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--probe-only", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    torch.set_num_threads(8)

    from ardy.model.load_model import load_model
    from ardy.model.loading import get_env_var
    from ardy.model.registry import resolve_model_name

    checkpoints_dir = args.checkpoints_dir or get_env_var("CHECKPOINTS_DIR")
    resolved = resolve_model_name(args.model, checkpoints_dir=checkpoints_dir)
    print(f"loading {resolved} ...", flush=True)
    model = load_model(resolved, device="cpu", checkpoints_dir=checkpoints_dir, text_encoder=False)
    model.text_encoder = stub_text_encoder
    model.eval()

    fps = model.motion_rep.fps
    num_frames = int(args.duration * fps)
    steps = int(model.diffusion.num_base_steps)
    print(f"fps={fps} frames={num_frames} steps={steps}")

    # ── build the constrained workload exactly like the server (generate_one) ──
    from ardy.constraints import load_constraints_lst

    if args.waypoints:
        wps = []
        for part in args.waypoints.split(","):
            f, x, z = part.split(":")
            wps.append((int(f), float(x), float(z)))
    else:
        wps = DEFAULT_WAYPOINTS
    bad = [f for f, _, _ in wps if not (0 < f < num_frames)]
    if bad:
        raise SystemExit(f"waypoint frames {bad} outside (0, {num_frames}); adjust --duration/--waypoints")
    constraint_dicts = [{
        "type": "root2d",
        "frame_indices": [f for f, _, _ in wps],
        "root_2d": [[x, z] for _, x, z in wps],
    }]
    constraint_lst = load_constraints_lst(constraint_dicts, model.skeleton)
    for c in constraint_lst:
        print(f"[constraints] {type(c).__name__} on frames {c.frame_indices.tolist()}")

    texts = [args.prompt]
    lengths = torch.tensor([num_frames] * len(texts))
    from ardy.motion_rep.tools import length_to_mask

    pad_mask = length_to_mask(lengths)
    first_heading = torch.zeros(len(texts))
    observed_motion, motion_mask = model.motion_rep.create_conditions_from_constraints_batched(
        constraint_lst,
        lengths,
        to_normalize=True,
        device="cpu",
    )
    print(f"observed_motion {tuple(observed_motion.shape)} nonzero={int(observed_motion.abs().sum() > 0)}; "
          f"motion_mask {tuple(motion_mask.shape)} nonzero_frames={int((motion_mask.any(dim=-1)).sum())}")

    # ── spy-capture a real constrained generation ──
    seed_everything_local(args.seed)
    records = []
    orig_step = model.denoising_step

    def spy(*step_args, **step_kwargs):
        records.append(step_args)
        return orig_step(*step_args, **step_kwargs)

    model.denoising_step = spy
    t0 = time.time()
    with torch.no_grad():
        model(
            texts,
            num_frames,
            num_denoising_steps=steps,
            pad_mask=pad_mask,
            first_heading_angle=first_heading,
            motion_mask=motion_mask,
            observed_motion=observed_motion,
            cfg_weight=(args.cfg_weight_text, args.cfg_weight_cstr),
            progress_bar=lambda it: it,
        )
    del model.denoising_step
    print(f"constrained reference forward: {time.time() - t0:.2f}s, captured {len(records)} steps")
    if len(records) != steps:
        raise SystemExit(f"expected {steps} steps, captured {len(records)}")

    rec = records[0]
    if rec[14] is None or rec[15] is None:
        raise SystemExit("capture has no constraint tensors entering model.denoiser — "
                         "the constraints did not flow into the denoising loop")
    # loop-invariance: masks AND constraint tensors must repeat every step (single-window capture)
    for idx, name in ((1, "history_len"), (2, "generation_len"), (3, "future_len"),
                      (4, "history_mask"), (5, "generation_mask"), (6, "future_mask"),
                      (7, "history_token_mask"), (8, "generation_token_mask"), (9, "future_token_mask"),
                      (10, "text_feat"), (11, "text_pad_mask"), (13, "first_heading_angle"),
                      (14, "motion_mask"), (15, "observed_motion")):
        for r in records[1:]:
            assert torch.equal(rec[idx], r[idx]), f"{name} differs between steps"

    num_denoising_steps_arg = rec[16]
    _, map_tensor = model.diffusion.space_timesteps(int(num_denoising_steps_arg[0]))
    wrapper_inputs = {
        "cfg_weight_text": torch.tensor([args.cfg_weight_text], dtype=torch.float32),
        "cfg_weight_cstr": torch.tensor([args.cfg_weight_cstr], dtype=torch.float32),
        "x": rec[0], "history_len": rec[1], "generation_len": rec[2], "future_len": rec[3],
        "history_mask": rec[4], "generation_mask": rec[5], "future_mask": rec[6],
        "history_token_mask": rec[7], "generation_token_mask": rec[8], "future_token_mask": rec[9],
        "text_feat": rec[10], "text_pad_mask": rec[11],
        "timesteps": map_tensor[rec[12]], "first_heading_angle": rec[13],
        "motion_mask": rec[14], "observed_motion": rec[15],
    }
    print("\n── captured inputs entering model.denoiser (constrained step 0) ──")
    for name in WRAPPER_ARG_ORDER:
        v = wrapper_inputs[name]
        shape = tuple(v.shape) if isinstance(v, torch.Tensor) else v
        print(f"  {name}: {shape}")

    meta = {
        "model": resolved,
        "fps": fps, "num_frames": num_frames, "denoising_steps": steps,
        "seed": args.seed,
        "cfg_weight": [args.cfg_weight_text, args.cfg_weight_cstr],
        "waypoints": wps,
        "num_tokens": int(wrapper_inputs["x"].shape[1]),
        "dim_token": int(wrapper_inputs["x"].shape[2]),
        "motion_mask_shape": list(wrapper_inputs["motion_mask"].shape),
        "observed_motion_shape": list(wrapper_inputs["observed_motion"].shape),
    }
    if args.probe_only:
        print("probe-only: done.")
        return

    # ── export with motion_mask/observed_motion as RUNTIME inputs, dynamic axes ──
    from export_onnx import _onnx_export_mode

    out_dir = args.out_dir or os.path.expanduser(f"~/ort_trial/{resolved}")
    os.makedirs(out_dir, exist_ok=True)
    fp32_path = os.path.join(out_dir, "denoiser_fp32_constraintcap.onnx")
    input_names = list(WRAPPER_ARG_ORDER)
    export_args = tuple(wrapper_inputs[n] for n in input_names)
    dynamic_axes = {
        "x": {1: "num_tokens"},
        "history_mask": {1: "num_frames"},
        "generation_mask": {1: "num_frames"},
        "future_mask": {1: "num_frames"},
        "history_token_mask": {1: "num_tokens"},
        "generation_token_mask": {1: "num_tokens"},
        "future_token_mask": {1: "num_tokens"},
        "text_feat": {1: "text_len"},
        "text_pad_mask": {1: "text_len"},
        "motion_mask": {1: "num_frames"},
        "observed_motion": {1: "num_frames"},
        "output": {1: "num_tokens"},
    }
    print(f"\nexporting constraint-capable fp32 ONNX (opset {args.opset}, dynamic shapes) -> {fp32_path}", flush=True)
    t0 = time.time()
    with _onnx_export_mode(), torch.no_grad():
        torch.onnx.export(
            model.denoiser,
            export_args,
            fp32_path,
            input_names=input_names,
            output_names=["output"],
            dynamic_axes=dynamic_axes,
            opset_version=args.opset,
            do_constant_folding=True,
            dynamo=False,
        )
    print(f"export done in {time.time() - t0:.1f}s, size={os.path.getsize(fp32_path) / 1e6:.0f}MB")

    # ── step-level parity: torch constrained wrapper vs ORT on the same 18 inputs ──
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = 8
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(fp32_path, so, providers=["CPUExecutionProvider"])
    names = {i.name for i in sess.get_inputs()}
    missing = names - set(input_names)
    assert not missing, f"session wants inputs we did not export: {missing}"
    # constant folding may drop unused inputs (e.g. future_mask when future_len == 0
    # for a from-scratch one-shot); the server shim also feeds by session input names.
    folded = sorted(set(input_names) - names)
    if folded:
        print(f"(constant-folded away: {folded})")
    with torch.no_grad():
        ref = model.denoiser(*[wrapper_inputs[n] for n in WRAPPER_ARG_ORDER]).numpy()
    feed = {n: wrapper_inputs[n].numpy() for n in names}
    out = sess.run(None, feed)[0]
    maxabs = float(np.abs(ref - out).max())
    meanabs = float(np.abs(ref - out).mean())
    print(f"\nstep-level parity (constrained step 0): max={maxabs:.3e} mean={meanabs:.3e}")
    meta["parity_ort_fp32_max"] = maxabs
    meta["parity_ort_fp32_mean"] = meanabs
    meta["session_inputs"] = sorted(names)
    meta["fp32_onnx_mb"] = os.path.getsize(fp32_path) / 1e6
    with open(os.path.join(out_dir, "export_meta_constraintcap.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
