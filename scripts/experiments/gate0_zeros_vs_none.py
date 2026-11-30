#!/usr/bin/env python
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gate 0 for the constraint-capable ORT graph: zeros-vs-None equivalence probe.

A constraint-capable ORT graph carries motion_mask/observed_motion as RUNTIME
inputs. Serving unconstrained (plain) requests through it means feeding ZERO
masks + zero observed_motion where the current plain path feeds None. This probe
decides whether that is safe in torch: same seed, full generation, comparing the
decoded output of

    run A: model(..., motion_mask=None,            observed_motion=None)
    run B: model(..., motion_mask=zeros(1,F,D),    observed_motion=zeros(1,F,D))

bit-for-bit (np.array_equal on every output array) plus cosine/max-abs on
posed_joints. Covers a from-scratch 2s window (the plain one-shot workload) and
a 3.5s window that crosses an autoregressive boundary AND the motion_mask
padding branch (num_gen_frames > num_frames), which is the risky path.

Why this should hold (checked in code before running):
  ardy_model.py:447-466  cur_observed_motion = translated(zeros) * cur_motion_mask(zeros) = zeros
  latent_utils.py:208    None -> future_token_mask = zeros(False);
                         zeros -> future_mask & has_observation(False) = zeros(False)
  auto_latent_twostage_denoiser.py:196  None -> internally creates zeros, then the
                         same concat branch the zeros path takes.

Exit code 0 = bit-identical everywhere (gate PASSED), 1 = any difference
(gate FAILED; the constraint-capable graph is then constrained-only).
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


def md5(arr: np.ndarray) -> str:
    return hashlib.md5(np.ascontiguousarray(arr).tobytes()).hexdigest()[:12]


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", default="ARDY-Core-RP-20FPS-Horizon40")
    p.add_argument("--checkpoints-dir", default=None)
    p.add_argument("--prompt", default="benchmark stub prompt")
    p.add_argument("--seeds", default="1234,7")
    p.add_argument("--durations", default="2.0,3.5")
    p.add_argument("--cfg-weight", type=float, default=2.0)
    args = p.parse_args()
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

    from ardy.motion_rep.tools import length_to_mask

    seeds = [float(s) for s in args.seeds.split(",")]
    durations = [float(s) for s in args.durations.split(",")]

    results = []
    all_bitidentical = True
    for duration in durations:
        fps = model.motion_rep.fps
        num_frames = int(duration * fps)
        steps = int(model.diffusion.num_base_steps)
        dim = model.motion_rep.motion_rep_dim
        for seed in seeds:
            seed = int(seed)
            rows = {}
            for label, mm, om in (
                ("none", None, None),
                ("zeros", torch.zeros(1, num_frames, dim), torch.zeros(1, num_frames, dim)),
            ):
                seed_everything_local(seed)
                texts = [args.prompt]
                lengths = torch.tensor([num_frames] * len(texts))
                pad_mask = length_to_mask(lengths)
                first_heading = torch.zeros(len(texts))
                with torch.no_grad():
                    motion = model(
                        texts,
                        num_frames,
                        num_denoising_steps=steps,
                        pad_mask=pad_mask,
                        first_heading_angle=first_heading,
                        motion_mask=mm,
                        observed_motion=om,
                        cfg_weight=args.cfg_weight,
                        progress_bar=lambda it: it,
                    )
                    output = model.motion_rep.inverse(motion, is_normalized=True)
                rows[label] = {k: v.detach().cpu().numpy() for k, v in output.items()}

            case = {"seed": seed, "duration": duration, "num_frames": num_frames, "keys": {}}
            case_identical = True
            for k in rows["none"]:
                a, b = rows["none"][k], rows["zeros"][k]
                if a.shape != b.shape:
                    case_identical = False
                    case["keys"][k] = {"shape_mismatch_none": list(a.shape), "shape_mismatch_zeros": list(b.shape)}
                    continue
                identical = bool(np.array_equal(a, b))
                maxabs = float(np.abs(a.astype(np.float64) - b.astype(np.float64)).max())
                pj = k == "posed_joints"
                entry = {"bit_identical": identical, "max_abs": maxabs, "md5_none": md5(a), "md5_zeros": md5(b)}
                if pj:
                    entry["cosine"] = float(
                        np.dot(a.ravel(), b.ravel()) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30)
                    )
                case["keys"][k] = entry
                if not identical:
                    case_identical = False
            case["bit_identical"] = case_identical
            all_bitidentical &= case_identical
            results.append(case)
            pj = case["keys"].get("posed_joints", {})
            print(
                f"seed={seed} dur={duration}s frames={num_frames}: "
                f"{'BIT-IDENTICAL' if case_identical else 'DIFFERS'} "
                f"posed_joints md5 none={pj.get('md5_none')} zeros={pj.get('md5_zeros')} "
                f"maxabs={pj.get('max_abs'):.3e} cos={pj.get('cosine'):.9f}",
                flush=True,
            )
            for k, v in case["keys"].items():
                if not (v.get("bit_identical") if isinstance(v, dict) and "bit_identical" in v else True):
                    print(f"  differs: {k}: {json.dumps(v)[:200]}")

    verdict = {
        "model": resolved,
        "gate0_bit_identical": all_bitidentical,
        "cases": results,
    }
    out = os.path.expanduser("~/ort_trial/gate0_zeros_vs_none.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(verdict, f, indent=2)
    print(f"\nGATE 0 VERDICT: {'PASS — zeros path is bit-identical to None (constraint-capable graph safe for plain requests)' if all_bitidentical else 'FAIL — zeros differs from None; constraint-capable graph is CONSTRAINED-ONLY'}")
    print(f"evidence -> {out}")
    sys.exit(0 if all_bitidentical else 1)


if __name__ == "__main__":
    main()
